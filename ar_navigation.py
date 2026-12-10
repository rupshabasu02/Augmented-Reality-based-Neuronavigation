"""AR surgical navigation - Version 1 + 2 of the blueprint.

Marker 0 places the brain. Press L to LOCK it: from then on the marker is ignored and the brain stays where it is.
The MOUSE drives a virtual surgical instrument, completely independent of the marker:
  * the instrument's entry point is the spot on the brain surface under the cursor (ray cast into the 3D model)
  * W / S (or the mouse wheel) push the tip deeper in / pull it back out along the instrument's axis
  * A / D turn the approach direction, Z / X tilt it more / less
The tip's distance to the tumour SURFACE (core + enhancing) is measured on the full-resolution meshes, in REAL
anatomical millimetres (the model is shrunk to fit on the marker, the distances are not).

Controls
  BEFORE LOCK (placing the brain):      mouse drag / arrows / WASD = rotate,  wheel / z x = zoom,  u = flip,
                                        space = spin,  r = reset placement,   L = LOCK
  AFTER LOCK (navigating):              mouse = move instrument   wheel or W/S or up/down = deeper / back
                                        A/D or left/right = rotate approach   Z/X = tilt more / less
                                        left click or h = hold instrument still   r = reset instrument
                                        t = trail on/off   k = clear trail   c = record tracking_log_nav.csv
                                        L = unlock (to place the brain again)
  ANY TIME:  1-4 show/hide regions   [ ] brain opacity   n = labels   f = full screen   q / Esc = quit

Keep the laptop camera still after locking: the brain is locked relative to the CAMERA.
Needs ar_tumour.py (settings + drawing) and the .obj files in the same folder.
Optional: camera_calibration.npz from calibrate_camera.py for accurate placement.
Distances and thresholds are a simulation aid, NOT clinically validated safety margins.
"""
import csv
import os
import time
import cv2
import numpy as np
import trimesh
import ar_tumour as base

# ------------------------- NAVIGATION SETTINGS (edit these) -------------------------
TARGET_KEYS = ("core", "enhancing")   # distance warnings are measured to these regions
MARGIN_KEY = "whole"                  # whole tumour incl. oedema: shown as a second distance
SAFE_MM = 10.0                        # FAR above this
CAUTION_MM = 5.0                      # APPROACHING between CAUTION_MM and SAFE_MM, VERY CLOSE below
DEPTH_STEP_MM = 2.0                   # W/S/wheel step
DEPTH_RANGE_MM = (-40.0, 140.0)       # how far the tip may hover above / go below the entry point
SHAFT_MM = 110.0                      # drawn instrument length (anatomical mm)
TILT_DEG = 35.0                       # start angle between the instrument and the camera's line of sight
ROTATE_STEP_DEG = 10.0
TRAIL_MAX = 800                       # remembered tip positions
MOVE_WARN_MM = 5.0                    # warn if the marker seems to have moved this much after locking
CALIBRATION_FILE = "camera_calibration.npz"
# --------------------------------------------------------------------------------------


# ----------------------------- geometry helpers -----------------------------
def ray_triangle_hits(o, d, v0, e1, e2):
    """Moller-Trumbore for one ray against many triangles. Returns hit distances t (np.inf = miss)."""
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - v0
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = (q * e2).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    return np.where(hit, t, np.inf)


def closest_on_triangles(p, a, b, c):
    """Closest point to p on each triangle (a, b, c are (n, 3)). Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v, w = vb / den, vc / den
        res = a + ab * v[:, None] + ac * w[:, None]                         # inside the face
        m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)                      # edge BC
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        res[m] = (b + (c - b) * t[:, None])[m]
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                                # edge AC
        t = d2 / (d2 - d6)
        res[m] = (a + ac * t[:, None])[m]
        m = (d6 >= 0) & (d5 <= d6)                                           # vertex C
        res[m] = c[m]
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                                # edge AB
        t = d1 / (d1 - d3)
        res[m] = (a + ab * t[:, None])[m]
        m = (d3 >= 0) & (d4 <= d3)                                           # vertex B
        res[m] = b[m]
        m = (d1 <= 0) & (d2 <= 0)                                            # vertex A
        res[m] = a[m]
    res[~np.isfinite(res).all(1)] = a[~np.isfinite(res).all(1)]             # degenerate triangles
    return res


class SurfaceMesh:
    """A full-resolution mesh in model coordinates, with fast closest-point and inside tests."""
    _DIRS = np.array([[0.5774, 0.5571, 0.5970], [-0.6234, 0.4431, -0.6443], [0.1234, -0.9821, 0.1426]])

    def __init__(self, v, f, name):
        self.name = name
        self.v, self.f = v, f
        self.a, self.b, self.c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        self.e1, self.e2 = self.b - self.a, self.c - self.a
        self.centre = v.mean(0)

    def closest(self, p):
        q = closest_on_triangles(p, self.a, self.b, self.c)
        d = np.linalg.norm(q - p, axis=1)
        i = int(d.argmin())
        return q[i], float(d[i])

    def contains(self, p):
        """Ray-parity test with 3 rays and a majority vote (works on meshes that are not perfectly closed)."""
        odd = sum(int(np.isfinite(ray_triangle_hits(p, d / np.linalg.norm(d), self.a, self.e1, self.e2)).sum()) % 2
                  for d in self._DIRS)
        return odd >= 2

    def raycast(self, o, d):
        t = ray_triangle_hits(o, d, self.a, self.e1, self.e2)
        i = int(t.argmin())
        return (o + d * t[i]) if np.isfinite(t[i]) else None


# ----------------------------- loading -----------------------------
def load_scene():
    """Same placement as ar_tumour.load_regions(), but also keeps the FULL-resolution meshes for measuring and
    the scale factor, so distances can be given in real anatomical millimetres."""
    meshes = []
    for fname, *_ in base.REGIONS:
        m = trimesh.load(fname, force="mesh")
        if m.volume < 0:          # these exports have inward-facing normals: flip so 'outside' is outside
            m.invert()
        meshes.append(m)
    rx, ry, rz = np.radians(base.MODEL_ROTATION_DEG)
    T = (trimesh.transformations.rotation_matrix(rz, [0, 0, 1]) @ trimesh.transformations.rotation_matrix(ry, [0, 1, 0])
         @ trimesh.transformations.rotation_matrix(rx, [1, 0, 0]))
    rot = T[:3, :3]
    raw_all = np.vstack([m.vertices for m in meshes]) @ rot.T
    center = (raw_all.min(0) + raw_all.max(0)) / 2
    scale = base.MODEL_SIZE / (raw_all.max(0) - raw_all.min(0)).max()
    z_min = ((raw_all - center) * scale)[:, 2].min()

    def to_model(raw):
        out = (np.asarray(raw) @ rot.T - center) * scale
        out[..., 2] -= z_min
        return out

    def to_mri_mm(p_model):
        """Model point -> original .obj / MRI coordinates in mm."""
        p = np.array(p_model, float)
        p[..., 2] += z_min
        return (p / scale + center) @ rot * 1000.0

    regions, surfaces = [], {}
    for m, (fname, color, alpha, label) in zip(meshes, base.REGIONS):
        surfaces[fname] = SurfaceMesh(to_model(m.vertices), np.asarray(m.faces), fname)
        md = m
        if len(m.faces) > base.MAX_FACES:
            try:
                md = m.simplify_quadric_decimation(face_count=base.MAX_FACES)
            except Exception:
                print(f"[tip] pip install fast-simplification  (makes {fname} render faster)")
        regions.append(dict(name=fname, label=label, v=to_model(md.vertices), f=np.asarray(md.faces),
                            color=color, alpha=alpha, on=True))
    mm_per_unit = 1000.0 / scale      # model units (shrunk metres) -> anatomical mm
    return regions, surfaces, mm_per_unit, to_mri_mm


def load_camera(w, h):
    if os.path.exists(CALIBRATION_FILE):
        d = np.load(CALIBRATION_FILE)
        K, dist = d["camera_matrix"].astype(np.float64), d["dist_coeffs"].astype(np.float64).ravel()
        if "image_size" in d:
            cw, ch = d["image_size"]
            if (cw, ch) != (w, h):          # calibrated at another resolution -> scale the intrinsics
                K = K.copy()
                K[0] *= w / cw
                K[1] *= h / ch
        print(f"Using {CALIBRATION_FILE}")
        return K, dist, True
    print(f"No {CALIBRATION_FILE} - using an approximate camera (run calibrate_camera.py for accuracy)")
    return base.camera_matrix(w, h), np.zeros(5), False


def rigid(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def view_matrix(view):
    """The placement chosen with the mouse/keys before locking, as a 4x4 matrix (model -> marker 0)."""
    A = np.eye(4)
    A[:3, :3] = view.M
    A[:3, 3] = view.pivot - view.M @ view.pivot + np.array([0, 0, view.lift])
    return A


# ----------------------------- the navigator -----------------------------
class Navigator:
    def __init__(self, K, dist, calibrated=False):
        self.K, self.dist, self.calibrated = K, dist, calibrated
        self.regions, self.surf, self.mm, self.to_mri_mm = load_scene()
        self.view = base.View(self.regions)
        self.detector = base.marker_detector()
        names = list(self.surf)
        self.brain = next(self.surf[n] for n in names if "brain" in n.lower())
        self.targets = [self.surf[n] for n in names if any(k in n.lower() for k in TARGET_KEYS)]
        self.margin = next((self.surf[n] for n in names if MARGIN_KEY in n.lower()), None)
        self.locked = False
        self.T = None                 # locked model -> camera transform
        self.lock_pose = None
        self.pose = None
        self.cursor = None
        self.log_writer = self.log_file = None
        self.show_trail = True
        self.reset_instrument()

    # ---------- state ----------
    def reset_instrument(self):
        self.depth_mm = 0.0
        self.azimuth = 0.0
        self.tilt = np.radians(TILT_DEG)
        self.hold = False
        self.trail = []
        self.entry = self.tip = self.axis = None
        self.result = None
        self._ray_key = None
        if self.locked:   # start with the cursor over the tumour so the tool appears there
            c = self.project(np.atleast_2d(self.margin.centre if self.margin else self.brain.centre))
            if c is not None:
                self.cursor = tuple(int(x) for x in c[0])

    def lock(self):
        if self.pose is None:
            return False
        R, t, _ = self.pose
        self.view.spin = False
        self.T = rigid(R, t) @ view_matrix(self.view)
        self.Tinv = np.linalg.inv(self.T)
        self.lock_pose = (R.copy(), t.copy())
        self.locked = True
        self.view.labels = False      # label lines would cross the instrument; n shows them again
        self.reset_instrument()
        return True

    def unlock(self):
        self.locked, self.T = False, None
        self.reset_instrument()

    # ---------- projection ----------
    def to_cam(self, p):
        return np.atleast_2d(p) @ self.T[:3, :3].T + self.T[:3, 3]

    def project(self, p):
        cam = self.to_cam(p)
        if (cam[:, 2] <= 1e-3).any():
            return None
        px, _ = cv2.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return px.reshape(-1, 2)

    def cursor_ray(self):
        """Ray from the camera through the mouse cursor, in model coordinates."""
        pt = cv2.undistortPoints(np.array([[self.cursor]], np.float64), self.K, self.dist).ravel()
        d_cam = np.array([pt[0], pt[1], 1.0])
        o = self.Tinv[:3, 3]
        d = self.Tinv[:3, :3] @ d_cam
        return o, d / np.linalg.norm(d)

    # ---------- instrument ----------
    def update_instrument(self):
        if not self.locked or self.cursor is None:
            return
        key = (self.cursor, self.hold)
        if key != self._ray_key and not self.hold:
            o, d = self.cursor_ray()
            hit = self.brain.raycast(o, d)
            if hit is None:   # cursor beside the brain: put the entry point level with the brain centre
                hit = o + d * np.dot(self.brain.centre - o, d)
            self.entry, self._ray_dir = hit, d
            self._ray_key = key
        if self.entry is None:
            return
        # approach axis: the line of sight, tilted by `tilt`, turned around it by `azimuth`
        d = self._ray_dir
        up = self.Tinv[:3, :3] @ np.array([0, -1.0, 0])          # camera 'up' in model coordinates
        e1 = np.cross(d, up)
        e1 /= np.linalg.norm(e1) + 1e-12
        e2 = np.cross(d, e1)
        side = np.cos(self.azimuth) * e1 + np.sin(self.azimuth) * e2
        self.axis = np.cos(self.tilt) * d + np.sin(self.tilt) * side   # direction the tool travels INTO the brain
        self.axis /= np.linalg.norm(self.axis)
        tip = self.entry + self.axis * (self.depth_mm / self.mm)
        if self.tip is None or np.linalg.norm(tip - self.tip) > 1e-9:
            self.tip = tip
            self.result = self.measure(tip)
            if self.show_trail or self.log_writer:
                self.trail.append(tip.copy())
                del self.trail[:-TRAIL_MAX]
            if self.log_writer:
                r = self.result
                self.log_writer.writerow([f"{time.time() - self.t_log:.3f}", *(f"{x:.2f}" for x in r["mri_mm"]),
                                          f"{self.depth_mm:.1f}", f"{r['dist_mm']:.2f}", r["status"]])

    def measure(self, tip):
        best = None
        for s in self.targets:
            q, d = s.closest(tip)
            if best is None or d < best[1]:
                best = (q, d, s)
        q, d, s = best
        inside = any(t.contains(tip) for t in self.targets)
        dist_mm = d * self.mm
        if inside:
            status, color = "INSIDE TUMOUR", (0, 0, 255)
        elif dist_mm <= CAUTION_MM:
            status, color = "VERY CLOSE", (0, 0, 255)
        elif dist_mm <= SAFE_MM:
            status, color = "APPROACHING", (0, 165, 255)
        else:
            status, color = "FAR", (0, 200, 0)
        margin_mm = margin_inside = None
        if self.margin is not None:
            margin_mm = self.margin.closest(tip)[1] * self.mm
            margin_inside = self.margin.contains(tip)
        return dict(closest=q, dist_mm=dist_mm, inside=inside, status=status, color=color,
                    margin_mm=margin_mm, margin_inside=margin_inside, mri_mm=self.to_mri_mm(tip),
                    in_brain=self.brain.contains(tip))

    # ---------- input ----------
    def on_mouse(self, event, x, y, flags, param):
        if not self.locked:
            self.view.on_mouse(event, x, y, flags, param)    # before locking the mouse places the brain
            return
        if event == cv2.EVENT_MOUSEMOVE:
            self.cursor = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.hold = not self.hold
            self.cursor = (x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.change_depth(DEPTH_STEP_MM if cv2.getMouseWheelDelta(flags) > 0 else -DEPTH_STEP_MM)

    def change_depth(self, dmm):
        self.depth_mm = float(np.clip(self.depth_mm + dmm, *DEPTH_RANGE_MM))

    def toggle_log(self):
        if self.log_writer:
            self.log_file.close()
            self.log_writer = None
            print("Saved tracking_log_nav.csv")
        else:
            self.log_file = open("tracking_log_nav.csv", "w", newline="")
            self.log_writer = csv.writer(self.log_file)
            self.log_writer.writerow(["time_s", "tip_x_mri_mm", "tip_y_mri_mm", "tip_z_mri_mm", "depth_mm",
                                      "dist_to_tumour_mm", "status"])
            self.t_log = time.time()

    def handle_key(self, key):
        """Returns 'quit', 'fullscreen' or None."""
        if key == -1:
            return None
        arrow = base.ARROWS.get(key)
        ch = None if arrow else key & 0xFF
        if ch in (ord("q"), 27):
            return "quit"
        if ch == ord("f"):
            return "fullscreen"
        if ch in (ord("l"), ord("L")):
            if self.locked:
                self.unlock()
            elif not self.lock():
                print("Cannot lock: marker 0 is not visible")
            return None
        if ch == ord("n"):
            self.view.labels = not self.view.labels
        elif ch == ord("]"):
            self.view.change_opacity(self.regions, 0.1)
        elif ch == ord("["):
            self.view.change_opacity(self.regions, -0.1)
        elif ch is not None and ord("1") <= ch < ord("1") + len(self.regions):
            self.regions[ch - ord("1")]["on"] ^= True
        elif ch == ord("c"):
            self.toggle_log()
        elif not self.locked:
            if ch != ord("l"):
                self.view.handle_key(key, self.regions)     # rotate / zoom / flip the brain placement
        elif ch == ord("w") or arrow == "up":
            self.change_depth(DEPTH_STEP_MM)
        elif ch == ord("s") or arrow == "down":
            self.change_depth(-DEPTH_STEP_MM)
        elif ch == ord("a") or arrow == "left":
            self.azimuth -= np.radians(ROTATE_STEP_DEG)
        elif ch == ord("d") or arrow == "right":
            self.azimuth += np.radians(ROTATE_STEP_DEG)
        elif ch == ord("z"):
            self.tilt = min(self.tilt + np.radians(5), np.radians(80))
        elif ch == ord("x"):
            self.tilt = max(self.tilt - np.radians(5), 0.0)
        elif ch == ord("h"):
            self.hold = not self.hold
        elif ch == ord("r"):
            self.reset_instrument()
        elif ch == ord("t"):
            self.show_trail = not self.show_trail
        elif ch == ord("k"):
            self.trail = []
        return None

    # ---------- one frame ----------
    def process(self, frame):
        corners, ids, _ = self.detector.detectMarkers(frame)
        self.pose = base.get_pose(corners, ids, base.MARKER_ID, base.MARKER_SIZE, self.K, self.dist)
        if not self.locked:
            self.view.step()
            if self.pose:
                R, t, _ = self.pose
                self.draw_model(frame, rigid(R, t) @ view_matrix(self.view))
            else:
                base.put_text(frame, "Show marker 0 to the camera", (20, 40), (0, 0, 255), 0.8)
        else:
            self.update_instrument()
            self.draw_model(frame, self.T, cached=True)
            self.draw_navigation(frame)
        self.draw_hud(frame)
        return frame

    # ---------- drawing ----------
    def _draw_model_raw(self, frame, T):
        # base.draw_model() wants (R, t, view); the full transform is already in T, so pass an identity view
        base.draw_model(frame, self.regions, T[:3, :3], T[:3, 3], self.K, _IdentityView(self.view.labels))

    def draw_model(self, frame, T, cached=False):
        """When the brain is locked it never moves, so it is drawn ONCE and re-used every frame (~10x faster).
        The overlay is linear in the camera image: out = A * frame + B, found by drawing on two plain images."""
        if not cached:
            self._draw_model_raw(frame, T)
            return
        key = (tuple(r["on"] for r in self.regions), tuple(round(r["alpha"], 3) for r in self.regions),
               self.view.labels, frame.shape, self.T.tobytes())
        if getattr(self, "_cache_key", None) != key:
            b = np.zeros(frame.shape, np.uint8)
            g = np.full(frame.shape, 200, np.uint8)
            self._draw_model_raw(b, T)
            self._draw_model_raw(g, T)
            B = b.astype(np.float32)
            self._A = (g.astype(np.float32) - B) / 200.0
            self._B = B
            self._cache_key = key
        frame[:] = np.clip(frame * self._A + self._B, 0, 255).astype(np.uint8)

    def _line(self, frame, a, b, color, th, dashed=False):
        px = self.project(np.vstack([a, b]))
        if px is None:
            return
        p0, p1 = (tuple(int(round(v)) for v in p) for p in px)
        if not dashed:
            cv2.line(frame, p0, p1, color, th, cv2.LINE_AA)
            return
        n = max(int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 8), 1)
        for k in range(0, n, 2):
            s0, s1 = k / n, min((k + 1) / n, 1)
            q0 = (int(p0[0] + (p1[0] - p0[0]) * s0), int(p0[1] + (p1[1] - p0[1]) * s0))
            q1 = (int(p0[0] + (p1[0] - p0[0]) * s1), int(p0[1] + (p1[1] - p0[1]) * s1))
            cv2.line(frame, q0, q1, color, th, cv2.LINE_AA)

    def draw_navigation(self, frame):
        if self.tip is None or self.result is None:
            base.put_text(frame, "Move the mouse over the brain to bring in the instrument", (20, 40), (0, 255, 255), 0.7)
            return
        r = self.result
        # trail
        if self.show_trail and len(self.trail) > 1:
            px = self.project(np.array(self.trail))
            if px is not None:
                cv2.polylines(frame, [np.round(px).astype(np.int32)], False, (255, 200, 0), 2, cv2.LINE_AA)
        # closest point on the tumour + distance line
        if not r["inside"]:
            self._line(frame, self.tip, r["closest"], r["color"], 2, dashed=True)
            qp = self.project(r["closest"])
            if qp is not None:
                cv2.circle(frame, tuple(int(v) for v in qp[0]), 5, r["color"], -1, cv2.LINE_AA)
        # instrument: part inside the brain (entry -> tip) dashed, the rest solid, a handle at the end
        back = self.tip - self.axis * (SHAFT_MM / self.mm)
        if self.depth_mm > 0:
            self._line(frame, self.entry, back, (30, 30, 30), 9)
            self._line(frame, self.entry, back, (220, 220, 220), 5)
            self._line(frame, self.tip, self.entry, (0, 255, 255), 3, dashed=True)
        else:
            self._line(frame, self.tip, back, (30, 30, 30), 9)
            self._line(frame, self.tip, back, (220, 220, 220), 5)
        handle = back + self.axis * (SHAFT_MM * 0.3 / self.mm)
        self._line(frame, back, handle, (40, 40, 40), 15)
        self._line(frame, back, handle, (150, 110, 60), 11)
        ep, tp = self.project(self.entry), self.project(self.tip)
        if ep is not None and self.depth_mm > 0:
            cv2.circle(frame, tuple(int(v) for v in ep[0]), 7, (0, 255, 255), 2, cv2.LINE_AA)
        if tp is not None:
            c = tuple(int(v) for v in tp[0])
            cv2.circle(frame, c, 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, c, 7, r["color"], -1, cv2.LINE_AA)
        if r["status"] in ("VERY CLOSE", "INSIDE TUMOUR"):
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)

    def draw_hud(self, frame):
        h, w = frame.shape[:2]
        lines = []
        if self.locked:
            lines.append(("Brain: LOCKED", (0, 255, 0), 0.6))
            if self.pose is None:
                lines.append(("Marker: not visible (fine - brain is locked)", (200, 200, 200), 0.5))
            else:
                R, t, _ = self.pose
                moved = np.linalg.norm(t - self.lock_pose[1]) * 1000
                if moved > MOVE_WARN_MM:
                    lines.append((f"Marker/camera moved {moved:.0f} mm - press L twice to re-lock", (0, 165, 255), 0.5))
                else:
                    lines.append(("Marker: still in place", (200, 200, 200), 0.5))
            lines.append((f"Instrument: mouse{'  (HELD)' if self.hold else ''}", (255, 255, 255), 0.55))
            if self.result:
                r = self.result
                lines.append((f"{r['status']}", r["color"], 0.9))
                if r["inside"]:
                    lines.append((f"{r['dist_mm']:.1f} mm inside the tumour edge", r["color"], 0.6))
                else:
                    lines.append((f"{r['dist_mm']:.1f} mm to tumour core", r["color"], 0.7))
                if r["margin_mm"] is not None:
                    where = "inside" if r["margin_inside"] else "to"
                    lines.append((f"{r['margin_mm']:.1f} mm {where} whole-tumour edge (oedema)", (0, 200, 0), 0.5))
                x, y, z = r["mri_mm"]
                lines.append((f"Tip (MRI mm)  X {x:6.1f}  Y {y:6.1f}  Z {z:6.1f}", (255, 255, 255), 0.5))
                lines.append((f"Depth {self.depth_mm:+.0f} mm  tilt {np.degrees(self.tilt):.0f}  "
                              f"turn {np.degrees(self.azimuth) % 360:.0f} deg  "
                              f"{'in brain' if r['in_brain'] else 'outside brain'}", (255, 255, 255), 0.5))
            if self.log_writer:
                lines.append(("REC  (c to stop)", (0, 0, 255), 0.55))
        else:
            lines.append(("Brain: LIVE (follows marker 0)", (0, 255, 255), 0.6))
            lines.append(("Place it, then press L to lock" if self.pose else "Marker 0 not visible",
                          (255, 255, 255), 0.55))
        if not self.calibrated:
            lines.append(("approx. camera - run calibrate_camera.py", (160, 160, 160), 0.45))
        lines.append(("Simulation only - not clinical safety margins", (160, 160, 160), 0.45))

        pw = 470
        x0 = w - pw - 15
        y = 20
        box_h = sum(int(34 * s) + 8 for _, _, s in lines) + 16
        roi = frame[10:min(10 + box_h, h), x0 - 10:w - 5]
        roi[:] = (roi * 0.3).astype(frame.dtype)
        for text, col, size in lines:
            y += int(34 * size) + 8
            cv2.putText(frame, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, size, col, 2 if size >= 0.6 else 1, cv2.LINE_AA)

        help_ = ("mouse: move tool   wheel/W S: deeper/back   A D: turn   Z X: tilt   click/h: hold   r: reset   "
                 "t: trail   c: record   L: unlock   1-4 regions   q: quit") if self.locked else \
                ("drag/arrows/WASD: rotate   wheel/z x: zoom   u: flip   space: spin   r: reset   "
                 "L: LOCK brain   1-4 regions   [ ]: opacity   n: labels   q: quit")
        base.put_text(frame, help_, (20, h - 20), (255, 255, 255), 0.5)


class _IdentityView:
    """Stands in for ar_tumour.View when the placement is already baked into the transform."""
    def __init__(self, labels):
        self.labels = labels

    @staticmethod
    def apply(pts):
        return pts


# ----------------------------- main -----------------------------
def main():
    cap = base.open_camera()
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not open webcam - try CAMERA_INDEX = 1 in ar_tumour.py")
    h, w = frame.shape[:2]
    K, dist, calibrated = load_camera(w, h)
    nav = Navigator(K, dist, calibrated)
    win = "AR Surgical Navigation"
    full = base.make_window(win)
    cv2.setMouseCallback(win, nav.on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(win, nav.process(frame))
        action = nav.handle_key(cv2.waitKeyEx(1))
        if action == "quit":
            break
        if action == "fullscreen":
            full = not full
            base.set_fullscreen(win, full)

    if nav.log_writer:
        nav.toggle_log()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
