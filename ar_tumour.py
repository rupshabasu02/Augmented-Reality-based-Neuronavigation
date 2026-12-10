"""AR tumour overlay: shows the brain + tumour regions standing on ArUco marker 0, live from the webcam.

Controls (click on the camera window first):
  Mouse drag      = rotate the model        Mouse wheel   = zoom
  Arrow keys/WASD = rotate                  + / -         = zoom in / out
  Space           = auto-spin 360 on/off    r             = reset view
  l               = labels on/off           1-4           = show/hide each region
  f               = full screen on/off      q or Esc      = quit
  u               = flip the model 180 (upside down / upright)
  [ / ]           = brain less / more opaque
"""
import cv2
import numpy as np
import trimesh

# ------------------------- SETTINGS (edit these) -------------------------
REGIONS = [
    # (obj file,                     colour (BGR),     opacity, label shown on screen)  -> outer region first
    ("patient_327_brain.obj",         (180, 130, 255), 0.70, "Brain"),            # pink, mostly solid
    ("patient_327_whole_tumour.obj",  (0, 200, 0),     0.45, "Whole tumour (incl. oedema)"),
    ("patient_327_tumour_core.obj",   (0, 220, 255),   0.6,  "Tumour core (necrotic + non-enhancing)"),
    ("patient_327_enhancing.obj",     (0, 0, 255),     0.9,  "Enhancing tumour (active)"),
]
# The .obj files keep the axes of the MRI they came from, which often puts the top of the head along -z
# (the brain then stands upside down). This turn is applied once when the files are loaded, so the brain
# stands upright by default. (180, 0, 0) = flip upside down. If YOUR brain now stands upside down, use (0, 0, 0);
# if it lies on its side, try (90, 0, 0) or (-90, 0, 0). The robot path follows whatever you choose.
MODEL_ROTATION_DEG = (180.0, 0.0, 0.0)   # turn about x, then y, then z, in degrees
MARKER_ID = 0
MARKER_SIZE = 0.05   # side of the BLACK square of marker 0, in metres (5 cm = 0.05)
MODEL_SIZE = 0.10    # how big the model looks on the table, in metres
MAX_FACES = 4000     # fewer faces = faster
CAMERA_INDEX = 0     # change to 1 if the wrong camera opens
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720   # ask the webcam for HD
START_FULLSCREEN = True
# --------------------------------------------------------------------------

ARROWS = {  # key codes from cv2.waitKeyEx (Windows, Linux, macOS)
    2424832: "left", 2555904: "right", 2490368: "up", 2621440: "down",
    65361: "left", 65363: "right", 65362: "up", 65364: "down",
    63234: "left", 63235: "right", 63232: "up", 63233: "down",
}


# ----------------------------- camera / window -----------------------------
def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    return cap


def make_window(name, view=None):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, 1280, 720)
    set_fullscreen(name, START_FULLSCREEN)
    if view is not None:
        cv2.setMouseCallback(name, view.on_mouse)
    return START_FULLSCREEN


def set_fullscreen(name, on):
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def camera_matrix(w, h):
    return np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)  # approximate, fine for a demo


# ----------------------------- model -----------------------------
def load_regions():
    meshes = [trimesh.load(r[0], force="mesh") for r in REGIONS]
    rx, ry, rz = np.radians(MODEL_ROTATION_DEG)
    T = (trimesh.transformations.rotation_matrix(rz, [0, 0, 1]) @ trimesh.transformations.rotation_matrix(ry, [0, 1, 0])
         @ trimesh.transformations.rotation_matrix(rx, [1, 0, 0]))
    for m in meshes:
        m.apply_transform(T)     # same turn for every region, so they stay aligned
    all_v = np.vstack([m.vertices for m in meshes])
    center = (all_v.min(0) + all_v.max(0)) / 2
    scale = MODEL_SIZE / (all_v.max(0) - all_v.min(0)).max()

    regions = []
    for m, (fname, color, alpha, label) in zip(meshes, REGIONS):
        if len(m.faces) > MAX_FACES:
            try:
                m = m.simplify_quadric_decimation(face_count=MAX_FACES)
            except Exception:
                print(f"[tip] pip install fast-simplification  (makes {fname} render faster)")
        v = ((m.vertices - center) * scale).astype(np.float64)
        regions.append(dict(name=fname, label=label, v=v, f=np.asarray(m.faces),
                            color=color, alpha=alpha, on=True))

    z_min = min(r["v"][:, 2].min() for r in regions)   # stand the model on the marker
    for r in regions:
        r["v"][:, 2] -= z_min
    return regions


class View:
    """Rotation / zoom chosen by the user. apply() moves any model points the same way,
    so the drawing, the tool distances and the robot path always stay in agreement."""

    def __init__(self, regions):
        self.all_v = np.vstack([r["v"] for r in regions])
        lo, hi = self.all_v.min(0), self.all_v.max(0)
        self.pivot = (lo + hi) / 2
        self.labels = True
        self.reset()
        self._drag = None
        self.buttons = []      # [(x1, y1, x2, y2, action)], filled by draw_buttons()
        self.pending = None    # action for the main program (e.g. 'robot')

    def reset(self):
        self.yaw, self.pitch, self.zoom, self.spin = 0.0, 0.0, 1.0, False
        self.update()

    def update(self):
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        self.M = self.zoom * (Rz @ Rx)
        moved = (self.all_v - self.pivot) @ self.M.T + self.pivot
        self.lift = -moved[:, 2].min()          # keep the model standing on the marker

    def apply(self, pts):
        out = (pts - self.pivot) @ self.M.T + self.pivot
        out[..., 2] += self.lift
        return out

    def flip(self):
        """Turn the model 180 degrees (upside down <-> upright)."""
        self.pitch = float(np.arctan2(np.sin(self.pitch + np.pi), np.cos(self.pitch + np.pi)))

    def change_opacity(self, regions, delta):
        for r in regions:
            if "brain" in r["name"].lower():
                r["alpha"] = float(np.clip(r["alpha"] + delta, 0.1, 1.0))

    def step(self):
        if self.spin:
            self.yaw += np.radians(1.5)
            self.update()

    def do(self, action):
        if action == "zoom_in":
            self.zoom = min(self.zoom * 1.2, 4)
        elif action == "zoom_out":
            self.zoom = max(self.zoom / 1.2, 0.3)
        elif action == "reset":
            self.reset()
        elif action == "labels":
            self.labels = not self.labels
        elif action == "spin":
            self.spin = not self.spin
        elif action == "flip":
            self.flip()
        else:
            self.pending = action
        self.update()

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for x1, y1, x2, y2, action in self.buttons:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.do(action)
                    return
            self._drag = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self._drag:
            dx, dy = x - self._drag[0], y - self._drag[1]
            self._drag = (x, y)
            self.yaw += np.radians(dx * 0.5)
            p = self.pitch + np.radians(dy * 0.5)
            self.pitch = float(np.arctan2(np.sin(p), np.cos(p)))   # free rotation, no stop at +-180
            self.update()
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.zoom = float(np.clip(self.zoom * (1.1 if cv2.getMouseWheelDelta(flags) > 0 else 1 / 1.1), 0.3, 4))
            self.update()

    def handle_key(self, key, regions):
        """Returns 'quit', 'fullscreen' or None."""
        ch = key & 0xFF if key not in ARROWS else None
        a = ARROWS.get(key)
        step = np.radians(10)
        if ch in (ord("q"), 27):
            return "quit"
        if ch == ord("f"):
            return "fullscreen"
        if a == "left" or ch == ord("a"):
            self.yaw -= step
        elif a == "right" or ch == ord("d"):
            self.yaw += step
        elif a == "up" or ch == ord("w"):
            self.pitch -= step
        elif a == "down" or ch == ord("s"):
            self.pitch += step
        elif ch in (ord("+"), ord("="), ord("z"), 43):
            self.zoom = min(self.zoom * 1.2, 4)
        elif ch in (ord("-"), ord("_"), ord("x"), 45):
            self.zoom = max(self.zoom / 1.2, 0.3)
        elif ch == ord(" "):
            self.spin = not self.spin
        elif ch == ord("r"):
            self.reset()
        elif ch == ord("l"):
            self.labels = not self.labels
        elif ch == ord("u"):
            self.flip()
        elif ch == ord("]"):
            self.change_opacity(regions, 0.1)
        elif ch == ord("["):
            self.change_opacity(regions, -0.1)
        elif ch is not None and ord("1") <= ch < ord("1") + len(regions):
            regions[ch - ord("1")]["on"] ^= True
        self.update()
        return None


# ----------------------------- drawing -----------------------------
def project(p, R, t, K):
    c = np.atleast_2d(p) @ R.T + t
    uv = c @ K.T
    return uv[:, :2] / uv[:, 2:3]


def draw_mesh(frame, r, R, t, K, view=None):
    v = view.apply(r["v"]) if view is not None else r["v"]
    vc = v @ R.T + t                           # vertices in camera coordinates
    if (vc[:, 2] <= 1e-3).any():
        return
    uv = vc @ K.T
    uv = uv[:, :2] / uv[:, 2:3]

    tri = vc[r["f"]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = tri.mean(1)
    viewdir = c / np.linalg.norm(c, axis=1, keepdims=True)
    shade = 0.35 + 0.65 * np.abs((n * viewdir).sum(1))   # simple lighting
    order = np.argsort(-c[:, 2])                          # far faces first

    layer = np.zeros_like(frame)
    mask = np.zeros(frame.shape[:2], np.uint8)
    pts = np.round(uv[r["f"]]).astype(np.int32)
    col = np.array(r["color"], float)
    for i in order:
        cv2.fillConvexPoly(layer, pts[i], (col * shade[i]).tolist(), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask, pts[i], 255)

    blended = cv2.addWeighted(frame, 1 - r["alpha"], layer, r["alpha"], 0)
    frame[mask > 0] = blended[mask > 0]
    # outline so the region stands out on any background (white phone screen, table...)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge = tuple(int(c * 0.55) for c in r["color"])
    cv2.drawContours(frame, contours, -1, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.drawContours(frame, contours, -1, edge if r["alpha"] < 0.5 else r["color"], 2, cv2.LINE_AA)


def draw_model(frame, regions, R, t, K, view):
    for r in regions:
        if r["on"]:
            draw_mesh(frame, r, R, t, K, view)
    if not view.labels:
        return
    shown = [r for r in regions if r["on"]]
    if not shown:
        return
    # labels in a column on the left, with a line to each region, so they never cover the model
    for i, r in enumerate(shown):
        anchor = project(view.apply(r["v"]).mean(0), R, t, K)[0].astype(int)
        pos = (20, 170 + 32 * i)
        (tw, _), _ = cv2.getTextSize(r["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.line(frame, (pos[0] + tw + 6, pos[1] - 6), tuple(anchor), r["color"], 1, cv2.LINE_AA)
        cv2.circle(frame, tuple(anchor), 4, r["color"], -1)
        put_text(frame, r["label"], pos, r["color"], 0.55)


def draw_path_depth(frame, pts, R, t, K, depth_ref, front, color, thickness, closed=False):
    """Draws a 3D line in two passes: the part BEHIND depth_ref (call before the model, so the model covers it)
    and the part IN FRONT (call after the model). This makes a loop look like it goes AROUND the tumour."""
    if pts is None or len(pts) < 2:
        return
    p = np.vstack([pts, pts[:1]]) if closed else np.asarray(pts)
    cam = p @ R.T + t
    if (cam[:, 2] <= 1e-3).any():
        return
    uv = cam @ K.T
    px = np.round(uv[:, :2] / uv[:, 2:3]).astype(np.int32)
    mid_z = (cam[:-1, 2] + cam[1:, 2]) / 2
    keep = mid_z <= depth_ref if front else mid_z > depth_ref
    col = color if front else tuple(int(c * 0.6) for c in color)
    for k in np.nonzero(keep)[0]:
        cv2.line(frame, tuple(map(int, px[k])), tuple(map(int, px[k + 1])), col, thickness, cv2.LINE_AA)


def put_text(frame, text, pos, color, size=0.6):
    """Text on a dark box so it is readable on any background."""
    th = 1 if size < 0.6 else 2
    (tw, tht), base_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, th)
    x, y = pos
    x1, y1 = max(x - 4, 0), max(y - tht - 6, 0)
    x2, y2 = min(x + tw + 4, frame.shape[1]), min(y + base_ + 2, frame.shape[0])
    if x2 > x1 and y2 > y1:
        frame[y1:y2, x1:x2] = (frame[y1:y2, x1:x2] * 0.3).astype(frame.dtype)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, th, cv2.LINE_AA)


def draw_legend(frame, regions, view):
    h = frame.shape[0]
    for i, r in enumerate(regions):
        put_text(frame, f"[{i + 1}] {r['label']}  {'ON' if r['on'] else 'off'}",
                 (20, h - 60 - 26 * i), r["color"], 0.55)
    put_text(frame, f"drag/arrows: rotate   wheel, z/x or buttons: zoom ({view.zoom:.1f}x)   space: spin   "
                    f"u: flip   [ ]: brain opacity   r: reset   l: labels   f: full screen   q: quit", (20, h - 25), (255, 255, 255), 0.5)


def draw_buttons(frame, view, extra=()):
    """Big clickable buttons on the right side of the window."""
    items = [("Zoom +", "zoom_in"), ("Zoom -", "zoom_out"), ("Rotate 360", "spin"),
             ("Flip 180", "flip"), ("Labels", "labels"), ("Reset", "reset"), *extra]
    w = frame.shape[1]
    bw, bh, gap = 190, 52, 10
    x1 = w - bw - 15
    view.buttons = []
    for i, (text, action) in enumerate(items):
        y1 = 15 + i * (bh + gap)
        active = (action == "spin" and view.spin) or (action == "labels" and view.labels)
        roi = frame[y1:y1 + bh, x1:x1 + bw]
        roi[:] = (roi * 0.25 + np.array((90, 60, 20) if active else (40, 40, 40)) * 0.75).astype(frame.dtype)
        cv2.rectangle(frame, (x1, y1), (x1 + bw, y1 + bh), (255, 255, 255), 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.putText(frame, text, (x1 + (bw - tw) // 2, y1 + (bh + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
        view.buttons.append((x1, y1, x1 + bw, y1 + bh, action))


def marker_detector():
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                   cv2.aruco.DetectorParameters())


_last_pose = {}   # marker id -> last rotation, to keep the pose from jumping between the two solutions


def get_pose(corners, ids, marker_id, size, K, dist):
    """Pose of a marker. A flat square always has TWO possible poses (the 'flip ambiguity'); picking the
    wrong one makes the model tilt or flip for a frame. Keep the one that faces the camera and is closest
    to the previous frame."""
    if ids is None or marker_id not in ids.flatten():
        _last_pose.pop(marker_id, None)
        return None
    c = corners[list(ids.flatten()).index(marker_id)].reshape(4, 2)
    s = size / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, c.astype(np.float32), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not n:
        return None
    errs = np.ravel(errs) if errs is not None and len(errs) else np.zeros(n)
    cands = []
    for rv, tv, e in zip(rvecs, tvecs, errs):
        R, _ = cv2.Rodrigues(rv)
        if R[2, 2] < 0:                          # marker's z axis must point towards the camera
            cands.append((float(e), R, tv.ravel(), rv))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    best = cands[0]
    prev = _last_pose.get(marker_id)
    if prev is not None and len(cands) > 1 and cands[1][0] < 3 * cands[0][0] + 0.5:
        # both fit about equally well -> take the one closest to the previous frame (no sudden flips)
        best = min(cands, key=lambda x: np.linalg.norm(x[1] - prev))
    _last_pose[marker_id] = best[1]
    return best[1], best[2], best[3]


# ----------------------------- main -----------------------------
def main():
    regions = load_regions()
    view = View(regions)
    cap = open_camera()
    win = "AR Tumour"
    full = make_window(win, view)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not open webcam - try CAMERA_INDEX = 1")
    h, w = frame.shape[:2]
    K, dist = camera_matrix(w, h), np.zeros(5)
    detector = marker_detector()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view.step()
        corners, ids, _ = detector.detectMarkers(frame)
        pose = get_pose(corners, ids, MARKER_ID, MARKER_SIZE, K, dist)
        if pose:
            R, t, _ = pose
            draw_model(frame, regions, R, t, K, view)
        else:
            put_text(frame, "Show marker 0 to the camera", (20, 40), (0, 0, 255), 0.8)
        draw_legend(frame, regions, view)
        draw_buttons(frame, view)

        cv2.imshow(win, frame)
        action = view.handle_key(cv2.waitKeyEx(1), regions)
        if action == "quit":
            break
        if action == "fullscreen":
            full = not full
            set_fullscreen(win, full)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
