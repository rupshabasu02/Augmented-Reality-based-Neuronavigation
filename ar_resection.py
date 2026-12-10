"""AR tumour RESECTION simulator - remove the tumour layer by layer, the way it is done under a microscope.

Why layers? A surgeon looks DOWN at the brain (through the microscope = here, the webcam) and removes tissue from
the top down, one thin layer at a time, tracing the edge of the tumour in each layer. A mouse is 2D, so it maps
exactly onto one layer: the tool tip is always precisely under the cursor, and W/S (or the wheel) take you one
layer deeper / shallower. No guessing depth, no jumping.

What you see after pressing L (lock):
  * the brain and tumour faintly in 3D (the 'ghost')
  * the CURRENT LAYER drawn at its true depth: red = tumour still to remove, black = already removed (the cavity),
    green = oedema margin, pink = healthy brain, yellow line = the tumour edge to trace in this layer
  * bottom-left: the same layer as a flat 'MRI slice' view, with a depth bar showing which layers still have tumour
  * right: what is under the tip, distance to the nearest tumour left in this layer, % of tumour removed,
    and how much HEALTHY brain you removed by mistake (the number a surgeon wants to keep at zero)

Controls
  BEFORE LOCK: place the brain exactly as in ar_navigation.py (drag/arrows rotate, wheel/z x zoom, u flip), L = lock
  AFTER LOCK:  mouse = move the tool tip           HOLD left button = remove tissue (suction on)
               W / S, up / down, or wheel = one layer deeper / shallower
               g = go to the next layer that still has tumour        m = target: core+enhancing  <->  whole tumour
               t = tool size (3 / 5 / 8 mm)   z = undo last stroke   r = restart the resection
               e = export the resection plan (tumour outline of every layer) to resection_plan.csv (for the robot)
               L = unlock   1-4 regions   [ ] brain opacity   f = full screen   q = quit
TIP: point the webcam DOWN at the marker (like a surgical microscope above the patient). The layers are cut
perpendicular to the camera's line of sight, so the camera direction is the surgical approach direction.
Simulation for teaching / demonstration only - not a clinical tool.
"""
import csv
import cv2
import numpy as np
import ar_tumour as base
import ar_navigation as navlib

# ------------------------- RESECTION SETTINGS (edit these) -------------------------
LAYER_MM = 2.0                 # thickness of one layer
PIXEL_MM = 0.5                 # in-layer resolution
TOOL_SIZES_MM = (3.0, 5.0, 8.0)  # tool tip diameters to choose from with t (suction / ultrasonic aspirator)
HEALTHY_WARN_CC = 0.5          # healthy brain removed above this turns the counter red
RESIDUAL_PX = 6                # a layer counts as 'clear' when fewer tumour pixels than this are left
GHOST_ALPHA = {"brain": 0.18, "whole": 0.10, "core": 0.12, "enhancing": 0.25}   # 3D model while resecting
# ----------------------------------------------------------------------------------------

C_BRAIN, C_OEDEMA, C_TUMOUR = (180, 130, 255), (0, 200, 0), (0, 0, 235)
C_CAVITY, C_DAMAGE, C_EDGE = (25, 25, 25), (0, 110, 255), (0, 255, 255)


def _fill(mask):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cs, -1, 255, -1)
    return out


def slice_mask(tri, h, lo, size, px):
    """Filled cross-section of a mesh (triangles (n,3,3)) with the plane z = h, as a bool image."""
    mask = np.zeros((size[1], size[0]), np.uint8)
    d = tri[:, :, 2] - (h + 1e-9)
    sel = (d.min(1) < 0) & (d.max(1) > 0)
    if not sel.any():
        return mask > 0
    t, td = tri[sel][:, :, :2], d[sel]
    pts, hits = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = td[:, a], td[:, b]
        hit = (da < 0) != (db < 0)
        s = np.where(hit, da / np.where(hit, da - db, 1), 0)[:, None]
        pts.append(t[:, a] + s * (t[:, b] - t[:, a]))
        hits.append(hit)
    pts, hits = np.stack(pts, 1), np.stack(hits, 1)
    ok = hits.sum(1) == 2
    lines = pts[ok][hits[ok]].reshape(-1, 2, 2)
    p = np.round((lines - lo) / px).astype(np.int32)
    cv2.polylines(mask, list(p), False, 255, 2)
    return _fill(mask) > 0


class ResectionApp(navlib.Navigator):
    """Placement + lock come from ar_navigation.Navigator; after locking this class takes over."""

    # ---------------- building the layers ----------------
    def lock(self):
        if not super().lock():
            return False
        print("Building the layers ...")
        self._saved_alpha = [r["alpha"] for r in self.regions]
        for r in self.regions:
            for k, a in GHOST_ALPHA.items():
                if k in r["name"].lower():
                    r["alpha"] = a
        A = self.T[:3, :3]
        self.s = float(np.cbrt(np.linalg.det(A)))          # placement zoom
        self.Rc = A / self.s                               # model -> camera-aligned axes
        self.tc = self.T[:3, 3]
        u = 1.0 / self.mm                                  # model units per mm
        self.px, lz = PIXEL_MM * u, LAYER_MM * u
        q = lambda v: v @ self.Rc.T                         # noqa: E731
        self.brain_tri = q(self.brain.v)[self.brain.f]
        bq = self.brain_tri.reshape(-1, 3)
        self.lo = bq[:, :2].min(0) - 6 * self.px
        self.size = np.ceil((bq[:, :2].max(0) + 6 * self.px - self.lo) / self.px).astype(int)
        t_tris = [q(s.v)[s.f] for s in self.targets]
        w_tri = q(self.margin.v)[self.margin.f] if self.margin is not None else None
        z0 = bq[:, 2].min()
        z1 = max(tt[:, :, 2].max() for tt in t_tris + ([w_tri] if w_tri is not None else []))
        self.zs = np.arange(z0 + lz / 2, z1 + lz, lz)
        self.z0 = z0
        sh = (len(self.zs), self.size[1], self.size[0])
        self.target = np.zeros(sh, bool)
        self.whole = np.zeros(sh, bool)
        for k, h in enumerate(self.zs):
            for tt in t_tris:
                self.target[k] |= slice_mask(tt, h, self.lo, self.size, self.px)
            self.whole[k] = self.target[k] | (slice_mask(w_tri, h, self.lo, self.size, self.px)
                                              if w_tri is not None else False)
        self._brain = {}
        self.removed = np.zeros(sh, bool)
        self.voxel_cc = PIXEL_MM * PIXEL_MM * LAYER_MM / 1000.0
        self.mode = "target"
        self.tool_i = 1
        self.cutting = False
        self.undo = []
        self.version = 0
        self._stats_v = self._img_key = self._dt_key = None
        self.layer = self.next_tumour_layer(-1)
        self.last_px = None
        print(f"{len(self.zs)} layers of {LAYER_MM} mm, tumour {self.target.sum() * self.voxel_cc:.1f} cc "
              f"(whole tumour {self.whole.sum() * self.voxel_cc:.1f} cc)")
        return True

    def unlock(self):
        if self.locked and hasattr(self, "_saved_alpha"):
            for r, a in zip(self.regions, self._saved_alpha):
                r["alpha"] = a
        super().unlock()

    def brain_layer(self, k):
        if k not in self._brain:
            self._brain[k] = slice_mask(self.brain_tri, self.zs[k], self.lo, self.size, self.px) | self.whole[k]
        return self._brain[k]

    @property
    def goal(self):
        return self.target if self.mode == "target" else self.whole

    def next_tumour_layer(self, after):
        left = (self.goal & ~self.removed).sum((1, 2)) >= RESIDUAL_PX
        ks = np.nonzero(left)[0]
        if not len(ks):
            return max(after, 0)
        deeper = ks[ks > after]
        return int(deeper[0] if len(deeper) else ks[0])

    # ---------------- geometry ----------------
    def layer_depth_mm(self, k):
        return (self.zs[k] - self.z0) * self.mm

    def q_to_cam(self, qp):
        return self.s * np.asarray(qp) + self.tc

    def grid_to_q(self, col, row, k):
        return np.array([self.lo[0] + col * self.px, self.lo[1] + row * self.px, self.zs[k]])

    def cursor_to_grid(self):
        if self.cursor is None:
            return None
        n = cv2.undistortPoints(np.array([[self.cursor]], np.float64), self.K, self.dist).ravel()
        zc = self.s * self.zs[self.layer] + self.tc[2]
        qp = (np.array([n[0] * zc, n[1] * zc, zc]) - self.tc) / self.s
        return (qp[0] - self.lo[0]) / self.px, (qp[1] - self.lo[1]) / self.px

    def homography(self, k):
        W, H = self.size
        g = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
        cam = self.q_to_cam(np.array([self.grid_to_q(c, r, k) for c, r in g]))
        img = (cam @ self.K.T)
        img = (img[:, :2] / img[:, 2:3]).astype(np.float32)
        return cv2.getPerspectiveTransform(g, img), img

    # ---------------- cutting ----------------
    def tool_r_px(self):
        return max(1, int(round(TOOL_SIZES_MM[self.tool_i] / 2 / PIXEL_MM)))

    def cut_to(self, gp):
        p = (int(round(gp[0])), int(round(gp[1])))
        stamp = np.zeros(self.removed.shape[1:], np.uint8)
        r = self.tool_r_px()
        a = self.last_px or p
        cv2.line(stamp, a, p, 1, 2 * r + 1)
        cv2.circle(stamp, p, r, 1, -1)
        k = self.layer
        new = (stamp > 0) & self.brain_layer(k) & ~self.removed[k]
        if new.any():
            self.removed[k] |= new
            self.version += 1
        self.last_px = p

    def start_stroke(self):
        self.undo.append((self.layer, self.removed[self.layer].copy()))
        del self.undo[:-30]
        self.cutting, self.last_px = True, None

    # ---------------- numbers ----------------
    def stats(self):
        key = (self.version, self.mode)
        if self._stats_v != key:
            g, rm = self.goal, self.removed
            total = g.sum()
            done = (rm & g).sum()
            per_layer = (g & ~rm).sum((1, 2))
            self._stats = dict(
                total_cc=total * self.voxel_cc, done_cc=done * self.voxel_cc,
                pct=100.0 * done / max(total, 1),
                healthy_cc=(rm & ~self.whole).sum() * self.voxel_cc,
                oedema_cc=(rm & self.whole & ~self.target).sum() * self.voxel_cc if self.mode == "target" else None,
                per_layer=per_layer, has_goal=g.sum((1, 2)),
                layers_left=int((per_layer >= RESIDUAL_PX).sum()))
            self._stats_v = key
        return self._stats

    def tip_info(self, gp):
        k = self.layer
        if gp is None:
            return None
        c, r = int(round(gp[0])), int(round(gp[1]))
        W, H = self.size
        if not (0 <= c < W and 0 <= r < H):
            return dict(text="outside the brain", color=(200, 200, 200), dist=None, danger=False)
        key = (self.version, self.mode, k)
        if self._dt_key != key:
            remaining = (self.goal[k] & ~self.removed[k]).astype(np.uint8)
            self._dt = cv2.distanceTransform(1 - remaining, cv2.DIST_L2, 5) if remaining.any() else None
            self._dt_key = key
        dist = float(self._dt[r, c]) * PIXEL_MM if self._dt is not None else None
        g, rm, w, b = self.goal[k][r, c], self.removed[k][r, c], self.whole[k][r, c], self.brain_layer(k)[r, c]
        if g and not rm:
            return dict(text="TUMOUR - remove it", color=(0, 0, 255), dist=0.0, danger=False)
        if g and rm:
            return dict(text="cleared (tumour removed here)", color=(200, 200, 200), dist=dist, danger=False)
        if w:
            return dict(text="OEDEMA margin" + (" (removed)" if rm else " - optional"), color=(0, 200, 0),
                        dist=dist, danger=False)
        if b:
            return dict(text="HEALTHY BRAIN - do not remove" if not rm else "healthy brain (already removed!)",
                        color=(0, 140, 255), dist=dist, danger=True)
        return dict(text="outside the brain", color=(200, 200, 200), dist=dist, danger=False)

    # ---------------- drawing the layer ----------------
    def layer_image(self, k):
        """Colour + opacity image of layer k (grid pixels), and the outlines (grid coordinates)."""
        key = (k, self.version, self.mode)
        if self._img_key == key:
            return self._img
        brain, whole, goal, rm = self.brain_layer(k), self.whole[k], self.goal[k], self.removed[k]
        H, W = brain.shape
        col = np.zeros((H, W, 3), np.uint8)
        alpha = np.zeros((H, W), np.float32)
        for m, c, a in ((brain, C_BRAIN, 0.30), (whole & ~goal, C_OEDEMA, 0.45), (goal, C_TUMOUR, 0.65),
                        (rm, C_CAVITY, 0.80), (rm & ~whole, C_DAMAGE, 0.85)):
            col[m], alpha[m] = c, a

        def outline(mask):
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            return [c.reshape(-1, 2).astype(np.float32) for c in cs if len(c) > 2]
        lines = [(outline(brain), C_BRAIN, 1), (outline(whole), C_OEDEMA, 1), (outline(goal & ~rm), C_EDGE, 2)]
        self._img, self._img_key = (col, alpha, lines), key
        return self._img

    def draw_layer_ar(self, frame, gp, info):
        col, alpha, lines = self.layer_image(self.layer)
        Hm, corners = self.homography(self.layer)
        h, w = frame.shape[:2]
        x0, y0 = np.floor(corners.min(0)).astype(int)
        x1, y1 = np.ceil(corners.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            return
        Ht = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ Hm
        size = (x1 - x0, y1 - y0)
        c = cv2.warpPerspective(col, Ht, size, flags=cv2.INTER_NEAREST).astype(np.float32)
        a = cv2.warpPerspective(alpha, Ht, size, flags=cv2.INTER_LINEAR)[..., None]
        roi = frame[y0:y1, x0:x1]
        roi[:] = (roi * (1 - a) + c * a).astype(np.uint8)
        for cs, color, th in lines:
            for cnt in cs:
                p = cv2.perspectiveTransform(cnt[None], Hm)[0]
                cv2.polylines(frame, [np.round(p).astype(np.int32)], True, (0, 0, 0), th + 2, cv2.LINE_AA)
                cv2.polylines(frame, [np.round(p).astype(np.int32)], True, color, th, cv2.LINE_AA)
        if gp is not None:   # the tool tip, drawn at its true size
            p = cv2.perspectiveTransform(np.float32([[gp, (gp[0] + self.tool_r_px(), gp[1])]]), Hm)[0]
            rad = max(int(np.linalg.norm(p[1] - p[0])), 3)
            ctr = tuple(int(v) for v in p[0])
            ring = (0, 0, 255) if self.cutting else (255, 255, 255)
            cv2.circle(frame, ctr, rad, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.circle(frame, ctr, rad, ring, 2, cv2.LINE_AA)
            cv2.drawMarker(frame, ctr, info["color"] if info else (255, 255, 255), cv2.MARKER_CROSS, 14, 2)

    def draw_slice_panel(self, frame, gp):
        col, alpha, lines = self.layer_image(self.layer)
        h, w = frame.shape[:2]
        P = min(280, h - 330)
        W, H = self.size
        sc = P / max(W, H)
        pw, ph = int(W * sc), int(H * sc)
        x0, y0 = 15, h - 55 - ph
        bg = np.full((H, W, 3), 15, np.float32)
        img = (bg * (1 - alpha[..., None]) + col * alpha[..., None]).astype(np.uint8)
        img = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_NEAREST)
        for cs, color, th in lines:
            for cnt in cs:
                cv2.polylines(img, [np.round(cnt * sc).astype(np.int32)], True, color, 1, cv2.LINE_AA)
        if gp is not None:
            cv2.circle(img, (int(gp[0] * sc), int(gp[1] * sc)), max(int(self.tool_r_px() * sc), 2),
                       (0, 0, 255) if self.cutting else (255, 255, 255), 1, cv2.LINE_AA)
        bar = int(10 / PIXEL_MM * sc)                       # 10 mm scale bar
        cv2.line(img, (8, ph - 10), (8 + bar, ph - 10), (255, 255, 255), 2)
        cv2.putText(img, "10 mm", (12 + bar, ph - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        frame[y0:y0 + ph, x0:x0 + pw] = img
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (255, 255, 255), 1)
        base.put_text(frame, f"Layer {self.layer + 1}/{len(self.zs)}  -  {self.layer_depth_mm(self.layer):.0f} mm deep",
                      (x0, y0 - 8), (255, 255, 255), 0.5)

        # depth bar: one row per layer, red = tumour left, grey = cleared, dark = no tumour
        st = self.stats()
        bx, bw = x0 + pw + 8, 22
        n = len(self.zs)
        for k in range(n):
            ya, yb = y0 + int(k * ph / n), y0 + int((k + 1) * ph / n)
            if st["has_goal"][k] == 0:
                c = (45, 45, 45)
            elif st["per_layer"][k] < RESIDUAL_PX:
                c = (150, 150, 150)
            else:
                f = st["per_layer"][k] / st["has_goal"][k]
                c = (0, 0, int(90 + 165 * f))
            cv2.rectangle(frame, (bx, ya), (bx + bw, max(yb - 1, ya)), c, -1)
        yk = y0 + int((self.layer + 0.5) * ph / n)
        cv2.fillConvexPoly(frame, np.array([[bx + bw + 2, yk], [bx + bw + 12, yk - 6], [bx + bw + 12, yk + 6]]),
                           (255, 255, 255), cv2.LINE_AA)
        cv2.rectangle(frame, (bx - 1, y0 - 1), (bx + bw, y0 + ph), (255, 255, 255), 1)

    def draw_resection_hud(self, frame, info):
        st = self.stats()
        h, w = frame.shape[:2]
        tgt = "core + enhancing" if self.mode == "target" else "whole tumour (incl. oedema)"
        lines = [("RESECTION  -  brain locked", (0, 255, 0), 0.6),
                 (f"Layer {self.layer + 1}/{len(self.zs)}   depth {self.layer_depth_mm(self.layer):.0f} mm "
                  f"(from brain surface)", (255, 255, 255), 0.5)]
        if info:
            lines.append((info["text"], info["color"], 0.75))
            if info["dist"] is not None and info["dist"] > 0:
                lines.append((f"nearest tumour left in this layer: {info['dist']:.1f} mm", (255, 255, 255), 0.5))
            elif info["dist"] is None:
                lines.append(("no tumour left in this layer - g = next layer", (200, 200, 200), 0.5))
        else:
            lines.append(("move the mouse over the brain", (0, 255, 255), 0.6))
        lines += [(f"Tumour removed  {st['pct']:5.1f} %   ({st['done_cc']:.1f} of {st['total_cc']:.1f} cc)",
                   (0, 255, 0) if st["pct"] > 99 else (255, 255, 255), 0.6),
                  (f"Healthy brain removed  {st['healthy_cc']:.2f} cc",
                   (0, 0, 255) if st["healthy_cc"] > HEALTHY_WARN_CC else (0, 140, 255), 0.6)]
        if st["oedema_cc"] is not None:
            lines.append((f"Oedema margin removed  {st['oedema_cc']:.1f} cc", (0, 200, 0), 0.5))
        lines += [(f"Layers with tumour left: {st['layers_left']}", (255, 255, 255), 0.5),
                  (f"Target: {tgt}  (m)", (255, 255, 255), 0.5),
                  (f"Tool {TOOL_SIZES_MM[self.tool_i]:.0f} mm (t)   " + ("SUCTION ON" if self.cutting else "hold click to remove"),
                   (0, 0, 255) if self.cutting else (200, 200, 200), 0.5),
                  ("Simulation only - not a clinical tool", (160, 160, 160), 0.45)]
        pw = 470
        x0 = w - pw - 15
        box_h = sum(int(34 * s) + 8 for _, _, s in lines) + 16
        roi = frame[10:min(10 + box_h, h), x0 - 10:w - 5]
        roi[:] = (roi * 0.3).astype(frame.dtype)
        y = 20
        for text, col, size in lines:
            y += int(34 * size) + 8
            cv2.putText(frame, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, size, col, 2 if size >= 0.6 else 1, cv2.LINE_AA)
        base.put_text(frame, "mouse: move   HOLD click: remove   W/S wheel: layer   g: next tumour layer   m: target   "
                             "t: tool   z: undo   r: restart   e: export   L: unlock   q: quit",
                      (20, h - 20), (255, 255, 255), 0.5)

    # ---------------- input ----------------
    def on_mouse(self, event, x, y, flags, param):
        if not self.locked:
            return super().on_mouse(event, x, y, flags, param)
        self.cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start_stroke()
        elif event == cv2.EVENT_LBUTTONUP:
            self.cutting = False
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.change_layer(1 if cv2.getMouseWheelDelta(flags) > 0 else -1)

    def change_layer(self, dk):
        self.layer = int(np.clip(self.layer + dk, 0, len(self.zs) - 1))
        self.last_px = None

    def handle_key(self, key):
        if not self.locked or key == -1:
            return super().handle_key(key)
        arrow = base.ARROWS.get(key)
        ch = None if arrow else key & 0xFF
        if ch in (ord("w"),) or arrow == "up":
            self.change_layer(1)
        elif ch in (ord("s"),) or arrow == "down":
            self.change_layer(-1)
        elif ch == ord("g"):
            self.layer = self.next_tumour_layer(self.layer)
        elif ch == ord("m"):
            self.mode = "whole" if self.mode == "target" else "target"
        elif ch == ord("t"):
            self.tool_i = (self.tool_i + 1) % len(TOOL_SIZES_MM)
        elif ch == ord("z") and self.undo:
            k, m = self.undo.pop()
            self.removed[k] = m
            self.version += 1
        elif ch == ord("r"):
            self.removed[:] = False
            self.undo.clear()
            self.version += 1
            self.layer = self.next_tumour_layer(-1)
        elif ch == ord("e"):
            self.export_plan()
        elif ch in (ord("l"), ord("L"), ord("q"), 27, ord("f"), ord("n"), ord("["), ord("]")) or \
                (ch is not None and ord("1") <= ch < ord("1") + len(self.regions)):
            return super().handle_key(key)
        return None

    def export_plan(self, path="resection_plan.csv"):
        """Outline of the tumour in every layer, in MRI mm and in marker-0 mm: the path a robot would trace."""
        marker_from_cam = np.linalg.inv(navlib.rigid(*self.lock_pose))
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["layer", "depth_mm", "contour", "point", "mri_x_mm", "mri_y_mm", "mri_z_mm",
                         "marker_x_mm", "marker_y_mm", "marker_z_mm"])
            for k in range(len(self.zs)):
                cs, _ = cv2.findContours(self.goal[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for ci, cnt in enumerate(c for c in cs if cv2.contourArea(c) >= RESIDUAL_PX):
                    cnt = cv2.approxPolyDP(cnt, 0.6, True).reshape(-1, 2)
                    qs = np.array([self.grid_to_q(c, r, k) for c, r in cnt])
                    model = qs @ self.Rc                       # back to model axes
                    mri = self.to_mri_mm(model)
                    cam = model @ self.T[:3, :3].T + self.T[:3, 3]
                    mk = (cam @ marker_from_cam[:3, :3].T + marker_from_cam[:3, 3]) * 1000
                    for pi, (a, b) in enumerate(zip(mri, mk)):
                        wr.writerow([k, f"{self.layer_depth_mm(k):.1f}", ci, pi, *(f"{v:.2f}" for v in a),
                                     *(f"{v:.2f}" for v in b)])
        print(f"Saved {path}")

    # ---------------- one frame ----------------
    def process(self, frame):
        if not self.locked:
            return super().process(frame)
        corners, ids, _ = self.detector.detectMarkers(frame)
        self.pose = base.get_pose(corners, ids, base.MARKER_ID, base.MARKER_SIZE, self.K, self.dist)
        gp = self.cursor_to_grid()
        if self.cutting and gp is not None:
            self.cut_to(gp)
        info = self.tip_info(gp)
        self.draw_model(frame, self.T, cached=True)
        self.draw_layer_ar(frame, gp, info)
        self.draw_slice_panel(frame, gp)
        self.draw_resection_hud(frame, info)
        if self.cutting and info and info["danger"]:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 14)
        return frame


def main():
    cap = base.open_camera()
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not open webcam - try CAMERA_INDEX = 1 in ar_tumour.py")
    h, w = frame.shape[:2]
    K, dist, calibrated = navlib.load_camera(w, h)
    app = ResectionApp(K, dist, calibrated)
    win = "AR Tumour Resection"
    full = base.make_window(win)
    cv2.setMouseCallback(win, app.on_mouse)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(win, app.process(frame))
        action = app.handle_key(cv2.waitKeyEx(1))
        if action == "quit":
            break
        if action == "fullscreen":
            full = not full
            base.set_fullscreen(win, full)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
