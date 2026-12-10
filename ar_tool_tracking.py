"""AR tumour + surgical tool tracking + safety monitoring.
Marker 0 = patient (model drawn on it).  Marker 1 = taped to a pen (the 'surgical tool').
Shows the pen tip in 3D (X, Y, Z), its distance to the tumour, a SAFE/CAUTION/DANGER warning,
and how far it is from the planned whole-tumour boundary (white loop, from export_boundary.py).

Same controls as ar_tumour.py, plus:
  p or the 'Robot' button = start/stop the simulated ROBOT ARM (it also starts by itself)
  c = start/stop recording the tool path to tracking_log.csv
Needs ar_tumour.py in the same folder (it uses the same settings).
"""
import csv
import time
import cv2
import numpy as np
import ar_tumour as base

# ------------------------- TOOL SETTINGS (edit these) -------------------------
TOOL_MARKER_ID = 1
TOOL_MARKER_SIZE = 0.03   # black square of the marker on the pen, in metres (3 cm = 0.03)
TIP_LENGTH = 0.10         # from the CENTRE of the pen marker straight down to the pen tip, in metres
SAFE_MM = 10              # green above this
DANGER_MM = 5             # red below this (orange in between)
# --------------------------------------------------------------------------------


def dist_to_loop(p, loop):
    """Shortest distance from point p to the closed loop (to its line segments, not just its points)."""
    a, b = loop, np.roll(loop, -1, axis=0)
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()


def to_pixel(p, K):
    uv = K @ p
    return int(uv[0] / uv[2]), int(uv[1] / uv[2])


def main():
    regions = base.load_regions()
    view = base.View(regions)
    # warnings are measured to the tumour CORE + enhancing tumour (the whole-tumour edge is the planned margin)
    inner = [r["v"] for r in regions if not any(k in r["name"].lower() for k in ("brain", "whole"))]
    tumour_raw = np.vstack(inner or [r["v"] for r in regions if "brain" not in r["name"].lower()])
    wt_regions = [r for r in regions if "whole" in r["name"].lower()] or regions
    wt_centre = wt_regions[0]["v"].mean(0)

    tracker = None    # whole-tumour boundary, re-computed for the model AS SHOWN (any rotation / flip / zoom)
    try:
        import export_boundary
        tracker = export_boundary.BoundaryTracker(regions)
        export_boundary.save_csv(tracker.update(view))   # keep wt_boundary.csv in step for robot_arm_sim.py
    except Exception as ex:
        print(f"[!] could not compute the tumour boundary: {ex}")

    robot, robot_status, robot_view = None, "", None
    if tracker is None:
        robot_status = "Robot OFF: no tumour boundary - put export_boundary.py in this folder"
    else:
        try:
            import ar_robot
            robot = ar_robot.ARRobot()
            robot_status = "Robot ready - it starts when marker 0 is seen (p or button = start/stop)"
        except Exception as ex:
            robot_status = f"Robot OFF: {ex}"
            if "matplotlib" in str(ex):
                robot_status += "  -> pip install matplotlib"
            elif "ar_robot" in str(ex):
                robot_status += "  -> put ar_robot.py in this folder"
    print(robot_status)

    cap = base.open_camera()
    win = "AR Tumour + Tool Tracking"
    full = base.make_window(win, view)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not open webcam - try CAMERA_INDEX = 1 in ar_tumour.py")
    h, w = frame.shape[:2]
    K, dist = base.camera_matrix(w, h), np.zeros(5)
    detector = base.marker_detector()

    tip_offset = np.array([0, -TIP_LENGTH, 0])   # tip lies straight below the marker centre
    smooth_tip = None
    log_writer, log_file, t_start = None, None, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view.step()
        corners, ids, _ = detector.detectMarkers(frame)
        patient = base.get_pose(corners, ids, base.MARKER_ID, base.MARKER_SIZE, K, dist)
        tool = base.get_pose(corners, ids, TOOL_MARKER_ID, TOOL_MARKER_SIZE, K, dist)
        tumour_pts = view.apply(tumour_raw)
        path = tracker.update(view) if tracker is not None else None

        # 1) model + planned path on the patient marker
        if patient:
            R0, t0, _ = patient
            depth_ref = (R0 @ view.apply(wt_centre) + t0)[2]     # depth of the tumour centre
            trail = robot.trail_points() if robot is not None else None
            # parts of the path BEHIND the tumour first, so the tumour is drawn over them
            base.draw_path_depth(frame, path, R0, t0, K, depth_ref, False, (255, 255, 255), 2, closed=True)
            base.draw_path_depth(frame, trail, R0, t0, K, depth_ref, False, (255, 120, 0), 4)
            base.draw_model(frame, regions, R0, t0, K, view)
            # parts IN FRONT of the tumour on top
            base.draw_path_depth(frame, path, R0, t0, K, depth_ref, True, (255, 255, 255), 2, closed=True)
            base.draw_path_depth(frame, trail, R0, t0, K, depth_ref, True, (255, 120, 0), 4)
            if path is not None:   # red dot = start of the path
                cv2.circle(frame, to_pixel(R0 @ path[0] + t0, K), 6, (0, 0, 255), -1)
            if robot is not None:  # simulated robot arm standing next to the brain
                if robot.joints is None and not robot.message:
                    robot.start(path)          # starts by itself the first time marker 0 is seen
                    robot_view = (view.yaw, view.pitch, view.zoom)
                elif (view.yaw, view.pitch, view.zoom) != robot_view:
                    robot.replan(path)         # model was rotated / zoomed -> follow the new boundary
                    robot_view = (view.yaw, view.pitch, view.zoom)
                robot.step()
                robot.draw(frame, R0, t0, K)

        # 2) the pen tip
        tip = None
        if tool:
            R1, t1, rvec1 = tool
            raw_tip = R1 @ tip_offset + t1
            smooth_tip = raw_tip if smooth_tip is None else 0.6 * smooth_tip + 0.4 * raw_tip
            tip = smooth_tip
            cv2.drawFrameAxes(frame, K, dist, rvec1, t1, TOOL_MARKER_SIZE)
            cv2.line(frame, to_pixel(t1, K), to_pixel(tip, K), (255, 255, 255), 2)
            cv2.circle(frame, to_pixel(tip, K), 7, (255, 0, 255), -1)

        # robot tool tip is used when the pen is not in view
        tool_name = "pen"
        if tip is None and patient and robot is not None and robot.joints is not None:
            tip = R0 @ robot.tip_marker() + t0
            tool_name = "robot"

        # 3) monitoring: distance to tumour, distance to planned path
        if patient and tip is not None:
            tip_p = R0.T @ (tip - t0)                       # tip in patient (marker 0) coordinates
            d = np.linalg.norm(tumour_pts - tip_p, axis=1)
            i = int(d.argmin())
            dist_mm = d[i] * 1000
            if dist_mm > SAFE_MM:
                color, status = (0, 200, 0), "SAFE"
            elif dist_mm > DANGER_MM:
                color, status = (0, 165, 255), "CAUTION"
            else:
                color, status = (0, 0, 255), "DANGER"
            cv2.line(frame, to_pixel(tip, K), to_pixel(R0 @ tumour_pts[i] + t0, K), color, 2)

            path_err = dist_to_loop(tip_p, path) * 1000 if path is not None else None
            lines = [(f"{status}: {dist_mm:.1f} mm to tumour core", color, 0.8),
                     (f"{tool_name.capitalize()} tip  X {tip_p[0]*1000:6.1f}  Y {tip_p[1]*1000:6.1f}  Z {tip_p[2]*1000:6.1f} mm",
                      (255, 255, 255), 0.6)]
            if path_err is not None:
                lines.append((f"Off planned path: {path_err:.1f} mm", (255, 255, 255), 0.6))
            if log_writer:
                lines.append(("REC  (c to stop)", (0, 0, 255), 0.6))
            cv2.rectangle(frame, (10, 10), (560, 22 + 34 * len(lines)), (0, 0, 0), -1)
            for k, (text, col, size) in enumerate(lines):
                cv2.putText(frame, text, (20, 42 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, size, col, 2)
            if status == "DANGER":
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)

            if log_writer:
                log_writer.writerow([f"{time.time() - t_start:.3f}", *(f"{v*1000:.2f}" for v in tip_p),
                                     f"{dist_mm:.2f}", "" if path_err is None else f"{path_err:.2f}", status])
        else:
            missing = [m for m, ok_ in (("marker 0 (patient)", patient), ("marker 1 (pen)", tool)) if not ok_]
            hint = "  (the robot is shown without it)" if robot is not None and patient else ""
            base.put_text(frame, "Show " + " and ".join(missing) + hint, (20, 40), (0, 0, 255), 0.7)
        if robot is not None and robot.message:
            status_line = robot.message
        elif robot is not None and robot.running:
            status_line = f"Robot moving: step {robot.i + 1}/{len(robot.joints)}  (p = stop)"
        else:
            status_line = robot_status
        base.put_text(frame, status_line, (20, h - 175), (0, 200, 255) if robot else (0, 0, 255), 0.6)

        base.draw_legend(frame, regions, view)
        base.draw_buttons(frame, view, [("Robot start/stop", "robot")] if robot is not None else [])
        if view.pending == "robot" and robot is not None:
            robot.toggle(path)
            robot_view = (view.yaw, view.pitch, view.zoom)
        view.pending = None
        cv2.imshow(win, frame)

        key = cv2.waitKeyEx(1)
        if key != -1 and (key & 0xFF) in (ord("p"), ord("P")) and key not in base.ARROWS and robot is not None:
            robot.toggle(path)
            robot_view = (view.yaw, view.pitch, view.zoom)
            continue
        if key != -1 and (key & 0xFF) == ord("c") and key not in base.ARROWS:
            if log_writer:
                log_file.close()
                log_writer = None
                print("Saved tracking_log.csv")
            else:
                log_file = open("tracking_log.csv", "w", newline="")
                log_writer = csv.writer(log_file)
                log_writer.writerow(["time_s", "tip_x_mm", "tip_y_mm", "tip_z_mm",
                                     "dist_to_tumour_mm", "off_path_mm", "status"])
                t_start = time.time()
            continue
        action = view.handle_key(key, regions)
        if action == "quit":
            break
        if action == "fullscreen":
            full = not full
            base.set_fullscreen(win, full)

    if log_file and not log_file.closed:
        log_file.close()
        print("Saved tracking_log.csv")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
