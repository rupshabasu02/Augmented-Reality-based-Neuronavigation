"""Camera calibration with a printed checkerboard -> camera_calibration.npz (used by ar_navigation.py).

1. Print a checkerboard with 10 x 7 squares (= 9 x 6 INNER corners). Measure one square in mm and set SQUARE_MM.
   Tape it flat to something stiff.
2. Run this file. Hold the board in front of the webcam: when the corners are found they are drawn in colour.
3. Press SPACE to capture a view. Take 15-25 views: near, far, tilted left/right/up/down, in all corners of the image.
4. Press c to calibrate and save. q = quit without saving.
Uses the same camera and resolution settings as ar_tumour.py.
"""
import cv2
import numpy as np
import ar_tumour as base

INNER_CORNERS = (9, 6)    # inner corners per row, per column
SQUARE_MM = 25.0          # side of ONE printed square, in mm (measure it!)
MIN_VIEWS = 12


def main():
    objp = np.zeros((INNER_CORNERS[0] * INNER_CORNERS[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:INNER_CORNERS[0], 0:INNER_CORNERS[1]].T.reshape(-1, 2) * SQUARE_MM / 1000.0
    obj_pts, img_pts = [], []
    cap = base.open_camera()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    size = None
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Could not open webcam - try CAMERA_INDEX = 1 in ar_tumour.py")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, INNER_CORNERS,
                                                   cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE |
                                                   cv2.CALIB_CB_FAST_CHECK)
        show = frame.copy()
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
            cv2.drawChessboardCorners(show, INNER_CORNERS, corners, found)
        base.put_text(show, f"views: {len(obj_pts)}  (SPACE = capture, c = calibrate, q = quit)  "
                            f"{'board found' if found else 'board not found'}",
                      (20, 40), (0, 255, 0) if found else (0, 0, 255), 0.7)
        cv2.imshow("Calibration", show)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" ") and found:
            obj_pts.append(objp.copy())
            img_pts.append(corners)
            print(f"captured view {len(obj_pts)}")
        elif k == ord("c"):
            if len(obj_pts) < MIN_VIEWS:
                print(f"need at least {MIN_VIEWS} views, have {len(obj_pts)}")
                continue
            break
        elif k in (ord("q"), 27):
            cap.release()
            cv2.destroyAllWindows()
            return
    cap.release()
    cv2.destroyAllWindows()

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    np.savez("camera_calibration.npz", camera_matrix=K, dist_coeffs=dist, image_size=np.array(size))
    print(f"Saved camera_calibration.npz  (reprojection error {rms:.3f} px - below 0.5 is good, above 1 redo it)")
    print("Camera matrix:\n", np.round(K, 1))


if __name__ == "__main__":
    main()
