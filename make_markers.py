"""Generates two ArUco markers to print.
marker_0.png -> the 'patient' (tumour appears on this)
marker_1.png -> stick on the pen ('surgical tool', used in the next step)
"""
import cv2

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
for marker_id in (0, 1):
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, 600)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)  # white border needed
    cv2.imwrite(f"marker_{marker_id}.png", img)
    print(f"Saved marker_{marker_id}.png")
