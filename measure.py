import cv2
import numpy as np
import json

with open("points.json") as f:
    PPM = json.load(f)["ppm"]

img = cv2.imread("topdown.jpg")
if img is None:
    raise SystemExit("ERROR: topdown.jpg nahi mila")

disp = img.copy()
pts = []

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((x, y))
        cv2.circle(disp, (x, y), 4, (0, 0, 255), -1)
        if len(pts) % 2 == 0:
            p1, p2 = pts[-2], pts[-1]
            cv2.line(disp, p1, p2, (0, 255, 0), 2)
            d_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            d_m = d_px / PPM
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(disp, f"{d_m:.2f}m", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            print(f"  {d_px:.1f} px  =  {d_m:.3f} m  =  {d_m*100:.1f} cm")

cv2.namedWindow("Measure")
cv2.setMouseCallback("Measure", on_mouse)
print("2 points click = 1 measurement.   r = reset,  q = quit")

while True:
    cv2.imshow("Measure", disp)
    k = cv2.waitKey(20) & 0xFF
    if k == ord('q'):
        break
    if k == ord('r'):
        pts.clear()
        disp = img.copy()

cv2.destroyAllWindows()