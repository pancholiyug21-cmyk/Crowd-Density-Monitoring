import cv2
import numpy as np
import json
from ultralytics import YOLO

# ---------- calibration load ----------
H = np.load("homography.npy")
with open("points.json") as f:
    cfg = json.load(f)

PPM     = cfg["ppm"]
ZONE_W  = cfg["tiles_x"] * cfg["tile_m"]      # 7.2 m
ZONE_H  = cfg["tiles_y"] * cfg["tile_m"]      # 3.6 m
ZONE_AREA = ZONE_W * ZONE_H

print(f"Zone: {ZONE_W} m x {ZONE_H} m = {ZONE_AREA:.2f} m2\n")

# ---------- detect ----------
model = YOLO("yolov8n.pt")
img   = cv2.imread("frame.jpg")

results = model(img, classes=[0], conf=0.35, verbose=False)   # class 0 = person
boxes   = results[0].boxes.xyxy.cpu().numpy()

print(f"YOLO ne {len(boxes)} log detect kiye\n")

# ---------- foot points -> real world ----------
feet = np.array([[(x1 + x2) / 2, y2] for x1, y1, x2, y2 in boxes], dtype=np.float32)

if len(feet) == 0:
    raise SystemExit("Koi insaan detect nahi hua")

world = cv2.perspectiveTransform(feet.reshape(-1, 1, 2), H).reshape(-1, 2) / PPM

# ---------- zone ke andar kaun ----------
inside = (world[:, 0] >= 0) & (world[:, 0] <= ZONE_W) & \
         (world[:, 1] >= 0) & (world[:, 1] <= ZONE_H)

n_in    = int(inside.sum())
density = n_in / ZONE_AREA

print("Real-world coordinates (metre):")
for i, ((wx, wy), ok) in enumerate(zip(world, inside)):
    tag = "ANDAR " if ok else "bahar "
    print(f"  {i:2d}  {tag} x={wx:6.2f}  y={wy:6.2f}")

print("\n" + "=" * 42)
print(f"  Total detect      : {len(boxes)}")
print(f"  Zone ke andar     : {n_in}")
print(f"  Zone area         : {ZONE_AREA:.2f} m2")
print(f"  DENSITY           : {density:.3f} persons/m2")
print("=" * 42)

# ---------- visual ----------
vis = img.copy()
quad = np.float32(cfg["src_points"]).astype(np.int32)
cv2.polylines(vis, [quad.reshape(-1, 1, 2)], True, (255, 0, 0), 3)

for (x1, y1, x2, y2), (fx, fy), ok in zip(boxes, feet, inside):
    col = (0, 255, 0) if ok else (0, 0, 255)
    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
    cv2.circle(vis, (int(fx), int(fy)), 5, (0, 255, 255), -1)   # paer ka point

cv2.putText(vis, f"IN ZONE: {n_in}   DENSITY: {density:.3f} p/m2",
            (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 0), 3)

cv2.imwrite("density_check.jpg", vis)
print("\ndensity_check.jpg ban gaya")