import cv2
import numpy as np
import json

with open("points.json") as f:
    cfg = json.load(f)

src     = np.float32(cfg["src_points"])
TILES_X = cfg["tiles_x"]
TILES_Y = cfg["tiles_y"]
TILE_M  = cfg["tile_m"]
PPM     = cfg["ppm"]

# 1) original frame pe clicked quad
img = cv2.imread("frame.jpg")
cv2.polylines(img, [src.astype(np.int32).reshape(-1,1,2)], True, (0,0,255), 3)
for i, (x, y) in enumerate(src, 1):
    cv2.circle(img, (int(x), int(y)), 8, (0,255,0), -1)
    cv2.putText(img, str(i), (int(x)+14, int(y)-14),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
cv2.imwrite("quad_check.jpg", img)

# 2) topdown pe expected tile grid
td = cv2.imread("topdown.jpg")
h, w = td.shape[:2]
step = int(TILE_M * PPM)

for i in range(TILES_X + 1):
    x = min(int(i * step), w - 1)
    cv2.line(td, (x, 0), (x, h), (0, 0, 255), 2)
for j in range(TILES_Y + 1):
    y = min(int(j * step), h - 1)
    cv2.line(td, (0, y), (w, y), (0, 0, 255), 2)

cv2.imwrite("topdown_grid.jpg", td)
print("SUCCESS: quad_check.jpg + topdown_grid.jpg ban gaye")
print(f"Grid draw kiya: {TILES_X} x {TILES_Y}, har tile {step} px = {TILE_M} m")