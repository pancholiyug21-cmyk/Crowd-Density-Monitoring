import cv2, numpy as np, json
from ultralytics import YOLO

H   = np.load("homography.npy")
cfg = json.load(open("points.json"))
PPM = cfg["ppm"]
ZW, ZH = cfg["tiles_x"]*cfg["tile_m"], cfg["tiles_y"]*cfg["tile_m"]

model = YOLO("yolov8m.pt")
cap = cv2.VideoCapture("test.mp4")

for CELL in [1.0, 1.5, 2.0]:
    nx, ny = int(ZW/CELL), int(ZH/CELL)
    area = CELL*CELL
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    vals, i = [], 0

    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % 8 == 0:
            b = model(fr, classes=[0], conf=0.10, verbose=False)[0].boxes.xyxy.cpu().numpy()
            if len(b):
                feet = np.array([[(x1+x2)/2, y2] for x1,y1,x2,y2 in b], dtype=np.float32)
                w = cv2.perspectiveTransform(feet.reshape(-1,1,2), H).reshape(-1,2)/PPM
                grid = np.zeros((ny, nx), int)
                for wx, wy in w:
                    cx, cy = int(wx/CELL), int(wy/CELL)
                    if 0 <= cx < nx and 0 <= cy < ny:
                        grid[cy, cx] += 1
                vals += (grid/area).flatten().tolist()
        i += 1

    v = np.array(vals)
    print(f"\nCELL {CELL} m  ({nx}x{ny} = {nx*ny} zones, {area:.2f} m2 each)")
    print(f"  range   : {v.min():.2f}  ->  {v.max():.2f} p/m2")
    print(f"  non-zero: {(v>0).sum()} / {len(v)}")
    print(f"  p50/p90/p99 : {np.percentile(v,50):.2f} / "
          f"{np.percentile(v,90):.2f} / {np.percentile(v,99):.2f}")

cap.release()