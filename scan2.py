import cv2, numpy as np, json
from ultralytics import YOLO

H   = np.load("homography.npy")
cfg = json.load(open("points.json"))
PPM = cfg["ppm"]
ZW, ZH = cfg["tiles_x"]*cfg["tile_m"], cfg["tiles_y"]*cfg["tile_m"]
AREA = ZW*ZH

model = YOLO("yolov8m.pt")
cap = cv2.VideoCapture("test.mp4")
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps   = cap.get(cv2.CAP_PROP_FPS)
print(f"Video: {total} frames, {fps:.1f} fps", flush=True)

STEP = 8
rows, i = [], 0

while True:
    ok, fr = cap.read()
    if not ok:
        break
    if i % STEP == 0:
        b = model(fr, classes=[0], conf=0.10, verbose=False)[0].boxes.xyxy.cpu().numpy()
        if len(b):
            feet = np.array([[(x1+x2)/2, y2] for x1,y1,x2,y2 in b], dtype=np.float32)
            w = cv2.perspectiveTransform(feet.reshape(-1,1,2), H).reshape(-1,2)/PPM
            n = int(((w[:,0]>=0)&(w[:,0]<=ZW)&(w[:,1]>=0)&(w[:,1]<=ZH)).sum())
        else:
            n = 0
        rows.append([i, len(b), n, round(n/AREA, 3)])
        print(f"  frame {i:5d}   total {len(b):3d}   in-zone {n:3d}   density {n/AREA:.3f}", flush=True)
    i += 1

cap.release()

if rows:
    d = [r[3] for r in rows]
    print(f"\nFrames checked : {len(rows)}")
    print(f"Density range  : {min(d):.3f}  ->  {max(d):.3f} p/m2")
    json.dump(rows, open("frame_scan.json","w"), indent=2)
    print("frame_scan.json saved")