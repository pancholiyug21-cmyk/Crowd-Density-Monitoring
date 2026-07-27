import cv2, numpy as np, json
from ultralytics import YOLO

H = np.load("homography.npy")
cfg = json.load(open("points.json"))
PPM = cfg["ppm"]
ZW, ZH = cfg["tiles_x"]*cfg["tile_m"], cfg["tiles_y"]*cfg["tile_m"]
AREA = ZW*ZH
img = cv2.imread("frame.jpg")

print(f"Zone area: {AREA:.2f} m2\n")
print(f"{'model':10} {'conf':>6} {'total':>7} {'in-zone':>8} {'density':>9}")
print("-"*45)

for mname in ["yolov8n.pt", "yolov8m.pt"]:
    model = YOLO(mname)
    for conf in [0.35, 0.25, 0.15, 0.10]:
        b = model(img, classes=[0], conf=conf, verbose=False)[0].boxes.xyxy.cpu().numpy()
        if len(b) == 0:
            continue
        feet = np.array([[(x1+x2)/2, y2] for x1,y1,x2,y2 in b], dtype=np.float32)
        w = cv2.perspectiveTransform(feet.reshape(-1,1,2), H).reshape(-1,2)/PPM
        n = int(((w[:,0]>=0)&(w[:,0]<=ZW)&(w[:,1]>=0)&(w[:,1]<=ZH)).sum())
        print(f"{mname:10} {conf:6.2f} {len(b):7d} {n:8d} {n/AREA:9.3f}")