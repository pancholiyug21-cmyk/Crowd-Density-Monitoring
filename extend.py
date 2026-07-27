import cv2, numpy as np, json
from ultralytics import YOLO

H   = np.load("homography.npy")
cfg = json.load(open("points.json"))
PPM = cfg["ppm"]
ZW, ZH = cfg["tiles_x"]*cfg["tile_m"], cfg["tiles_y"]*cfg["tile_m"]

model = YOLO("yolov8m.pt")
cap = cv2.VideoCapture("test.mp4")

allw, i = [], 0
while True:
    ok, fr = cap.read()
    if not ok: break
    if i % 8 == 0:
        b = model(fr, classes=[0], conf=0.10, verbose=False)[0].boxes.xyxy.cpu().numpy()
        if len(b):
            feet = np.array([[(x1+x2)/2, y2] for x1,y1,x2,y2 in b], dtype=np.float32)
            allw.append(cv2.perspectiveTransform(feet.reshape(-1,1,2), H).reshape(-1,2)/PPM)
    i += 1
cap.release()

W = np.vstack(allw)
print(f"Total foot-points : {len(W)}")
print(f"Calib quad        : 0..{ZW} x 0..{ZH} m\n")
print("Sab logon ka world extent:")
for name, col in [("x", 0), ("y", 1)]:
    v = W[:, col]
    print(f"  {name}: p1={np.percentile(v,1):7.1f}  p50={np.percentile(v,50):6.1f}"
          f"  p99={np.percentile(v,99):7.1f}   min={v.min():.1f} max={v.max():.1f}")

# quad se 2.5x tak ka region
X0, X1 = -ZW*0.8, ZW*1.8
Y0, Y1 = -ZH*0.8, ZH*1.8
m = (W[:,0]>=X0)&(W[:,0]<=X1)&(W[:,1]>=Y0)&(W[:,1]<=Y1)
print(f"\nProposed region: x {X0:.1f}..{X1:.1f}   y {Y0:.1f}..{Y1:.1f}"
      f"   = {(X1-X0)*(Y1-Y0):.0f} m2")
print(f"  isme aate hain : {m.sum()} / {len(W)}  ({m.sum()/len(W)*100:.0f}%)")
print(f"  per frame avg  : {m.sum()/len(allw):.1f} log")

for CELL in [1.0, 1.5]:
    nx, ny = int((X1-X0)/CELL), int((Y1-Y0)/CELL)
    per = m.sum()/len(allw)
    print(f"\nCELL {CELL}: {nx}x{ny} = {nx*ny} zones/frame, "
          f"{nx*ny*len(allw)} samples, avg {per/(nx*ny):.2f} log/zone")