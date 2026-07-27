import cv2, numpy as np, json
from ultralytics import YOLO

H   = np.load("homography.npy")
cfg = json.load(open("points.json"))
gt  = json.load(open("gt.json"))
PPM = cfg["ppm"]
ZW, ZH = gt["zone_w"], gt["zone_h"]
AREA = ZW*ZH
G = np.array(gt["gt_world"])
img = cv2.imread("frame.jpg")

MATCH_M = 0.6   # itne metre ke andar ho to "same insaan"

print(f"Zone {ZW} x {ZH} = {AREA:.2f} m2")
print(f"GROUND TRUTH: {len(G)} log   |   TRUE density {len(G)/AREA:.3f} p/m2\n")
print(f"{'model':10}{'conf':>6}{'det':>5}{'TP':>4}{'FP':>4}{'FN':>4}"
      f"{'recall':>8}{'prec':>7}{'density':>9}{'err%':>8}")
print("-"*72)

for mname in ["yolov8n.pt","yolov8m.pt"]:
    model = YOLO(mname)
    for conf in [0.35,0.25,0.15,0.10]:
        b = model(img, classes=[0], conf=conf, verbose=False)[0].boxes.xyxy.cpu().numpy()
        feet = np.array([[(x1+x2)/2,y2] for x1,y1,x2,y2 in b], dtype=np.float32)
        w = cv2.perspectiveTransform(feet.reshape(-1,1,2), H).reshape(-1,2)/PPM
        m = (w[:,0]>=0)&(w[:,0]<=ZW)&(w[:,1]>=0)&(w[:,1]<=ZH)
        D = w[m]

        used=set(); tp=0
        for d in D:
            dist = np.linalg.norm(G-d, axis=1)
            for j in np.argsort(dist):
                if dist[j]<=MATCH_M and j not in used:
                    used.add(j); tp+=1; break

        fp, fn = len(D)-tp, len(G)-tp
        rec  = tp/len(G) if len(G) else 0
        prec = tp/len(D) if len(D) else 0
        err  = (len(D)-len(G))/len(G)*100 if len(G) else 0
        print(f"{mname:10}{conf:6.2f}{len(D):5d}{tp:4d}{fp:4d}{fn:4d}"
              f"{rec:8.3f}{prec:7.3f}{len(D)/AREA:9.3f}{err:+8.1f}")