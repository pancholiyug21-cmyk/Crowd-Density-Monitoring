import cv2, numpy as np, json
from ultralytics import YOLO

model = YOLO("yolov8m.pt")

# ---------- A) frame.jpg ----------
img = cv2.imread("frame.jpg")
print("frame.jpg      :", img.shape)
b1 = model(img, classes=[0], conf=0.10, verbose=False)[0].boxes.xyxy.cpu().numpy()
print("  detections   :", len(b1))

# ---------- B) video ka frame 100 ----------
cap = cv2.VideoCapture("test.mp4")
print("\nvideo opened   :", cap.isOpened())
print("total frames   :", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ok, fr = cap.read()
print("read ok        :", ok)

if ok:
    print("video frame    :", fr.shape)
    print("  mean bright  :", round(float(fr.mean()), 1), " (0 = black)")
    cv2.imwrite("scan_check.jpg", fr)

    b2 = model(fr, classes=[0], conf=0.10, verbose=False)[0].boxes.xyxy.cpu().numpy()
    print("  detections   :", len(b2))

    if fr.shape == img.shape:
        diff = float(np.abs(fr.astype(float) - img.astype(float)).mean())
        print("\npixel diff vs frame.jpg :", round(diff, 2), " (0 = same frame)")

# ---------- C) bina seek ke, seedha 100 frames aage ----------
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
for _ in range(101):
    ok2, fr2 = cap.read()
cap.release()

if ok2:
    b3 = model(fr2, classes=[0], conf=0.10, verbose=False)[0].boxes.xyxy.cpu().numpy()
    print("\nbina seek ke frame 100 :", len(b3), "detections")
    cv2.imwrite("noseek_check.jpg", fr2)