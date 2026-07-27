import cv2, numpy as np, glob, os

ref = cv2.imread("frame.jpg")
print("frame.jpg :", ref.shape[1], "x", ref.shape[0], "\n")

folders = [
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Videos"),
    os.path.expanduser("~/Desktop"),
    ".",
]

found = []
for f in folders:
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv"):
        found += glob.glob(os.path.join(f, ext))

if not found:
    raise SystemExit("Koi video file nahi mili")

print(f"{len(found)} video mili:\n")
for p in found:
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        continue
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tag = ""
    if (h, w) == (ref.shape[0], ref.shape[1]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
        ok, fr = cap.read()
        if ok:
            d = float(np.abs(fr.astype(float) - ref.astype(float)).mean())
            tag = f"   pixel-diff {d:6.2f}" + ("   <<< YAHI HAI" if d < 2 else "")
    cap.release()
    print(f"  {os.path.basename(p):45} {w}x{h}  {n:6d} frames{tag}")