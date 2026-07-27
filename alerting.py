import cv2, numpy as np, json
from ultralytics import YOLO

# ================= CONFIG =================
THRESH = 0.38      # p/m2 - alert threshold
WINDOW_S = 1.0      # trend fit over this many seconds
HORIZON  = 2.0     # how far ahead to predict
SMOOTH_N = 5       # rolling median size
CONFIRM  = 3       # need this many frames in a row
STEP     = 1
# ==========================================

H   = np.load("homography.npy")
cfg = json.load(open("points.json"))
PPM = cfg["ppm"]
ZW, ZH = cfg["tiles_x"]*cfg["tile_m"], cfg["tiles_y"]*cfg["tile_m"]
AREA = ZW*ZH

model = YOLO("yolov8m.pt")
cap = cv2.VideoCapture("test.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
WIN_N = max(3, int(WINDOW_S*fps/STEP))

print(f"Zone {AREA:.2f} m2 | fps {fps:.1f} | window {WINDOW_S}s = {WIN_N} samples")
print(f"THRESH {THRESH} | horizon {HORIZON}s\n", flush=True)

t_hist, d_hist, rows = [], [], []
fixed_t, trend_t = None, None
fixed_run, trend_run = 0, 0
i = 0

while True:
    ok, fr = cap.read()
    if not ok: break
    if i % STEP:
        i += 1; continue

    t = i/fps
    b = model(fr, classes=[0], conf=0.10, verbose=False)[0].boxes.xyxy.cpu().numpy()
    n = 0
    if len(b):
        feet = np.array([[(x1+x2)/2, y2] for x1,y1,x2,y2 in b], dtype=np.float32)
        w = cv2.perspectiveTransform(feet.reshape(-1,1,2), H).reshape(-1,2)/PPM
        n = int(((w[:,0]>=0)&(w[:,0]<=ZW)&(w[:,1]>=0)&(w[:,1]<=ZH)).sum())

    raw = n/AREA
    t_hist.append(t); d_hist.append(raw)

    sm = float(np.median(d_hist[-SMOOTH_N:]))

    slope = 0.0
    if len(d_hist) >= WIN_N:
        tw = np.array(t_hist[-WIN_N:])
        dw = np.array([np.median(d_hist[max(0,k-SMOOTH_N+1):k+1])
                       for k in range(len(d_hist)-WIN_N, len(d_hist))])
        slope = float(np.polyfit(tw, dw, 1)[0])

    proj = sm + slope*HORIZON

    fixed_run = fixed_run+1 if sm   >= THRESH else 0
    trend_run = trend_run+1 if proj >= THRESH else 0

    if fixed_t is None and fixed_run >= CONFIRM:
        fixed_t = t; print(f"  [{t:5.2f}s] FIXED alert   (density {sm:.3f})", flush=True)
    if trend_t is None and trend_run >= CONFIRM:
        trend_t = t; print(f"  [{t:5.2f}s] TREND alert   (now {sm:.3f}, "
                           f"slope {slope:+.3f}/s, proj {proj:.3f})", flush=True)

    rows.append({"t":round(t,3), "n":n, "raw":round(raw,3), "smooth":round(sm,3),
                 "slope":round(slope,4), "proj":round(proj,3)})
    i += 1

cap.release()

print("\n" + "="*46)
print(f"  Fixed-threshold alert : "
      f"{f'{fixed_t:.2f}s' if fixed_t is not None else 'never'}")
print(f"  Trend-based alert     : "
      f"{f'{trend_t:.2f}s' if trend_t is not None else 'never'}")
if fixed_t is not None and trend_t is not None:
    print(f"  LEAD TIME             : {fixed_t-trend_t:+.2f} s")
print("="*46)

d = [r["smooth"] for r in rows]
s = [r["slope"] for r in rows]
print(f"\n  density  {min(d):.3f} -> {max(d):.3f}")
print(f"  slope    {min(s):+.3f} -> {max(s):+.3f} p/m2/s")

json.dump({"config":{"thresh":THRESH,"window_s":WINDOW_S,"horizon":HORIZON,
                     "smooth_n":SMOOTH_N,"confirm":CONFIRM,"area":AREA},
           "fixed_alert_t":fixed_t, "trend_alert_t":trend_t,
           "series":rows}, open("alert_log.json","w"), indent=2)
print("\nalert_log.json saved")