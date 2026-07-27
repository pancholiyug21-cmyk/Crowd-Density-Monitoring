import cv2
import numpy as np
import json

with open("points.json") as f:
    cfg = json.load(f)
PPM = cfg["ppm"]

img = cv2.imread("topdown.jpg")
if img is None:
    raise SystemExit("ERROR: topdown.jpg nahi mila")

H, W = img.shape[:2]
base = img.copy()
state = {"disp": img.copy(), "phase": 0}
clicks = [[], []]
NAMES = ["HORIZONTAL - left se right", "VERTICAL - upar se neeche"]

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        p = state["phase"]
        clicks[p].append((x, y))
        n = len(clicks[p])
        cv2.circle(state["disp"], (x, y), 5, (0, 0, 255), -1)
        cv2.putText(state["disp"], str(n), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

cv2.namedWindow("Tiles")
cv2.setMouseCallback("Tiles", on_mouse)

print("=" * 50)
print("SPACE = agle step pe jao   |   r = reset   |   q = quit")
print("=" * 50)
print("\nSTEP A:", NAMES[0])

while True:
    show = state["disp"].copy()
    cv2.putText(show, NAMES[state["phase"]], (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(show, f"dots: {len(clicks[state['phase']])}   SPACE=next", (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.imshow("Tiles", show)

    k = cv2.waitKey(20) & 0xFF
    if k == ord('q'):
        break
    if k == ord('r'):
        clicks[state["phase"]].clear()
        state["disp"] = base.copy()
    if k == ord(' '):
        if state["phase"] == 0:
            state["phase"] = 1
            state["disp"] = base.copy()
            print("\nSTEP B:", NAMES[1])
        else:
            break

cv2.destroyAllWindows()

def report(pts, idx, total_px, label):
    if len(pts) < 2:
        print(f"\n{label}: bahut kam dots ({len(pts)}) - skip")
        return None
    vals = sorted(p[idx] for p in pts)
    diffs = np.diff(vals)
    med = float(np.median(diffs))
    tiles = total_px / med
    print(f"\n--- {label} ---")
    print(f"  dots        : {len(vals)}   ({len(diffs)} gaps)")
    print(f"  gaps (px)   : {[round(float(d),1) for d in diffs]}")
    print(f"  median gap  : {med:.1f} px  = {med/PPM:.3f} m (current scale)")
    print(f"  TOTAL TILES : {tiles:.1f}")
    return tiles

print("\n" + "=" * 50)
tx = report(clicks[0], 0, W, "HORIZONTAL")
ty = report(clicks[1], 1, H, "VERTICAL")

if tx and ty:
    print("\n" + "=" * 50)
    print("SCRIPT MEIN YE DAALO:")
    print(f"  TILES_X = {round(tx)}")
    print(f"  TILES_Y = {round(ty)}")
    print(f"  TILE_M  = 0.60")
    print(f"\n  => Area = {round(tx)*0.60:.1f} m x {round(ty)*0.60:.1f} m"
          f" = {round(tx)*0.60*round(ty)*0.60:.1f} m2")
    print("=" * 50)