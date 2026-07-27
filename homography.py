import cv2
import numpy as np
import json

# ===== YE 3 LINES BADALNI HAIN (click karne ke baad) =====
TILES_X = 12      # kitni tiles CHAUDAI mein (left-right)
TILES_Y = 6     # kitni tiles GEHRAI mein (up-down)
TILE_M  = 0.60    # ek tile ka size METRE mein (abhi guess)
# =========================================================

IMG = "frame.jpg"
DISPLAY_SCALE = 0.7   # window screen pe fit karne ke liye
PPM = 100             # output image mein 1 metre = 100 pixels

img = cv2.imread(IMG)
if img is None:
    raise SystemExit("ERROR: frame.jpg nahi mila")

Himg, Wimg = img.shape[:2]
disp  = cv2.resize(img, (int(Wimg * DISPLAY_SCALE), int(Himg * DISPLAY_SCALE)))
clone = disp.copy()
points = []

LABELS = ["1: UPAR-BAAYAN", "2: UPAR-DAAYAN", "3: NEECHE-DAAYAN", "4: NEECHE-BAAYAN"]

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        cv2.circle(disp, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(disp, str(len(points)), (x + 12, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        if len(points) > 1:
            cv2.line(disp, points[-2], points[-1], (0, 255, 0), 2)
        if len(points) == 4:
            cv2.line(disp, points[3], points[0], (0, 255, 0), 2)

cv2.namedWindow("Click 4 corners")
cv2.setMouseCallback("Click 4 corners", on_mouse)
print("Order: upar-baayan -> upar-daayan -> neeche-daayan -> neeche-baayan")
print("r = reset (dobara se),  q = quit")

while True:
    show = disp.copy()
    txt = "Ab click karo -> " + LABELS[len(points)] if len(points) < 4 \
          else "DONE! koi bhi key dabao"
    cv2.putText(show, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    cv2.imshow("Click 4 corners", show)

    k = cv2.waitKey(20) & 0xFF
    if k == ord('r'):
        points.clear()
        disp = clone.copy()
    elif k == ord('q'):
        cv2.destroyAllWindows()
        raise SystemExit("Cancelled")
    elif len(points) == 4 and k != 255:
        break

cv2.destroyAllWindows()

# display coords -> full resolution coords
src_pts = np.float32([[x / DISPLAY_SCALE, y / DISPLAY_SCALE] for x, y in points])
print("\nFull-res points:")
for i, (x, y) in enumerate(src_pts, 1):
    print(f"  {i}: ({x:.1f}, {y:.1f})")

# real-world rectangle
real_w = TILES_X * TILE_M
real_h = TILES_Y * TILE_M
out_w  = int(real_w * PPM)
out_h  = int(real_h * PPM)

dst_pts = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])

Hmat = cv2.getPerspectiveTransform(src_pts, dst_pts)
topdown = cv2.warpPerspective(img, Hmat, (out_w, out_h))

cv2.imwrite("topdown.jpg", topdown)
np.save("homography.npy", Hmat)
with open("points.json", "w") as f:
    json.dump({"src_points": src_pts.tolist(),
               "tiles_x": TILES_X, "tiles_y": TILES_Y,
               "tile_m": TILE_M, "ppm": PPM}, f, indent=2)

print(f"\nSUCCESS")
print(f"  Real area : {real_w} m x {real_h} m  = {real_w * real_h} m2")
print(f"  topdown.jpg banaya ({out_w} x {out_h} px)")
print(f"  homography.npy + points.json saved")