import cv2, numpy as np, json

H   = np.load("homography.npy")
cfg = json.load(open("points.json"))
PPM = cfg["ppm"]
ZW, ZH = cfg["tiles_x"]*cfg["tile_m"], cfg["tiles_y"]*cfg["tile_m"]
quad = np.float32(cfg["src_points"])

SCALE = 0.7
img = cv2.imread("frame.jpg")
base = cv2.resize(img, None, fx=SCALE, fy=SCALE)
cv2.polylines(base, [(quad*SCALE).astype(np.int32).reshape(-1,1,2)], True, (255,0,0), 2)
disp = base.copy()
pts = []

def redraw():
    global disp
    disp = base.copy()
    for i,(x,y) in enumerate(pts,1):
        cv2.circle(disp,(x,y),4,(0,255,255),-1)
        cv2.putText(disp,str(i),(x+6,y-6),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,255),1)

def on_mouse(e,x,y,f,p):
    if e==cv2.EVENT_LBUTTONDOWN:
        pts.append((x,y)); redraw()

cv2.namedWindow("GT"); cv2.setMouseCallback("GT", on_mouse)
print("Blue quad ke ANDAR har insaan ke PAER pe click.")
print("u = undo,  r = reset,  s = save aur band")

while True:
    show = disp.copy()
    cv2.putText(show,f"marked: {len(pts)}   u=undo  r=reset  s=save",
                (15,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    cv2.imshow("GT",show)
    k = cv2.waitKey(20)&0xFF
    if k==ord('u') and pts: pts.pop(); redraw()
    elif k==ord('r'): pts.clear(); redraw()
    elif k==ord('s'): break

cv2.destroyAllWindows()

full  = np.float32([[x/SCALE, y/SCALE] for x,y in pts])
world = cv2.perspectiveTransform(full.reshape(-1,1,2), H).reshape(-1,2)/PPM
inside = (world[:,0]>=0)&(world[:,0]<=ZW)&(world[:,1]>=0)&(world[:,1]<=ZH)
G = world[inside]

json.dump({"gt_world":G.tolist(),"zone_w":ZW,"zone_h":ZH}, open("gt.json","w"), indent=2)
print(f"\nMarked: {len(pts)}   |   zone ke andar: {len(G)}")
print(f"TRUE DENSITY: {len(G)/(ZW*ZH):.3f} p/m2")