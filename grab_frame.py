import cv2

cap = cv2.VideoCapture("video1.mp4")

# 100th frame pe jao (shuruaat chhod ke, jahan log dikhein)
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ok, frame = cap.read()

if ok:
    cv2.imwrite("frame.jpg", frame)
    print("SUCCESS: frame.jpg save ho gaya. Size:", frame.shape[1], "x", frame.shape[0])
else:
    print("ERROR: frame nahi mila")

cap.release()