import cv2
import time
from ultralytics import YOLO

# Load YOLOv8-small. First run downloads the weights (~22 MB), then it's cached.
model = YOLO("yolov8s.pt")

# Open the webcam (0 = default camera)
cap = cv2.VideoCapture("video1.mp4")
if not cap.isOpened():
    print("ERROR: could not open webcam")
    exit()

print("Running. Press Q in the video window to quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # --- time only the inference, this is your latency measurement ---
    start = time.time()
    results = model(frame, classes=[0], verbose=False)  # class 0 = person
    latency_ms = (time.time() - start) * 1000
    fps = 1000 / latency_ms if latency_ms > 0 else 0

    # draw boxes + count
    annotated = results[0].plot()
    person_count = len(results[0].boxes)

    # overlay stats on the frame
    text = f"People: {person_count}   {latency_ms:.0f} ms   {fps:.0f} FPS"
    cv2.putText(annotated, text, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow("Crowd Monitor - press Q to quit", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()