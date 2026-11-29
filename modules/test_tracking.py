import cv2
from modules.object_tracking import ObjectTracking

tracker = ObjectTracking()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Unable to open webcam!")

ret, frame = cap.read()

if not ret:
    raise RuntimeError("Unable to read webcam frame!")

frame = cv2.resize(frame, (640, 480))

print("Select an object using your mouse.")
print("Press ENTER or SPACE to confirm selection.")

bounding_box = cv2.selectROI(
    "Select Object",
    frame,
    False
)

cv2.destroyWindow("Select Object")

if bounding_box[2] == 0 or bounding_box[3] == 0:
    cap.release()
    cv2.destroyAllWindows()
    raise ValueError("No object selected!")

success = tracker.initialize_tracker(frame, bounding_box)

if not success:
    cap.release()
    cv2.destroyAllWindows()
    raise RuntimeError("Tracker initialization failed!")

print("Object Tracking Started")
print("Press Q to stop tracking.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    result, tracking_success = tracker.track_object(frame)

    if not tracking_success:
        cv2.putText(
            result,
            "Tracking Lost",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("Object Tracking", result)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Object Tracking Completed!")
