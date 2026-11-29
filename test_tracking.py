import cv2
from modules.object_tracking import ObjectTracking

# Open test video
video = cv2.VideoCapture(0)

if not video.isOpened():
    print("Error: Could not open webcam.")
    exit()

tracker = ObjectTracking()

# Read first frame
ret, frame = video.read()

if not ret:
    print("Error: Could not read webcam frame.")
    video.release()
    exit()

# Select object using mouse
bbox = cv2.selectROI("Select Object", frame, False)

if bbox[2] == 0 or bbox[3] == 0:
    print("No object selected.")
    video.release()
    cv2.destroyAllWindows()
    exit()

tracker.initialize_tracker(frame, bbox)

print("Object tracking started. Press Q to quit.")

while True:
    ret, frame = video.read()

    if not ret:
        break

    result, success = tracker.track_object(frame)

    if not success:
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

video.release()
cv2.destroyAllWindows()