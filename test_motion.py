import cv2
from modules.motion_detection import MotionDetection

detector = MotionDetection()

# Open the computer webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Unable to open webcam!")

previous_frame = None

print("Motion Detection Started")
print("Press Q to stop")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    result, mask, motion_count = detector.detect_motion(frame)

    cv2.imshow("Motion Detection", result)
    cv2.imshow("Motion Mask", mask)

    if previous_frame is not None:
        flow_image = detector.optical_flow(
            previous_frame,
            frame
        )

        cv2.imshow("Optical Flow", flow_image)

    previous_frame = frame.copy()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Motion Detection Completed Successfully!")