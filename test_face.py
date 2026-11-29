import cv2
from modules.face_detection import FaceDetection

# Load sample image
image = cv2.imread("dataset/images/face_test.jpg")

if image is None:
    raise ValueError("Sample image not found!")

# Initialize face detection
detector = FaceDetection()

# Detect faces
result, count = detector.detect_faces(image)

# Display results
print("Faces Detected:", count)

cv2.imshow("Face Detection Result", result)

# Save result
detector.save_result(result, "face_detection_result.jpg")

cv2.waitKey(0)
cv2.destroyAllWindows()

print("Result saved successfully!")