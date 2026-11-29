import cv2
from modules.object_detection import ObjectDetection

# Load sample image
image = cv2.imread("dataset/images/face_test.jpg")

if image is None:
    raise ValueError("Sample image not found!")

# Initialize YOLO
detector = ObjectDetection()

# Detect objects
result, detected_objects = detector.detect_objects(image)

# Print detected objects
print("\nDetected Objects:")

for item in detected_objects:
    print(
        f"Object: {item['object']}, "
        f"Confidence: {item['confidence']}"
    )

# Display result
cv2.imshow("YOLO Object Detection", result)

# Save result
detector.save_result(result, "yolo_detection_result.jpg")

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nDetection result saved successfully!")