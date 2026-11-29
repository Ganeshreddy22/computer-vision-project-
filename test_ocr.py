import cv2
import numpy as np
from modules.ocr_detection import OCRDetection

# Create a sample image containing text
image = np.ones((300, 700, 3), dtype=np.uint8) * 255

cv2.putText(
    image,
    "AI SMART SURVEILLANCE",
    (30, 100),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 0, 0),
    2
)

cv2.putText(
    image,
    "OBJECT DETECTION SYSTEM",
    (30, 180),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 0, 0),
    2
)

# Initialize OCR
ocr = OCRDetection()

# Extract text
extracted_text = ocr.extract_text(image)

print("\n========== OCR RESULT ==========")
print(extracted_text)

# Save extracted text
output_path = ocr.save_text(
    extracted_text,
    "ocr_test_result.txt"
)

print("\nText saved at:", output_path)

cv2.imshow("OCR Test Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()