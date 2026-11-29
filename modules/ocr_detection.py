import cv2
import pytesseract
import os

from config import OUTPUT_DIR

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
class OCRDetection:

    def __init__(self):

        self.output_dir = os.path.join(
            OUTPUT_DIR,
            "ocr_results"
        )

        os.makedirs(self.output_dir, exist_ok=True)

    # Preprocess image before OCR
    def preprocess_image(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        resized = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        processed = cv2.threshold(
            resized,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]

        return processed

    # Extract text from image
    def extract_text(self, image):

        processed_image = self.preprocess_image(image)

        extracted_text = pytesseract.image_to_string(
            processed_image,
            config="--oem 3 --psm 6"
        )

        return extracted_text.strip()

    # Save extracted text
    def save_text(self, text, filename):

        output_path = os.path.join(
            self.output_dir,
            filename
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(text)

        return output_path

    # Display OCR results
    def display_result(self, image, text):

        result = image.copy()

        cv2.putText(
            result,
            "OCR Text Detection",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return result