import cv2
import os
from config import PROCESSED_IMAGE_DIR


class ImageSegmentation:

    def __init__(self):
        os.makedirs(PROCESSED_IMAGE_DIR, exist_ok=True)

    # 1. Edge Detection using Canny
    def edge_detection(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        edges = cv2.Canny(gray, 100, 200)

        return edges

    # 2. Image Thresholding
    def thresholding(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        _, threshold = cv2.threshold(
            gray, 127, 255, cv2.THRESH_BINARY
        )

        return threshold

    # 3. Contour Detection
    def contour_detection(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        _, threshold = cv2.threshold(
            gray, 127, 255, cv2.THRESH_BINARY
        )

        contours, _ = cv2.findContours(
            threshold,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = image.copy()

        cv2.drawContours(
            result,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        return result, len(contours)

    # Save Results
    def save_result(self, image, filename):

        path = os.path.join(
            PROCESSED_IMAGE_DIR,
            filename
        )

        cv2.imwrite(path, image)

        return path
