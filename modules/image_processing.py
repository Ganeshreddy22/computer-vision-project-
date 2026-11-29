import cv2
import os
from config import (
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    PROCESSED_IMAGE_DIR
)


class ImageProcessing:

    def __init__(self):
        os.makedirs(PROCESSED_IMAGE_DIR, exist_ok=True)

    # 1. Image Loading
    def load_image(self, image_path):

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Unable to load image")

        return image

    # 2. Image Resizing
    def resize_image(self, image):

        resized = cv2.resize(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT)
        )

        return resized

    # 3. Grayscale Conversion
    def convert_grayscale(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        return gray

    # 4. Image Enhancement
    def enhance_image(self, image):

        enhanced = cv2.equalizeHist(image)

        return enhanced

    # Save Processed Image
    def save_image(self, image, filename):

        output_path = os.path.join(
            PROCESSED_IMAGE_DIR,
            filename
        )

        cv2.imwrite(output_path, image)

        return output_path