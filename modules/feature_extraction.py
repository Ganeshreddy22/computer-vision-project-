import cv2
import numpy as np
import os

from skimage.feature import hog
from skimage import exposure
from config import PROCESSED_IMAGE_DIR


class FeatureExtraction:

    def __init__(self):
        os.makedirs(PROCESSED_IMAGE_DIR, exist_ok=True)

    # 1. HOG Feature Extraction
    def extract_hog(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        resized = cv2.resize(gray, (128, 128))

        features, hog_image = hog(
            resized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True
        )

        hog_image = exposure.rescale_intensity(
            hog_image,
            in_range=(0, 10)
        )

        return features, hog_image

    # 2. Extract Basic Image Features
    def extract_basic_features(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        mean = np.mean(gray)
        standard_deviation = np.std(gray)
        minimum = np.min(gray)
        maximum = np.max(gray)

        return {
            "Mean Intensity": mean,
            "Standard Deviation": standard_deviation,
            "Minimum Intensity": minimum,
            "Maximum Intensity": maximum
        }

    # 3. Save HOG Visualization
    def save_result(self, image, filename):

        path = os.path.join(
            PROCESSED_IMAGE_DIR,
            filename
        )

        cv2.imwrite(path, image)

        return path
