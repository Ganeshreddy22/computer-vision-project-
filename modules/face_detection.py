import cv2
import os
from config import HAAR_CASCADE, PROCESSED_IMAGE_DIR


class FaceDetection:

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(HAAR_CASCADE)

        if self.face_cascade.empty():
            raise ValueError("Haar Cascade model not loaded!")

        os.makedirs(PROCESSED_IMAGE_DIR, exist_ok=True)

    def detect_faces(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        result = image.copy()
        count = 0

        for (x, y, w, h) in faces:
            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                result,
                "Face",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            count += 1

        return result, count

    def save_result(self, image, filename):

        output_path = os.path.join(
            PROCESSED_IMAGE_DIR,
            filename
        )

        cv2.imwrite(output_path, image)

        return output_path