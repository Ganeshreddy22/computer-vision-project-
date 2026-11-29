import cv2
import os
from ultralytics import YOLO
from config import DETECTED_OBJECT_DIR, YOLO_MODEL


class ObjectDetection:

    def __init__(self):

        self.model = YOLO(YOLO_MODEL)

        os.makedirs(DETECTED_OBJECT_DIR, exist_ok=True)

    def detect_objects(self, image):

        results = self.model(image)

        result_image = results[0].plot()

        detected_objects = []

        for box in results[0].boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            object_name = self.model.names[class_id]

            detected_objects.append({
                "object": object_name,
                "confidence": round(confidence, 2)
            })

        return result_image, detected_objects

    def save_result(self, image, filename):

        output_path = os.path.join(
            DETECTED_OBJECT_DIR,
            filename
        )

        cv2.imwrite(output_path, image)

        return output_path