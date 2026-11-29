import cv2


class ObjectTracking:

    def __init__(self):
        self.tracker = None

    def initialize_tracker(self, frame, bounding_box):
        self.tracker = cv2.TrackerCSRT_create()
        success = self.tracker.init(frame, bounding_box)
        return success

    def track_object(self, frame):

        if self.tracker is None:
            return frame, False

        success, bounding_box = self.tracker.update(frame)

        if success:
            x, y, w, h = [int(v) for v in bounding_box]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Object Tracking",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        return frame, success