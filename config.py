import os

# Main project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset directories
IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "images")
VIDEO_DIR = os.path.join(BASE_DIR, "dataset", "videos")
TEST_IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "test_images")

# Model directories
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Output directories
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PROCESSED_IMAGE_DIR = os.path.join(OUTPUT_DIR, "processed_images")
DETECTED_OBJECT_DIR = os.path.join(OUTPUT_DIR, "detected_objects")

# Model paths
YOLO_MODEL = os.path.join(MODEL_DIR, "yolov8n.pt")
HAAR_CASCADE = os.path.join(
    MODEL_DIR, "haarcascade_frontalface_default.xml"
)

# Image settings
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Application settings
APP_TITLE = "AI Smart Surveillance System"