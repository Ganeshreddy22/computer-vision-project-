import cv2

from modules.image_segmentation import ImageSegmentation

# Create segmentation object
segmenter = ImageSegmentation()

# Load input image
image = cv2.imread("dataset/images/test.jpg")

if image is None:
    raise FileNotFoundError("Test image not found!")

# 1. Edge Detection
edges = segmenter.edge_detection(image)

# 2. Thresholding
threshold = segmenter.thresholding(image)

# 3. Contour Detection
contours, count = segmenter.contour_detection(image)

# Save outputs
segmenter.save_result(edges, "edges.jpg")
segmenter.save_result(threshold, "threshold.jpg")
segmenter.save_result(contours, "contours.jpg")

# Display results
cv2.imshow("Original Image", image)
cv2.imshow("Edge Detection", edges)
cv2.imshow("Thresholding", threshold)
cv2.imshow("Contour Detection", contours)

print("Image Segmentation Completed Successfully!")
print("Number of detected contours:", count)

cv2.waitKey(0)
cv2.destroyAllWindows()
