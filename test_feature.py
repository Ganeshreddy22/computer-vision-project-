import cv2

from modules.feature_extraction import FeatureExtraction

# Create feature extraction object
extractor = FeatureExtraction()

# Load input image
image = cv2.imread("dataset/images/test.jpg")

if image is None:
    raise FileNotFoundError("Test image not found!")

# Extract HOG features
features, hog_image = extractor.extract_hog(image)

# Extract basic features
basic_features = extractor.extract_basic_features(image)

# Save HOG visualization
extractor.save_result(hog_image, "hog_features.jpg")

# Display results
print("\nFEATURE EXTRACTION RESULTS")
print("--------------------------------")

print("HOG Feature Vector Size:", features.shape)

for key, value in basic_features.items():
    print(key, ":", round(float(value), 2))

print("--------------------------------")
print("Feature Extraction Completed Successfully!")

cv2.imshow("Original Image", image)
cv2.imshow("HOG Feature Visualization", hog_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
