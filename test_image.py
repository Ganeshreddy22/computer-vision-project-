import cv2
from modules.image_processing import ImageProcessing

processor = ImageProcessing()

image = processor.load_image("dataset/images/test.jpg")

resized = processor.resize_image(image)
gray = processor.convert_grayscale(resized)
enhanced = processor.enhance_image(gray)

processor.save_image(resized, "resized.jpg")
processor.save_image(gray, "grayscale.jpg")
processor.save_image(enhanced, "enhanced.jpg")

print("Original Image:", image.shape)
print("Resized Image:", resized.shape)
print("Grayscale Image:", gray.shape)
print("Image enhancement completed!")

cv2.imshow("Original Image", image)
cv2.imshow("Resized Image", resized)
cv2.imshow("Grayscale Image", gray)
cv2.imshow("Enhanced Image", enhanced)

cv2.waitKey(0)
cv2.destroyAllWindows()
