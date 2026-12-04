import cv2
import numpy as np
import matplotlib.pyplot as plt

# Path to input image
image_path = "images/sample.jpg"

# Read image using OpenCV
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Convert BGR to RGB for Matplotlib and grayscale for processing
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Display original and grayscale images
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(rgb_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()

# Generate histogram, PDF, and CDF
histogram = cv2.calcHist([gray_image], [0], None, [256], [0, 256]).flatten()

pdf = histogram / gray_image.size
cdf = np.cumsum(pdf)

intensity_levels = np.arange(256)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(intensity_levels, pdf)
plt.title("Normalised Histogram (PDF)")
plt.xlabel("Intensity Level")
plt.ylabel("Probability")
plt.xlim(0, 255)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(intensity_levels, cdf)
plt.title("Cumulative Distribution Function (CDF)")
plt.xlabel("Intensity Level")
plt.ylabel("Cumulative Probability")
plt.xlim(0, 255)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Perform histogram equalization using CDF
cdf_nonzero = cdf[cdf > 0]
cdf_min = cdf_nonzero[0]

if cdf[-1] > cdf_min:
    equalization_map = np.round(
        (cdf - cdf_min) / (cdf[-1] - cdf_min) * 255
    )
else:
    equalization_map = np.arange(256)

equalization_map = np.clip(equalization_map, 0, 255).astype(np.uint8)

equalized_image = equalization_map[gray_image]

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(equalized_image, cmap="gray")
plt.title("CDF Histogram Equalized Image")
plt.axis("off")

plt.tight_layout()
plt.show()

# Compare with OpenCV histogram equalization
opencv_equalized = cv2.equalizeHist(gray_image)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(equalized_image, cmap="gray")
plt.title("Manual CDF Equalization")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(opencv_equalized, cmap="gray")
plt.title("OpenCV Equalization")
plt.axis("off")

plt.tight_layout()
plt.show()

# Compare histograms before and after equalization
original_histogram = cv2.calcHist(
    [gray_image], [0], None, [256], [0, 256]
).flatten()

equalized_histogram = cv2.calcHist(
    [equalized_image], [0], None, [256], [0, 256]
).flatten()

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(intensity_levels, original_histogram)
plt.title("Original Histogram")
plt.xlabel("Intensity Level")
plt.ylabel("Pixel Count")
plt.xlim(0, 255)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(intensity_levels, equalized_histogram)
plt.title("Equalized Histogram")
plt.xlabel("Intensity Level")
plt.ylabel("Pixel Count")
plt.xlim(0, 255)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Display the CDF-based transformation curve
plt.figure(figsize=(10, 5))

plt.plot(intensity_levels, equalization_map)
plt.title("CDF-Based Histogram Equalization Mapping")
plt.xlabel("Original Intensity Level")
plt.ylabel("Equalized Intensity Level")
plt.xlim(0, 255)
plt.ylim(0, 255)
plt.grid(True, alpha=0.3)

plt.show()

# Verify the equalization results
equalized_pdf = equalized_histogram / equalized_image.size
equalized_cdf = np.cumsum(equalized_pdf)

print("Original image shape:", gray_image.shape)
print("Equalized image shape:", equalized_image.shape)
print("Original PDF sum:", np.sum(pdf))
print("Equalized PDF sum:", np.sum(equalized_pdf))
print("Final original CDF value:", cdf[-1])
print("Final equalized CDF value:", equalized_cdf[-1])
print(
    "Max pixel difference vs OpenCV equalizeHist:",
    int(np.max(np.abs(
        equalized_image.astype(np.int16) - opencv_equalized.astype(np.int16)
    )))
)
