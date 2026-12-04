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

# Compute the normalised histogram (PDF) and CDF
histogram = cv2.calcHist([gray_image], [0], None, [256], [0, 256]).flatten()

total_pixels = gray_image.size
pdf = histogram / total_pixels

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
plt.plot(intensity_levels, cdf, color="darkorange")
plt.title("Cumulative Distribution Function (CDF)")
plt.xlabel("Intensity Level")
plt.ylabel("Cumulative Probability")
plt.xlim(0, 255)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Display the CDF as a step plot
plt.figure(figsize=(12, 5))

plt.step(intensity_levels, cdf, where="mid", color="darkorange", label="CDF")
plt.fill_between(intensity_levels, cdf, step="mid", alpha=0.2, color="orange")
plt.title("Cumulative Distribution Function (CDF) - Step Plot")
plt.xlabel("Intensity Level")
plt.ylabel("Cumulative Probability")
plt.xlim(0, 255)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()

plt.show()

# Analyze intensity percentiles using the CDF
p25 = int(np.searchsorted(cdf, 0.25))
p50 = int(np.searchsorted(cdf, 0.50))
p75 = int(np.searchsorted(cdf, 0.75))

print(f"25th percentile intensity: {p25} (CDF = {cdf[p25]:.4f})")
print(f"50th percentile (median) intensity: {p50} (CDF = {cdf[p50]:.4f})")
print(f"75th percentile intensity: {p75} (CDF = {cdf[p75]:.4f})")
print(f"Fraction of pixels with intensity <= 128: {cdf[128]:.4f}")

# Verify the CDF
print("Image dimensions:", gray_image.shape)
print("Total number of pixels:", total_pixels)
print("PDF sum:", np.sum(pdf))
print("Minimum CDF value:", np.min(cdf))
print("Maximum CDF value (CDF[255]):", cdf[-1])
print("Is CDF monotonically non-decreasing:", bool(np.all(np.diff(cdf) >= 0)))
