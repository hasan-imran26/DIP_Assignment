import cv2
import numpy as np
import matplotlib.pyplot as plt

# Path to input image
image_path = "images/sample.jpg"

# Read image using OpenCV
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")

# Convert BGR to RGB for Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Image shape:", image.shape)
print("Grayscale image shape:", gray_image.shape)

# Display original and grayscale images
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(image_rgb)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(gray_image, cmap="gray")
axes[1].set_title("Grayscale Image")
axes[1].axis("off")

plt.tight_layout()
plt.show()

# Generate grayscale histogram using OpenCV
gray_histogram = cv2.calcHist(
    [gray_image],
    [0],
    None,
    [256],
    [0, 256]
)

print("Histogram shape:", gray_histogram.shape)

# Display grayscale histogram
plt.figure(figsize=(10, 5))

plt.plot(gray_histogram)

plt.title("Grayscale Image Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.xlim(0, 255)
plt.grid()

plt.show()

# Display image and its histogram
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].imshow(gray_image, cmap="gray")
axes[0].set_title("Grayscale Image")
axes[0].axis("off")

axes[1].plot(gray_histogram)
axes[1].set_title("Grayscale Histogram")
axes[1].set_xlabel("Pixel Intensity")
axes[1].set_ylabel("Frequency")
axes[1].set_xlim(0, 255)
axes[1].grid()

plt.tight_layout()
plt.show()

# Generate RGB channel histograms
red_histogram = cv2.calcHist(
    [image_rgb], [0], None, [256], [0, 256]
)

green_histogram = cv2.calcHist(
    [image_rgb], [1], None, [256], [0, 256]
)

blue_histogram = cv2.calcHist(
    [image_rgb], [2], None, [256], [0, 256]
)

# Display RGB histograms
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(red_histogram)
axes[0].set_title("Red Channel Histogram")
axes[0].set_xlabel("Intensity")
axes[0].set_ylabel("Frequency")
axes[0].set_xlim(0, 255)
axes[0].grid()

axes[1].plot(green_histogram)
axes[1].set_title("Green Channel Histogram")
axes[1].set_xlabel("Intensity")
axes[1].set_ylabel("Frequency")
axes[1].set_xlim(0, 255)
axes[1].grid()

axes[2].plot(blue_histogram)
axes[2].set_title("Blue Channel Histogram")
axes[2].set_xlabel("Intensity")
axes[2].set_ylabel("Frequency")
axes[2].set_xlim(0, 255)
axes[2].grid()

plt.tight_layout()
plt.show()

# Combined RGB histogram
plt.figure(figsize=(10, 6))

plt.plot(red_histogram, color="red", label="Red")
plt.plot(green_histogram, color="green", label="Green")
plt.plot(blue_histogram, color="blue", label="Blue")

plt.title("Combined RGB Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.xlim(0, 255)
plt.legend()
plt.grid()

plt.show()

# Generate histogram using Matplotlib
plt.figure(figsize=(10, 5))

plt.hist(
    gray_image.ravel(),
    bins=256,
    range=(0, 256)
)

plt.title("Grayscale Histogram Using Matplotlib")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.xlim(0, 255)
plt.grid()

plt.show()

# Compare RGB image and its histograms
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].imshow(image_rgb)
axes[0, 0].set_title("Original RGB Image")
axes[0, 0].axis("off")

axes[0, 1].plot(red_histogram, color="red")
axes[0, 1].set_title("Red Channel")
axes[0, 1].set_xlim(0, 255)
axes[0, 1].grid()

axes[1, 0].plot(green_histogram, color="green")
axes[1, 0].set_title("Green Channel")
axes[1, 0].set_xlim(0, 255)
axes[1, 0].grid()

axes[1, 1].plot(blue_histogram, color="blue")
axes[1, 1].set_title("Blue Channel")
axes[1, 1].set_xlim(0, 255)
axes[1, 1].grid()

plt.tight_layout()
plt.show()
