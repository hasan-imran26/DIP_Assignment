import cv2
import numpy as np
import matplotlib.pyplot as plt

# Path to input image
image_path = "images/sample.jpg"

# Read image using OpenCV
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")

# Convert BGR to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

print("Image shape:", image_rgb.shape)
print("Image data type:", image_rgb.dtype)

# Convert to grayscale
gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

print("Grayscale image shape:", gray_image.shape)

# Display original and grayscale images
fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)

axes[0].imshow(image_rgb)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(
    gray_image,
    cmap="gray"
)
axes[1].set_title("Grayscale Image")
axes[1].axis("off")

plt.tight_layout()
plt.show()

# Binary thresholding: s = 255 if r > T else 0
threshold_value = 127

_, binary_threshold = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_BINARY
)

plt.figure(figsize=(7, 5))

plt.imshow(
    binary_threshold,
    cmap="gray"
)
plt.title("Binary Thresholding")
plt.axis("off")

plt.show()

# Binary inverse thresholding: s = 0 if r > T else 255
_, binary_inverse = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_BINARY_INV
)

plt.figure(figsize=(7, 5))

plt.imshow(
    binary_inverse,
    cmap="gray"
)
plt.title("Binary Inverse Thresholding")
plt.axis("off")

plt.show()

# Truncation thresholding: s = T if r > T else r
_, trunc_threshold = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_TRUNC
)

plt.figure(figsize=(7, 5))

plt.imshow(
    trunc_threshold,
    cmap="gray"
)
plt.title("Truncation Thresholding")
plt.axis("off")

plt.show()

# To-zero thresholding: s = r if r > T else 0
_, tozero_threshold = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_TOZERO
)

plt.figure(figsize=(7, 5))

plt.imshow(
    tozero_threshold,
    cmap="gray"
)
plt.title("To-Zero Thresholding")
plt.axis("off")

plt.show()

# To-zero inverse thresholding: s = 0 if r > T else r
_, tozero_inverse = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_TOZERO_INV
)

plt.figure(figsize=(7, 5))

plt.imshow(
    tozero_inverse,
    cmap="gray"
)
plt.title("To-Zero Inverse Thresholding")
plt.axis("off")

plt.show()

# Comparison of thresholding methods
fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 10)
)

axes[0, 0].imshow(gray_image, cmap="gray")
axes[0, 0].set_title("Grayscale")
axes[0, 0].axis("off")

axes[0, 1].imshow(binary_threshold, cmap="gray")
axes[0, 1].set_title("Binary")
axes[0, 1].axis("off")

axes[0, 2].imshow(binary_inverse, cmap="gray")
axes[0, 2].set_title("Binary Inverse")
axes[0, 2].axis("off")

axes[1, 0].imshow(trunc_threshold, cmap="gray")
axes[1, 0].set_title("Truncation")
axes[1, 0].axis("off")

axes[1, 1].imshow(tozero_threshold, cmap="gray")
axes[1, 1].set_title("To-Zero")
axes[1, 1].axis("off")

axes[1, 2].imshow(tozero_inverse, cmap="gray")
axes[1, 2].set_title("To-Zero Inverse")
axes[1, 2].axis("off")

plt.tight_layout()
plt.show()
