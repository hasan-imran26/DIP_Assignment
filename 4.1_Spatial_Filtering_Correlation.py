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


# Define a spatial correlation function
def spatial_correlation(image, kernel):
    image = image.astype(np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)

    kernel_height, kernel_width = kernel.shape
    pad_height = kernel_height // 2
    pad_width = kernel_width // 2

    padded_image = np.pad(
        image,
        ((pad_height, pad_height), (pad_width, pad_width)),
        mode="constant",
        constant_values=0
    )

    output = np.zeros_like(image, dtype=np.float32)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[
                i:i + kernel_height,
                j:j + kernel_width
            ]

            output[i, j] = np.sum(region * kernel)

    return output


# Apply correlation using a 3x3 averaging kernel
# Use a resized image for manual correlation to reduce execution time
small_image = cv2.resize(gray_image, (400, 300))

averaging_kernel = np.ones((3, 3), dtype=np.float32) / 9

correlated_image = spatial_correlation(small_image, averaging_kernel)
correlated_display = np.clip(correlated_image, 0, 255).astype(np.uint8)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(small_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(correlated_display, cmap="gray")
plt.title("Correlation with Averaging Kernel")
plt.axis("off")

plt.tight_layout()
plt.show()

# Apply different correlation kernels
kernels = {
    "Gaussian Blur 3x3": np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32) / 16,
    "Sobel X (Vertical Edge)": np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32),
    "Sobel Y (Horizontal Edge)": np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32),
    "Laplacian": np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ], dtype=np.float32),
    "Sharpening": np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32),
}

plt.figure(figsize=(16, 12))

plt.subplot(2, 3, 1)
plt.imshow(small_image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

for index, (name, kernel) in enumerate(kernels.items(), start=2):
    result = spatial_correlation(small_image, kernel)

    if "Sobel" in name or "Laplacian" in name:
        result = np.abs(result)

    result_display = np.clip(result, 0, 255).astype(np.uint8)

    plt.subplot(2, 3, index)
    plt.imshow(result_display, cmap="gray")
    plt.title(name)
    plt.axis("off")

plt.tight_layout()
plt.show()

# Display the correlation kernels
fig, axes = plt.subplots(1, len(kernels), figsize=(15, 3))

for ax, (name, kernel) in zip(axes, kernels.items()):
    ax.imshow(kernel, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title(name)
    ax.set_xticks(range(kernel.shape[1]))
    ax.set_yticks(range(kernel.shape[0]))

    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            ax.text(
                j, i, f"{kernel[i, j]:.2f}",
                ha="center", va="center", color="black"
            )

plt.tight_layout()
plt.show()

# Perform correlation using OpenCV
opencv_results = {}

for name, kernel in kernels.items():
    result = cv2.filter2D(
        gray_image,
        ddepth=cv2.CV_32F,
        kernel=kernel
    )

    opencv_results[name] = np.clip(result, 0, 255).astype(np.uint8)

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

for index, (name, result) in enumerate(opencv_results.items(), start=2):
    plt.subplot(2, 3, index)
    plt.imshow(result, cmap="gray")
    plt.title(f"{name} (OpenCV)")
    plt.axis("off")

plt.tight_layout()
plt.show()

# Verify correlation with an example
sample_region = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
], dtype=np.float32)

test_kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
], dtype=np.float32)

correlation_value = np.sum(sample_region * test_kernel)

print("Sample Image Region:")
print(sample_region)

print("\nCorrelation Kernel:")
print(test_kernel)

print("\nCorrelation Value at the Center:", correlation_value)
