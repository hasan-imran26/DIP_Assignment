import cv2
import numpy as np
import matplotlib.pyplot as plt

# Path to input image
image_path = "images/sample.jpg"

# Read image using OpenCV
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")

# Convert BGR image to grayscale
gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

print("Image shape:", gray_image.shape)
print("Image data type:", gray_image.dtype)

# Display grayscale image
plt.figure(figsize=(7, 5))

plt.imshow(
    gray_image,
    cmap="gray"
)

plt.title("Grayscale Image")
plt.axis("off")

plt.show()

# Extract all 8 bit planes
# An 8-bit grayscale pixel contains 8 bits:
# Bit 7 (MSB) ... Bit 0 (LSB)
bit_planes = []

for bit in range(8):
    # Extract the selected bit
    plane = (gray_image >> bit) & 1

    # Convert 0/1 to 0/255 for visualization
    plane = plane * 255

    bit_planes.append(plane.astype(np.uint8))

# Display bit planes
fig, axes = plt.subplots(
    2,
    4,
    figsize=(14, 8)
)

for bit in range(8):
    row = bit // 4
    col = bit % 4

    axes[row, col].imshow(
        bit_planes[bit],
        cmap="gray"
    )

    axes[row, col].set_title(
        f"Bit Plane {bit}"
    )

    axes[row, col].axis("off")

plt.tight_layout()
plt.show()

# Display bit planes from MSB to LSB
fig, axes = plt.subplots(
    2,
    4,
    figsize=(14, 8)
)

for index, bit in enumerate(range(7, -1, -1)):
    row = index // 4
    col = index % 4

    axes[row, col].imshow(
        bit_planes[bit],
        cmap="gray"
    )

    axes[row, col].set_title(
        f"Bit Plane {bit}"
    )

    axes[row, col].axis("off")

plt.tight_layout()
plt.show()

# Display individual important bit planes
fig, axes = plt.subplots(
    1,
    4,
    figsize=(16, 4)
)

for index, bit in enumerate([7, 6, 5, 4]):
    axes[index].imshow(
        bit_planes[bit],
        cmap="gray"
    )

    axes[index].set_title(
        f"Bit Plane {bit}"
    )

    axes[index].axis("off")

plt.tight_layout()
plt.show()
