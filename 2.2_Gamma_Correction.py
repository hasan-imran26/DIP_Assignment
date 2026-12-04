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
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

print("Image shape:", image_rgb.shape)
print("Image data type:", image_rgb.dtype)

# Display original image
plt.figure(figsize=(7, 5))

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.show()


# Power-law (gamma) transformation: s = c * r^gamma
def gamma_correction(image, gamma, c=1.0):
    # Normalize pixel values to [0, 1]
    r = image.astype(np.float32) / 255.0

    # Apply power-law transformation
    s = c * np.power(r, gamma)

    # Convert back to [0, 255]
    output = np.clip(
        s * 255.0,
        0,
        255
    ).astype(np.uint8)

    return output


# Gamma < 1: expands darker values, making the image brighter
gamma = 0.5

gamma_05 = gamma_correction(
    image,
    gamma
)

gamma_05_rgb = cv2.cvtColor(
    gamma_05,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(gamma_05_rgb)
plt.title("Gamma Correction (gamma = 0.5)")
plt.axis("off")

plt.show()

# Gamma = 1: identity transformation, image remains unchanged
gamma = 1.0

gamma_1 = gamma_correction(
    image,
    gamma
)

gamma_1_rgb = cv2.cvtColor(
    gamma_1,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(gamma_1_rgb)
plt.title("Gamma Correction (gamma = 1.0)")
plt.axis("off")

plt.show()

# Gamma > 1: compresses darker values, making the image darker
gamma = 2.0

gamma_2 = gamma_correction(
    image,
    gamma
)

gamma_2_rgb = cv2.cvtColor(
    gamma_2,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(gamma_2_rgb)
plt.title("Gamma Correction (gamma = 2.0)")
plt.axis("off")

plt.show()

# Comparison of gamma corrections
fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 10)
)

axes[0, 0].imshow(image_rgb)
axes[0, 0].set_title("Original Image")
axes[0, 0].axis("off")

axes[0, 1].imshow(gamma_05_rgb)
axes[0, 1].set_title("Gamma = 0.5")
axes[0, 1].axis("off")

axes[1, 0].imshow(gamma_1_rgb)
axes[1, 0].set_title("Gamma = 1.0")
axes[1, 0].axis("off")

axes[1, 1].imshow(gamma_2_rgb)
axes[1, 1].set_title("Gamma = 2.0")
axes[1, 1].axis("off")

plt.tight_layout()
plt.show()

# Gamma transformation curves
r = np.linspace(
    0,
    1,
    256
)

gamma_values = [
    0.5,
    1.0,
    2.0
]

plt.figure(figsize=(8, 6))

for gamma in gamma_values:
    s = np.power(
        r,
        gamma
    )

    plt.plot(
        r,
        s,
        label=f"gamma = {gamma}"
    )

plt.xlabel("Input Intensity (r)")
plt.ylabel("Output Intensity (s)")
plt.title("Power-Law Transformation: s = c*r^gamma")

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.grid()
plt.legend()

plt.show()
