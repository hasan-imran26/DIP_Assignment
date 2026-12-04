import cv2
import numpy as np
import matplotlib.pyplot as plt

# Path to input image
image_path = "images/sample.jpg"

# Read the grayscale image
gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if gray_image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

plt.figure(figsize=(6, 5))
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")
plt.tight_layout()
plt.show()


# Define configurable noise functions
def add_gaussian_noise(image, mean=0.0, variance=400.0, seed=42):
    """Add Gaussian noise with configurable mean and variance."""
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(variance)
    noise = rng.normal(mean, sigma, image.shape)
    noisy = np.clip(image.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def add_salt_and_pepper_noise(image, density=0.05, seed=42):
    """Add salt and pepper noise with configurable noise density/probability."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    rand_map = rng.random(image.shape)

    # Half of the noisy pixels become salt (255), half become pepper (0)
    noisy[rand_map < (density / 2.0)] = 255
    noisy[(rand_map >= (density / 2.0)) & (rand_map < density)] = 0
    return noisy


# Generate and display noisy images
gaussian_mean = 0.0
gaussian_variance = 400.0
sp_density = 0.05

gaussian_noisy = add_gaussian_noise(
    gray_image, mean=gaussian_mean, variance=gaussian_variance
)
sp_noisy = add_salt_and_pepper_noise(
    gray_image, density=sp_density
)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gaussian_noisy, cmap="gray")
plt.title(f"Gaussian Noise (mean={gaussian_mean}, var={gaussian_variance})")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(sp_noisy, cmap="gray")
plt.title(f"Salt & Pepper Noise (density={sp_density})")
plt.axis("off")

plt.tight_layout()
plt.show()

# Verify the noisy images
print("Original image shape:", gray_image.shape)
print(
    "Gaussian noisy mean intensity:", f"{np.mean(gaussian_noisy):.2f}",
    "| std:", f"{np.std(gaussian_noisy):.2f}"
)
print(
    "Salt & Pepper noisy mean intensity:", f"{np.mean(sp_noisy):.2f}",
    "| std:", f"{np.std(sp_noisy):.2f}"
)
print(
    "Fraction of pixels altered in Salt & Pepper:",
    f"{np.mean(sp_noisy != gray_image):.4f}"
)
