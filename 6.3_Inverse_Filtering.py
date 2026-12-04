import cv2
import numpy as np
import matplotlib.pyplot as plt

# Path to input image
image_path = "images/sample.jpg"

# Read the grayscale image
gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if gray_image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

F_spatial = gray_image.astype(np.float64)
rows, cols = F_spatial.shape

plt.figure(figsize=(6, 5))
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")
plt.tight_layout()
plt.show()

# Define degradation function H(u, v) and simulate blurred images
u = np.arange(cols) - cols // 2
v = np.arange(rows) - rows // 2
U, V = np.meshgrid(u, v)
D_sq = U ** 2 + V ** 2

D0 = 40.0  # Cutoff / blur severity parameter
H = np.exp(-D_sq / (2.0 * (D0 ** 2)))

# Transform original image to centered frequency domain
F = np.fft.fftshift(np.fft.fft2(F_spatial))

# Version 1: degraded without noise -> G(u, v) = H(u, v) * F(u, v)
G_noiseless = H * F
blurred_noiseless = np.real(np.fft.ifft2(np.fft.ifftshift(G_noiseless)))

# Version 2: add slight Gaussian noise to the blurred spatial image
rng = np.random.default_rng(42)
slight_noise = rng.normal(0.0, 2.0, gray_image.shape)
blurred_noisy = blurred_noiseless + slight_noise
G_noisy = np.fft.fftshift(np.fft.fft2(blurred_noisy))

# Apply direct inverse filtering
epsilon = 1e-6  # Small threshold to prevent division by zero
H_safe = np.where(np.abs(H) > epsilon, H, epsilon)

F_hat_noiseless = G_noiseless / H_safe
F_hat_noisy = G_noisy / H_safe

restored_noiseless = np.real(np.fft.ifft2(np.fft.ifftshift(F_hat_noiseless)))
restored_noisy = np.real(np.fft.ifft2(np.fft.ifftshift(F_hat_noisy)))

# Clip to valid [0, 255] uint8 range for display
blurred_display = np.clip(blurred_noiseless, 0, 255).astype(np.uint8)
restored_noiseless_display = np.clip(restored_noiseless, 0, 255).astype(np.uint8)
restored_noisy_display = np.clip(restored_noisy, 0, 255).astype(np.uint8)

# Display original, blurred, and inverse-filtered results
plt.figure(figsize=(18, 5))

plt.subplot(1, 4, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(blurred_display, cmap="gray")
plt.title("Blurred Image (H * F)")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(restored_noiseless_display, cmap="gray")
plt.title("Inverse Filtered (No Noise)")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(restored_noisy_display, cmap="gray")
plt.title("Inverse Filtered (With Noise)")
plt.axis("off")

plt.tight_layout()
plt.show()


# Verify the results
def compute_mse(img_a, img_b):
    return float(np.mean((img_a.astype(np.float64) - img_b.astype(np.float64)) ** 2))


print("Min value of H(u, v):", float(np.min(H)))
print("Max value of H(u, v):", float(np.max(H)))
print("MSE (Original vs Blurred):", f"{compute_mse(F_spatial, blurred_noiseless):.4f}")
print(
    "MSE (Original vs Inverse Filtered - No Noise):",
    f"{compute_mse(F_spatial, restored_noiseless):.4f}"
)
print(
    "MSE (Original vs Inverse Filtered - With Noise):",
    f"{compute_mse(F_spatial, restored_noisy):.4f}"
)
