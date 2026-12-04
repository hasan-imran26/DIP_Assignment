import cv2
import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

# Path to input image
image_path = "images/sample.jpg"

# Read the grayscale image
gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if gray_image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Generate noisy versions
rng = np.random.default_rng(42)

# Gaussian noise (mean=0, variance=400 -> sigma=20)
gaussian_noise = rng.normal(0.0, 20.0, gray_image.shape)
gaussian_noisy = np.clip(
    gray_image.astype(np.float32) + gaussian_noise, 0, 255
).astype(np.uint8)

# Salt & Pepper noise (density=0.05)
density = 0.05
sp_noisy = gray_image.copy()
rand_map = rng.random(gray_image.shape)
sp_noisy[rand_map < (density / 2.0)] = 255
sp_noisy[(rand_map >= (density / 2.0)) & (rand_map < density)] = 0


# Define spatial noise reduction filters
def _extract_windows(image, kernel_size):
    pad = kernel_size // 2
    padded = np.pad(image.astype(np.float64), pad, mode="reflect")
    return sliding_window_view(padded, (kernel_size, kernel_size))


def arithmetic_mean_filter(image, kernel_size=3):
    """Apply an arithmetic mean filter with the given kernel size."""
    windows = _extract_windows(image, kernel_size)
    filtered = np.mean(windows, axis=(-2, -1))
    return np.clip(filtered, 0, 255).astype(np.uint8)


def geometric_mean_filter(image, kernel_size=3, epsilon=1e-6):
    """Apply a geometric mean filter, using epsilon to avoid log(0)."""
    windows = _extract_windows(image, kernel_size)
    safe_windows = np.maximum(windows, epsilon)
    filtered = np.exp(np.mean(np.log(safe_windows), axis=(-2, -1)))
    return np.clip(filtered, 0, 255).astype(np.uint8)


def median_filter(image, kernel_size=3):
    """Apply a median filter with the given kernel size."""
    windows = _extract_windows(image, kernel_size)
    filtered = np.median(windows, axis=(-2, -1))
    return np.clip(filtered, 0, 255).astype(np.uint8)


# Apply filters to both noisy images
kernel_size = 3

gauss_arith = arithmetic_mean_filter(gaussian_noisy, kernel_size)
gauss_geom = geometric_mean_filter(gaussian_noisy, kernel_size)
gauss_med = median_filter(gaussian_noisy, kernel_size)

sp_arith = arithmetic_mean_filter(sp_noisy, kernel_size)
sp_geom = geometric_mean_filter(sp_noisy, kernel_size)
sp_med = median_filter(sp_noisy, kernel_size)

# Display filter comparison grid
fig, axes = plt.subplots(2, 4, figsize=(18, 9))

row1 = [
    ("Gaussian Noisy", gaussian_noisy),
    (f"Arithmetic Mean ({kernel_size}x{kernel_size})", gauss_arith),
    (f"Geometric Mean ({kernel_size}x{kernel_size})", gauss_geom),
    (f"Median Filter ({kernel_size}x{kernel_size})", gauss_med),
]

row2 = [
    ("Salt & Pepper Noisy", sp_noisy),
    (f"Arithmetic Mean ({kernel_size}x{kernel_size})", sp_arith),
    (f"Geometric Mean ({kernel_size}x{kernel_size})", sp_geom),
    (f"Median Filter ({kernel_size}x{kernel_size})", sp_med),
]

for col, (title, img) in enumerate(row1):
    axes[0, col].imshow(img, cmap="gray")
    axes[0, col].set_title(title)
    axes[0, col].axis("off")

for col, (title, img) in enumerate(row2):
    axes[1, col].imshow(img, cmap="gray")
    axes[1, col].set_title(title)
    axes[1, col].axis("off")

plt.tight_layout()
plt.show()


# Verify filter performance (PSNR)
def compute_psnr(original, restored):
    mse = np.mean((original.astype(np.float64) - restored.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10((255.0 ** 2) / mse)


print(f"Kernel size: {kernel_size}x{kernel_size}")
print("\n--- Gaussian Noise PSNR (dB) ---")
print(f"Noisy:           {compute_psnr(gray_image, gaussian_noisy):.2f} dB")
print(f"Arithmetic Mean: {compute_psnr(gray_image, gauss_arith):.2f} dB")
print(f"Geometric Mean:  {compute_psnr(gray_image, gauss_geom):.2f} dB")
print(f"Median Filter:   {compute_psnr(gray_image, gauss_med):.2f} dB")

print("\n--- Salt & Pepper Noise PSNR (dB) ---")
print(f"Noisy:           {compute_psnr(gray_image, sp_noisy):.2f} dB")
print(f"Arithmetic Mean: {compute_psnr(gray_image, sp_arith):.2f} dB")
print(f"Geometric Mean:  {compute_psnr(gray_image, sp_geom):.2f} dB")
print(f"Median Filter:   {compute_psnr(gray_image, sp_med):.2f} dB")
