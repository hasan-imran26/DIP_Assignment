import cv2
import numpy as np
import matplotlib.pyplot as plt

# Paths to input images
image1_path = "images/sample.jpg"
image2_path = "images/sample_2.jpg"

# Read two grayscale images
img1_raw = cv2.imread(image1_path, cv2.IMREAD_GRAYSCALE)
img2_raw = cv2.imread(image2_path, cv2.IMREAD_GRAYSCALE)

if img1_raw is None:
    raise FileNotFoundError(f"Image not found: {image1_path}")
if img2_raw is None:
    raise FileNotFoundError(f"Image not found: {image2_path}")

# Resize Image 2 to match Image 1's dimensions
target_height, target_width = img1_raw.shape
image1 = img1_raw.copy()
image2 = cv2.resize(img2_raw, (target_width, target_height), interpolation=cv2.INTER_AREA)

print("Image 1 shape:", image1.shape)
print("Image 2 shape (resized):", image2.shape)

# Compute 2D FFT and extract magnitude and phase spectra
F1 = np.fft.fft2(image1.astype(np.float64))
F2 = np.fft.fft2(image2.astype(np.float64))

M1 = np.abs(F1)
M2 = np.abs(F2)

P1 = np.angle(F1)
P2 = np.angle(F2)

# Swap magnitude and phase components and reconstruct via IFFT
comb_A = M1 * np.exp(1j * P2)
comb_B = M2 * np.exp(1j * P1)

recon_A = np.real(np.fft.ifft2(comb_A))
recon_B = np.real(np.fft.ifft2(comb_B))

recon_A_display = np.clip(recon_A, 0, 255).astype(np.uint8)
recon_B_display = np.clip(recon_B, 0, 255).astype(np.uint8)

# Display original and reconstructed images side-by-side
plt.figure(figsize=(18, 5))

plt.subplot(1, 4, 1)
plt.imshow(image1, cmap="gray")
plt.title("Image 1 (Original)")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(image2, cmap="gray")
plt.title("Image 2 (Original)")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(recon_A_display, cmap="gray")
plt.title("Combination A: Mag 1 + Phase 2")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(recon_B_display, cmap="gray")
plt.title("Combination B: Mag 2 + Phase 1")
plt.axis("off")

plt.tight_layout()
plt.show()

# Verify the results
print("Image 1 shape:", image1.shape)
print("Image 2 shape:", image2.shape)
print(
    "Reconstructed A shape:", recon_A_display.shape,
    "| range:", int(recon_A_display.min()), "to", int(recon_A_display.max())
)
print(
    "Reconstructed B shape:", recon_B_display.shape,
    "| range:", int(recon_B_display.min()), "to", int(recon_B_display.max())
)
