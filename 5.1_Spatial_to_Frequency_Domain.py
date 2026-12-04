import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Path to input image
image_path = "images/sample.jpg"

# Read image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.figure(figsize=(6, 5))
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")
plt.tight_layout()
plt.show()

# Compute 2D FFT and shift zero-frequency component to the center
f_transform = np.fft.fft2(gray_image.astype(np.float32))
f_shift = np.fft.fftshift(f_transform)

# Compute the log-transformed magnitude spectrum
magnitude_spectrum = np.log1p(np.abs(f_shift))

# Display spatial image and log-transformed magnitude spectrum
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Spatial Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(magnitude_spectrum, cmap="gray")
plt.title("Log-Transformed Magnitude Spectrum")
plt.axis("off")

plt.tight_layout()
plt.show()

# Save the log-transformed magnitude spectrum
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "5.1_magnitude_spectrum.png")

spec_min = np.min(magnitude_spectrum)
spec_max = np.max(magnitude_spectrum)
spectrum_uint8 = np.round(
    (magnitude_spectrum - spec_min) / (spec_max - spec_min) * 255.0
).astype(np.uint8)

saved = cv2.imwrite(output_path, spectrum_uint8)
if not saved:
    raise IOError(f"Failed to save magnitude spectrum to {output_path}")

print("Saved log-transformed magnitude spectrum to:", output_path)

# Verify the results
print("Spatial image shape:", gray_image.shape)
print("FFT output shape:", f_shift.shape)
print("FFT dtype:", f_shift.dtype)
print("Log magnitude spectrum min:", float(np.min(magnitude_spectrum)))
print("Log magnitude spectrum max:", float(np.max(magnitude_spectrum)))
print("Saved file exists:", os.path.exists(output_path))
