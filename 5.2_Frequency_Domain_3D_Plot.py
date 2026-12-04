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

# Compute 2D FFT, center it with fftshift, and take log-transformed magnitude
f_transform = np.fft.fft2(gray_image.astype(np.float32))
f_shift = np.fft.fftshift(f_transform)
magnitude_spectrum = np.log1p(np.abs(f_shift))

# Display 2D centered log-transformed magnitude spectrum
plt.figure(figsize=(6, 5))
plt.imshow(magnitude_spectrum, cmap="viridis")
plt.title("Centered Log-Transformed Magnitude Spectrum (2D)")
plt.colorbar(label="Log Magnitude")
plt.axis("off")
plt.tight_layout()
plt.show()

# Generate 3D surface plot of frequency distribution
rows, cols = magnitude_spectrum.shape

u = np.arange(-cols // 2, cols - cols // 2)
v = np.arange(-rows // 2, rows - rows // 2)
X, Y = np.meshgrid(u, v)

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X, Y, magnitude_spectrum,
    cmap="viridis",
    rcount=120,
    ccount=120,
    edgecolor="none",
    antialiased=True
)

ax.set_title("3D Surface Plot of Centered Log-Transformed Magnitude Spectrum")
ax.set_xlabel("Frequency X (u)")
ax.set_ylabel("Frequency Y (v)")
ax.set_zlabel("Log Magnitude")
fig.colorbar(surface, ax=ax, shrink=0.55, aspect=12, label="Log Magnitude")

plt.tight_layout()
plt.show()

# Verify the 3D surface data
print("Spectrum shape:", magnitude_spectrum.shape)
print("X grid shape:", X.shape, "| range:", int(X.min()), "to", int(X.max()))
print("Y grid shape:", Y.shape, "| range:", int(Y.min()), "to", int(Y.max()))
print(
    "Z (Log Magnitude) range:",
    f"{float(magnitude_spectrum.min()):.4f} to {float(magnitude_spectrum.max()):.4f}"
)
print(
    "DC component log magnitude (center):",
    f"{float(magnitude_spectrum[rows // 2, cols // 2]):.4f}"
)
