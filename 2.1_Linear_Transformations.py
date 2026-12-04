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
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Image shape:", image_rgb.shape)
print("Image data type:", image_rgb.dtype)

# Display original image
plt.figure(figsize=(7, 5))

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.show()

# Increase brightness
a = 1.0
b = 50

bright_image = a * image.astype(np.float32) + b
bright_image = np.clip(
    bright_image,
    0,
    255
).astype(np.uint8)

bright_rgb = cv2.cvtColor(
    bright_image,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(bright_rgb)
plt.title("Increased Brightness")
plt.axis("off")

plt.show()

# Decrease brightness
a = 1.0
b = -50

dark_image = a * image.astype(np.float32) + b
dark_image = np.clip(
    dark_image,
    0,
    255
).astype(np.uint8)

dark_rgb = cv2.cvtColor(
    dark_image,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(dark_rgb)
plt.title("Decreased Brightness")
plt.axis("off")

plt.show()

# Increase contrast
a = 1.5
b = 0

high_contrast_image = a * image.astype(np.float32) + b
high_contrast_image = np.clip(
    high_contrast_image,
    0,
    255
).astype(np.uint8)

high_contrast_rgb = cv2.cvtColor(
    high_contrast_image,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(high_contrast_rgb)
plt.title("Increased Contrast")
plt.axis("off")

plt.show()

# Decrease contrast
a = 0.5
b = 0

low_contrast_image = a * image.astype(np.float32) + b
low_contrast_image = np.clip(
    low_contrast_image,
    0,
    255
).astype(np.uint8)

low_contrast_rgb = cv2.cvtColor(
    low_contrast_image,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(low_contrast_rgb)
plt.title("Decreased Contrast")
plt.axis("off")

plt.show()

# Combined brightness and contrast transformation
a = 1.5
b = 30

transformed_image = a * image.astype(np.float32) + b
transformed_image = np.clip(
    transformed_image,
    0,
    255
).astype(np.uint8)

transformed_rgb = cv2.cvtColor(
    transformed_image,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(7, 5))

plt.imshow(transformed_rgb)
plt.title("Linear Transformation: s = a*r + b")
plt.axis("off")

plt.show()

# Display all results
fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 10)
)

axes[0, 0].imshow(image_rgb)
axes[0, 0].set_title("Original")
axes[0, 0].axis("off")

axes[0, 1].imshow(bright_rgb)
axes[0, 1].set_title("Increased Brightness")
axes[0, 1].axis("off")

axes[0, 2].imshow(dark_rgb)
axes[0, 2].set_title("Decreased Brightness")
axes[0, 2].axis("off")

axes[1, 0].imshow(high_contrast_rgb)
axes[1, 0].set_title("Increased Contrast")
axes[1, 0].axis("off")

axes[1, 1].imshow(low_contrast_rgb)
axes[1, 1].set_title("Decreased Contrast")
axes[1, 1].axis("off")

axes[1, 2].imshow(transformed_rgb)
axes[1, 2].set_title("Brightness + Contrast")
axes[1, 2].axis("off")

plt.tight_layout()
plt.show()

# Plot s = a*r + b
r = np.arange(256)

a = 1.5
b = 30

s = a * r + b
s = np.clip(s, 0, 255)

plt.figure(figsize=(7, 5))

plt.plot(r, s)

plt.xlabel("Input Intensity (r)")
plt.ylabel("Output Intensity (s)")
plt.title("Linear Intensity Transformation: s = a*r + b")

plt.xlim(0, 255)
plt.ylim(0, 255)

plt.grid()

plt.show()
