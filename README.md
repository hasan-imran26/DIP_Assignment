# Digital Image Processing Assignment

Coursework project containing one python file per assignment.

## Files

| File | What it does |
|------|---------------|
| `1.1_Color_Model_Conversion.py` | Converts an image between color models (BGR/RGB/HSV/etc.) and displays the results. |
| `1.2_Affine_Transformation.py` | Applies affine transformations: translation, rotation, scaling, shearing, and a general affine transform. |
| `1.3_Spatial_Interpolation.py` | Demonstrates image resizing/interpolation methods (nearest, bilinear, bicubic, etc.). |
| `2.1_Linear_Transformations.py` | Applies linear intensity transformations for brightness and contrast changes. |
| `2.2_Gamma_Correction.py` | Applies power-law (gamma) correction with different gamma values. |
| `2.3_Image_Thresholding_and_Segmentation.py` | Performs thresholding/segmentation on an image. |
| `2.4_Bit-Plane_Slicing.py` | Extracts and displays bit planes from a grayscale image. |
| `3.1_Global_Enhancement_Histogram_Generation.py` | Generates and displays image histograms for global enhancement. |
| `3.2_Normalised_Histogram_PDF.py` | Computes normalized histograms / probability density functions (PDF). |
| `3.3_Histogram_Equalization_CDF.py` | Shows histogram equalization using the cumulative distribution function (CDF). |
| `3.4_Histogram_Equalization.py` | Applies histogram equalization and compares results. |
| `4.1_Spatial_Filtering_Correlation.py` | Applies spatial filtering/correlation with kernels. |
| `4.2_High_Pass_Filtering_Unsharp_Masking.py` | Performs high-pass filtering and unsharp masking for sharpening. |
| `5.1_Spatial_to_Frequency_Domain.py` | Computes FFT, shows the log magnitude spectrum, and saves the spectrum image to `outputs/`. |
| `5.2_Frequency_Domain_3D_Plot.py` | Visualizes frequency-domain magnitude as a 3D plot. |
| `5.3_Magnitude_and_Phase_Swapping.py` | Swaps magnitude and phase between two images and reconstructs them using inverse FFT. |
| `6.1_Add_Common_Noises.py` | Adds Gaussian and salt-and-pepper noise to a grayscale image. |
| `6.2_Noise_Reduction_Filters.py` | Applies arithmetic mean, geometric mean, and median filters to noisy images and compares PSNR. |
| `6.3_Inverse_Filtering.py` | Simulates blur/degradation and demonstrates inverse filtering with and without noise. |

## Project Structure

```text
.
|-- *.py                 # Assignment scripts
|-- images/              # Input images
|-- outputs/             # Generated output files (created when needed)
|-- requirements.txt     # Python dependencies
`-- README.md
```

## Setup

### 1. Create a virtual environment

From the project root:

```bash
python -m venv .venv
```

If your system uses `python3` instead of `python`:

```bash
python3 -m venv .venv
```

### 2. Activate the virtual environment

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux (Fish shell)**

```fish
source .venv/bin/activate.fish
```

### 3. Install dependencies

With the virtual environment activated:

```bash
pip install -r requirements.txt
```

### 4. Deactivate the virtual environment

When you're done:

```bash
deactivate
```

## Running Scripts

Run scripts from the project root:

```bash
python <script_name>.py
```

Examples:

```bash
python 1.2_Affine_Transformation.py
python 5.1_Spatial_to_Frequency_Domain.py
python 6.2_Noise_Reduction_Filters.py
```

If your system uses `python3`, replace `python` with `python3`.
