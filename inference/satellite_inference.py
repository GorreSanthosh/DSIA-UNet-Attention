import os
import glob

import cv2
import numpy as np
import rasterio
import os
import glob

import cv2
import numpy as np
import rasterio


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = os.path.join(
    "data",
    "temporal",
    "singur",
    "2025-10-12"
)

OUTPUT_DIR = os.path.join(
    "outputs",
    "satellite",
    "singur",
    "2025-10-12"
)


# ============================================================
# FIND BAND FILE
# ============================================================

def find_band(band_name):
    pattern = os.path.join(DATA_DIR, f"*{band_name}*Raw*.tiff")
    matches = glob.glob(pattern)

    if not matches:
        raise FileNotFoundError(
            f"Could not find {band_name} inside {DATA_DIR}"
        )

    return matches[0]


# ============================================================
# LOAD GEOTIFF BAND
# ============================================================

def load_band(path):
    with rasterio.open(path) as src:
        array = src.read(1)

        metadata = {
            "width": src.width,
            "height": src.height,
            "crs": src.crs,
            "transform": src.transform,
            "bounds": src.bounds,
            "dtype": src.dtypes[0],
        }

    return array, metadata


# ============================================================
# ROBUST NORMALIZATION
# ============================================================

def normalize_band(array, low_percentile=2, high_percentile=98):
    """
    Convert a uint16 Sentinel band into an 8-bit image suitable
    for RGB visualization / the existing RGB segmentation model.

    Percentile stretching prevents extreme values from dominating
    the normalization.
    """

    array = array.astype(np.float32)

    valid = array[np.isfinite(array)]

    if valid.size == 0:
        raise ValueError("Band contains no valid pixels.")

    low = np.percentile(valid, low_percentile)
    high = np.percentile(valid, high_percentile)

    if high <= low:
        raise ValueError("Invalid percentile range.")

    stretched = np.clip(array, low, high)

    stretched = (stretched - low) / (high - low)

    stretched = stretched * 255.0

    return stretched.astype(np.uint8)


# ============================================================
# CHECK ALIGNMENT
# ============================================================

def validate_alignment(metadata_list):
    reference = metadata_list[0]

    for current in metadata_list[1:]:

        if (
            current["width"] != reference["width"]
            or current["height"] != reference["height"]
            or current["crs"] != reference["crs"]
            or current["transform"] != reference["transform"]
        ):
            raise ValueError(
                "Satellite bands are not spatially aligned."
            )

    print("All satellite bands are spatially aligned.")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SENTINEL-2 SATELLITE LOADER")
    print("=" * 60)

    # --------------------------------------------------------
    # Locate bands
    # --------------------------------------------------------

    b02_path = find_band("B02")
    b03_path = find_band("B03")
    b04_path = find_band("B04")
    b08_path = find_band("B08")

    print("\nBands located:")
    print("B02:", b02_path)
    print("B03:", b03_path)
    print("B04:", b04_path)
    print("B08:", b08_path)

    # --------------------------------------------------------
    # Load bands
    # --------------------------------------------------------

    b02, meta02 = load_band(b02_path)
    b03, meta03 = load_band(b03_path)
    b04, meta04 = load_band(b04_path)
    b08, meta08 = load_band(b08_path)

    validate_alignment(
        [meta02, meta03, meta04, meta08]
    )

    # --------------------------------------------------------
    # Print geospatial information
    # --------------------------------------------------------

    print("\nSatellite metadata:")
    print("Size       :", meta04["width"], "x", meta04["height"])
    print("CRS        :", meta04["crs"])
    print("Transform  :", meta04["transform"])
    print("Bounds     :", meta04["bounds"])
    print("Data type  :", meta04["dtype"])

    # --------------------------------------------------------
    # Normalize RGB bands
    # --------------------------------------------------------

    print("\nNormalizing Sentinel-2 reflectance...")

    red = normalize_band(b04)
    green = normalize_band(b03)
    blue = normalize_band(b02)

    # RGB array
    rgb = np.dstack((red, green, blue))

    print("RGB shape :", rgb.shape)
    print("RGB dtype :", rgb.dtype)

    # --------------------------------------------------------
    # Save preview
    # --------------------------------------------------------

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    preview_path = os.path.join(
        OUTPUT_DIR,
        "singur_rgb_preview.png"
    )

    # OpenCV expects BGR
    cv2.imwrite(
        preview_path,
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    )

    print("\nPreview saved:")
    print(preview_path)

    # --------------------------------------------------------
    # Keep NIR ready for future NDWI
    # --------------------------------------------------------

    print("\nB08 NIR loaded successfully.")
    print("NIR shape :", b08.shape)

    print("\n" + "=" * 60)
    print("SATELLITE DATA PREPARATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()