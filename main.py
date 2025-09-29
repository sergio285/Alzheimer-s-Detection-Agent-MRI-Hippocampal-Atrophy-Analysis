# -*- coding: utf-8 -*-
"""
FastAPI application for Alzheimer's disease detection from MRI scans.

This application provides an API to upload a 3D MRI scan (in a .zip file
containing .hdr/.img pairs), processes a specific slice to segment the
hippocampus, calculates its area, and provides a preliminary diagnosis
based on a predefined area threshold. It also returns base64-encoded
images illustrating each step of the preprocessing pipeline.
"""

# --- 1. Imports ---
import base64
import io
import os
import shutil
import tempfile
import zipfile
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from scipy.ndimage import gaussian_filter
from skimage import exposure, filters, measure, morphology
from skimage.draw import polygon
from skimage.segmentation import active_contour


# --- 2. Pydantic Response Models ---

class AnalysisResult(BaseModel):
    """
    Defines the data structure for the API's analysis response.

    Attributes:
        hippocampus_pixel_area (float): The calculated area of the hippocampus in pixels.
        diagnosis (str): A text-based diagnosis based on the area.
        threshold (int): The area threshold used for the diagnosis.
        message (str): A status message for the operation.
        hippocampus_image_base64 (Optional[str]): A base64-encoded PNG of the
            final segmented hippocampus.
        processing_steps (Optional[Dict[str, str]]): A dictionary where keys are
            step names and values are base64-encoded PNGs of the image at that step.
    """
    hippocampus_pixel_area: float
    diagnosis: str
    threshold: int
    message: str
    hippocampus_image_base64: Optional[str] = None
    processing_steps: Optional[Dict[str, str]] = None


# --- 3. FastAPI Initialization ---
app = FastAPI(
    title="Alzheimer's Detection Agent",
    version="3.0",
    description="Analyzes MRI scans to detect signs of Alzheimer's and displays the preprocessing evolution."
)

# Mount a static directory to serve the frontend files (e.g., index.html).
app.mount("/static", StaticFiles(directory="static"), name="static")


# --- 4. Helper Functions ---

def numpy_to_base64(np_array: np.ndarray, title: str, cmap: str = 'gray') -> str:
    """
    Converts a NumPy array to a base64-encoded PNG image with a title.

    Args:
        np_array (np.ndarray): The input image data.
        title (str): The title to display on the image.
        cmap (str): The colormap to use for displaying the image.

    Returns:
        str: A base64-encoded string representing the PNG image.
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(np_array, cmap=cmap)
    ax.set_title(title, color='white', fontsize=12)
    ax.axis('off')
    fig.patch.set_facecolor('#2c3e50') # Dark theme background color

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1, facecolor=fig.get_facecolor())
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64


def convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Applies a 2D convolution to an image using a given kernel.

    This function manually implements the convolution operation with 'constant'
    edge padding. The output is clipped to the [0, 255] range.

    Args:
        image (np.ndarray): The input grayscale image as a NumPy array.
        kernel (np.ndarray): The convolution kernel (e.g., for blurring or sharpening).

    Returns:
        np.ndarray: The convolved image as a NumPy array of type uint8.
    """
    image = image.astype(np.float64)
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape
    pad_h, pad_w = kernel_height // 2, kernel_width // 2

    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output_image = np.zeros_like(image)

    for i in range(img_height):
        for j in range(img_width):
            region = padded_image[i:i + kernel_height, j:j + kernel_width]
            output_image[i, j] = np.sum(region * kernel)

    np.clip(output_image, 0, 255, out=output_image)
    return output_image.astype(np.uint8)


def manual_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    Performs histogram equalization on a grayscale image.

    This enhances contrast in the image by redistributing pixel intensities.

    Args:
        image (np.ndarray): The input 8-bit grayscale image.

    Returns:
        np.ndarray: The contrast-enhanced image.
    """
    if image.max() == image.min():
        return image # Avoid division by zero if the image is flat

    histogram, bins = np.histogram(image.flatten(), bins=256, range=[0, 256])
    cdf = histogram.cumsum()
    if cdf.max() == cdf.min():
        return image # Avoid division by zero if CDF is flat

    # Normalize the CDF to a 0-255 scale
    cdf_normalized = 255 * (cdf - cdf.min()) / (cdf.max() - cdf.min())

    # Linearly interpolate the new pixel values
    equalized_image = np.interp(image.flatten(), bins[:-1], cdf_normalized)
    return equalized_image.reshape(image.shape).astype(np.uint8)


def segment_hippocampus_initial(preprocessed_image: np.ndarray) -> np.ndarray:
    """
    Performs initial segmentation of the hippocampus using an active contour model.

    This function identifies a coarse region of interest (ROI) where the hippocampus
    is likely located and uses an active contour (snake) algorithm to outline it.

    Args:
        preprocessed_image (np.ndarray): The fully preprocessed image slice.

    Returns:
        np.ndarray: A boolean mask where True values indicate the segmented region.
    """
    # Normalize and smooth the image to aid edge detection
    norm_image = exposure.rescale_intensity(preprocessed_image, out_range=(0, 1.0))
    smoothed_image = gaussian_filter(norm_image, sigma=1.0)
    edges = filters.scharr(smoothed_image)

    # Thresholding to find bright regions, likely including the hippocampus
    hippo_threshold = np.percentile(smoothed_image, 90)
    thresholded_image = smoothed_image > hippo_threshold
    cleaned_image = morphology.remove_small_objects(thresholded_image, min_size=1000, connectivity=2)

    # Create an anatomical mask to focus on the central brain region
    height, width = preprocessed_image.shape
    anatomical_mask = np.zeros_like(cleaned_image)
    y_start, y_end = int(height * 0.3), int(height * 0.7)
    x_start, x_end = int(width * 0.2), int(width * 0.8)
    anatomical_mask[y_start:y_end, x_start:x_end] = cleaned_image[y_start:y_end, x_start:x_end]

    # Find the largest connected component in the masked region to initialize the snake
    labels = measure.label(anatomical_mask)
    regions = measure.regionprops(labels)

    if not regions:
        # Fallback initialization if no regions are found
        center_y, center_x, r = height / 2, width / 2, min(height, width) / 4
    else:
        # Initialize around the centroid of the largest region found
        central_region = max(regions, key=lambda r: r.area)
        center_y, center_x = central_region.centroid
        # Radius based on the region's bounding box
        r = max(15, (central_region.bbox[2] - central_region.bbox[0]) / 2.5)

    # Create the initial circular contour for the snake
    t = np.linspace(0, 2 * np.pi, 100)
    init_contour = np.array([center_y + r * np.sin(t), center_x + r * np.cos(t)]).T

    # Run the active contour model
    snake = active_contour(edges, init_contour, alpha=0.009, beta=5.0, gamma=0.001)

    # Create a boolean mask from the final snake contour
    snake_mask = np.zeros_like(preprocessed_image, dtype=bool)
    rr, cc = polygon(np.clip(snake[:, 0], 0, height - 1), np.clip(snake[:, 1], 0, width - 1))
    snake_mask[rr, cc] = True
    return snake_mask


# --- 5. Main Processing Pipeline ---
def run_complete_pipeline(image_3d: np.ndarray) -> (float, str, int, Optional[str], Dict[str, str]):
    """
    Executes the full image processing pipeline on a 3D MRI scan.

    The pipeline selects a specific slice, applies a series of preprocessing
    steps (normalization, quantization, equalization, smoothing, sharpening),
    segments the hippocampus region using an active contour model followed by
    Otsu's thresholding, and finally calculates the area of the segmented region.

    Args:
        image_3d (np.ndarray): The 3D MRI scan data as a NumPy array.

    Returns:
        A tuple containing:
        - float: The calculated area of the hippocampus in pixels.
        - str: The diagnostic message.
        - int: The area threshold used.
        - Optional[str]: A base64-encoded image of the final segmentation.
        - Dict[str, str]: A dictionary of base64-encoded images for each processing step.

    Raises:
        ValueError: If the selected image slice is black or if segmentation fails.
    """
    SLICE_NUMBER = 63  # Empirically chosen slice that often shows the hippocampus
    AREA_THRESHOLD = 3000  # Reference area in pixels for diagnosing potential atrophy
    processing_steps = {}

    # 1. Select and orient the slice
    img_slice = image_3d[SLICE_NUMBER, :, :].astype(np.float32)
    img_array = np.array(Image.fromarray(img_slice).rotate(180)) # Correct orientation
    processing_steps["1. Original Slice"] = numpy_to_base64(img_array, "1. Original Slice")

    if img_array.max() == 0:
        raise ValueError("Image slice is completely black.")
    
    # Normalize to 0-255 range for 8-bit processing
    img_norm_u8 = (255.0 * (img_array - img_array.min()) / (img_array.max() - img_array.min())).astype(np.uint8)

    # 2. Quantization: Reduce the number of intensity levels
    img_quantized = (img_norm_u8 // 15) * 15
    processing_steps["2. Quantization"] = numpy_to_base64(img_quantized, "2. Quantization")

    # 3. Histogram Equalization: Enhance contrast
    img_eq = manual_histogram_equalization(img_quantized)
    processing_steps["3. Equalization"] = numpy_to_base64(img_eq, "3. Equalization")

    # 4. Smoothing: Reduce noise with a mean filter
    mean_kernel = np.ones((3, 3), dtype=np.float64) / 9.0
    img_smoothed = convolve(img_eq, mean_kernel)
    processing_steps["4. Smoothing"] = numpy_to_base64(img_smoothed, "4. Smoothing")

    # 5. Sharpening: Enhance edges using a Laplacian filter (applied twice)
    laplacian_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
    img_sharpened = convolve(img_smoothed, laplacian_kernel)
    img_double_sharpened = convolve(img_sharpened, laplacian_kernel)
    processing_steps["5. Double Sharpening"] = numpy_to_base64(img_double_sharpened, "5. Double Sharpening")

    # 6. Initial Segmentation: Use active contour to find the approximate hippocampus ROI
    snake_mask = segment_hippocampus_initial(img_double_sharpened)
    processing_steps["6. Initial Segmentation"] = numpy_to_base64(
        snake_mask.astype(np.uint8) * 255, "6. Initial Seg. (Snake)", cmap='viridis'
    )

    # Extract the Region of Interest (ROI) based on the snake mask
    coords = np.argwhere(snake_mask)
    if coords.size < 20:
        raise ValueError("Initial segmentation failed (mask is too small).")

    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)
    roi = img_double_sharpened[min_y:max_y, min_x:max_x]
    if roi.size == 0:
        raise ValueError("Region of Interest (ROI) is empty.")

    # 7. Final Segmentation: Use Otsu's thresholding on the ROI
    # This method is highly effective for separating the bright hippocampus
    # from the darker surrounding tissue within the focused ROI.
    otsu_threshold = filters.threshold_otsu(roi)
    final_segmentation = roi > otsu_threshold
    
    processing_steps["7. Final Segmentation"] = numpy_to_base64(
        final_segmentation.astype(np.uint8) * 255, "7. Final Seg. (Otsu)", cmap='magma'
    )
    
    # --- Analysis and Result Generation ---
    labels = measure.label(final_segmentation)
    properties = measure.regionprops(labels)
    area = 0.0
    hippocampus_image_base64 = None

    if properties:
        # Assume the largest region in the ROI is the hippocampus
        main_region = max(properties, key=lambda x: x.area)
        area = main_region.area

        # Generate diagnosis based on the area vs. the threshold
        if area < AREA_THRESHOLD:
            diagnosis = (
                f"Potential Alzheimer's: The detected area ({area:.2f} px²) is below the "
                f"reference threshold ({AREA_THRESHOLD} px²). This may indicate atrophy. "
                "A detailed medical evaluation is recommended."
            )
        else:
            diagnosis = (
                f"Normal Size: The detected area ({area:.2f} px²) is within the normal "
                f"range compared to the threshold ({AREA_THRESHOLD} px²). No obvious "
                "signs of atrophy were observed."
            )
        
        # Create final result image with contour overlay
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(roi, cmap='gray')
        ax.contour(final_segmentation, colors='cyan', linewidths=2)
        ax.set_title(f"Segmented Hippocampus\nArea: {area:.2f} px²", color='white')
        ax.axis('off')
        fig.patch.set_facecolor('#2c3e50')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1, facecolor=fig.get_facecolor())
        buf.seek(0)
        hippocampus_image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
    else:
        diagnosis = "Could not identify the hippocampus region in the ROI for final analysis."

    return float(area), diagnosis, AREA_THRESHOLD, hippocampus_image_base64, processing_steps


# --- 6. API Endpoints ---
@app.get("/", response_class=FileResponse, include_in_schema=False)
async def serve_frontend():
    """Serves the main frontend HTML file."""
    return FileResponse(os.path.join("static", "index.html"))


@app.post("/analyze/", response_model=AnalysisResult)
async def analyze_mri_image(file: UploadFile = File(...)):
    """
    Analyzes an uploaded MRI scan to detect signs of Alzheimer's.

    This endpoint accepts a .zip file containing an MRI scan in .hdr/.img format.
    It unzips the file, runs the image processing pipeline, and returns the
    analysis results, including the hippocampus area, a diagnosis, and images
    from each processing step.

    Args:
        file (UploadFile): The uploaded .zip file containing the MRI scan.

    Returns:
        AnalysisResult: A JSON object with the analysis results.

    Raises:
        HTTPException(400): If the uploaded file is not a .zip or if no .hdr
                            file is found within it.
        HTTPException(422): If a processing error occurs (e.g., blank image slice).
        HTTPException(500): For any other unexpected server errors.
    """
    if not file.filename.lower().endswith('.zip'):
        raise HTTPException(status_code=400, detail="Invalid format. Please upload a .zip file.")

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            zip_path = os.path.join(temp_dir, file.filename)
            with open(zip_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)

            # Find the .hdr file to read the image series
            hdr_files = [os.path.join(root, f) for root, _, files in os.walk(temp_dir)
                         for f in files if f.lower().endswith('.hdr')]
            if not hdr_files:
                raise HTTPException(status_code=400, detail="No .hdr file found in the .zip archive.")
            
            # Read the 3D image using SimpleITK and convert to NumPy array
            sitk_image = sitk.ReadImage(hdr_files[0])
            image_3d_array = sitk.GetArrayFromImage(sitk_image)

            # Run the main processing pipeline
            area, diagnosis, threshold, final_image, steps = run_complete_pipeline(image_3d_array)

            return AnalysisResult(
                hippocampus_pixel_area=area,
                diagnosis=diagnosis,
                threshold=threshold,
                message="Analysis completed successfully.",
                hippocampus_image_base64=final_image,
                processing_steps=steps
            )
        except ValueError as ve:
            raise HTTPException(status_code=422, detail=f"Processing Error: {ve}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")


@app.get("/health")
async def health_check():
    """A simple health check endpoint to confirm the API is running."""
    return {"status": "ok"}