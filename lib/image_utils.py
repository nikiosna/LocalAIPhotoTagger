"""
Image utility functions for format detection, encoding, and file scanning.
"""

import base64
import logging
from pathlib import Path
from typing import List, Set

logger = logging.getLogger(__name__)

# EXIF-supported formats (subset of all supported formats)
EXIF_FORMATS: Set[str] = {'.jpg', '.jpeg', '.tiff', '.tif'}

# All supported image formats for processing
SUPPORTED_FORMATS: Set[str] = {
    '.jpg', '.jpeg', '.tiff', '.tif', '.png', '.bmp', '.webp'
}


def is_supported_image(file_path: Path) -> bool:
    """Check if the file is a supported image format.

    Args:
        file_path: Path to the file to check.

    Returns:
        True if the file extension is in the supported formats set.
    """
    return file_path.suffix.lower() in SUPPORTED_FORMATS


def supports_exif(file_path: Path) -> bool:
    """Check if the file format supports EXIF metadata.

    Args:
        file_path: Path to the file to check.

    Returns:
        True if the file extension supports EXIF (JPEG, TIFF).
    """
    return file_path.suffix.lower() in EXIF_FORMATS


def encode_image_to_base64(image_path: Path) -> str:
    """Encode an image file to a base64 string.

    Args:
        image_path: Path to the image file.

    Returns:
        Base64-encoded string of the image contents.

    Raises:
        IOError: If the file cannot be read.
    """
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        logger.error(f"Error encoding image {image_path}: {e}")
        raise


def scan_directory_for_images(input_dir: Path) -> List[Path]:
    """Recursively scan a directory for supported image files.

    Searches for all supported image extensions (case-insensitive)
    in the given directory and all subdirectories.

    Args:
        input_dir: Root directory to scan.

    Returns:
        Deduplicated, sorted list of image file paths found.
    """
    if not input_dir.exists() or not input_dir.is_dir():
        logger.error(f"Invalid input directory: {input_dir}")
        return []

    image_files: List[Path] = []
    for ext in SUPPORTED_FORMATS:
        image_files.extend(input_dir.rglob(f"*{ext}"))
        image_files.extend(input_dir.rglob(f"*{ext.upper()}"))

    # Deduplicate and keep only actual files, sorted for deterministic order
    image_files = sorted(set(p for p in image_files if p.is_file()))

    if not image_files:
        logger.warning(f"No supported image files found in {input_dir}")
    else:
        logger.info(f"Found {len(image_files)} supported images in {input_dir}")

    return image_files


def log_directory_summary(image_files: List[Path], root_dir: Path) -> None:
    """Log a summary of images grouped by their parent directory.

    Args:
        image_files: List of image file paths.
        root_dir: Root directory used for computing relative paths.
    """
    directories: dict[Path, int] = {}
    for img_file in image_files:
        parent = img_file.parent
        directories[parent] = directories.get(parent, 0) + 1

    logger.info(f"Processing images in {len(directories)} directories:")
    for directory in sorted(directories):
        rel_path = directory.relative_to(root_dir) if directory != root_dir else Path(".")
        logger.info(f"  {rel_path}: {directories[directory]} images")
