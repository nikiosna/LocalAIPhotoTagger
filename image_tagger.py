#!/usr/bin/env python3
"""
Image Tagger – AI-powered photo keyword and caption writer.

Recursively scans a directory for images, sends each to a local
vision-language model, and writes the returned tags plus a short
description directly into the image metadata (XMP Subject, IPTC
Caption, and tagging provenance fields).

Requires:
    - A running OpenAI-compatible API server (e.g. LM Studio)
    - ``exiftool`` on PATH
    - Python packages: requests
"""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lib
from lib.ai_client import query_image
from lib.image_utils import (
    log_directory_summary,
    scan_directory_for_images,
)
from lib.metadata import (
    is_already_tagged,
    normalize_tags,
    verify_xmp_tags,
    write_all_metadata,
)

# ---------------------------------------------------------------------------
# Defaults – change these to match your local setup
# ---------------------------------------------------------------------------
DEFAULT_API_URL = "http://127.0.0.1:1234"
DEFAULT_MODEL = "google/gemma-4"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_image(
    image_path: Path,
    api_url: str,
    model: str,
    append_tags: bool,
) -> Tuple[bool, Optional[List[str]]]:
    """Analyse a single image and write metadata.

    Args:
        image_path: Path to the image file.
        api_url: Base URL of the AI API server.
        model: Model identifier for the vision-language model.
        append_tags: Merge new tags with existing ones.

    Returns:
        Tuple of (success, tags) where *tags* is ``None`` on failure.
    """
    logger.info(f"Processing: {image_path}")

    result = query_image(image_path, api_url=api_url, model=model)
    if result is None:
        logger.warning(f"Could not generate tags for {image_path.name}")
        return False, None

    tags = normalize_tags(result["tags"])
    description: str = result.get("description", "")

    logger.info(
        f"Generated {len(tags)} tags for {image_path.name}: "
        f"{', '.join(tags)}"
    )
    if description:
        logger.info(f"Description: {description}")

    ok = write_all_metadata(
        image_path,
        tags=tags,
        description=description,
        model=model,
        append_tags=append_tags,
        tagging_date=datetime.now(timezone.utc),
    )

    if ok and not verify_xmp_tags(image_path, tags):
        logger.warning(f"Tag verification failed for {image_path.name}")
        ok = False

    return ok, tags


def process_directory(
    input_dir: Path,
    api_url: str,
    model: str,
    append_tags: bool,
    skip_tagged: bool = False,
) -> Dict[str, int]:
    """Process every supported image in *input_dir* (recursively).

    Args:
        input_dir: Root directory to scan for images.
        api_url: Base URL of the AI API server.
        model: Model identifier for the vision-language model.
        append_tags: Merge new tags with existing ones.
        skip_tagged: Skip images that already carry this tool's provenance
            marker (``XMP-xmp:CreatorTool`` starting with
            ``"LocalAIPhotoTagger"``).

    Returns:
        Dict with keys ``total_files``, ``processed_successfully``,
        ``skipped``, and ``failed``.
    """
    image_files = scan_directory_for_images(input_dir)
    if not image_files:
        return {
            "total_files": 0,
            "processed_successfully": 0,
            "skipped": 0,
            "failed": 0,
        }

    log_directory_summary(image_files, input_dir)

    total = len(image_files)
    logger.info(f"Found {total} image(s) to process.")

    processed_successfully = 0
    skipped = 0
    failed = 0

    for idx, image_path in enumerate(image_files, start=1):
        logger.info(f"[{idx}/{total}] {image_path.name}")

        if skip_tagged and is_already_tagged(image_path):
            logger.info(f"Skipping (already tagged): {image_path.name}")
            skipped += 1
            continue

        try:
            success, _tags = process_image(
                image_path,
                api_url=api_url,
                model=model,
                append_tags=append_tags,
            )
            if success:
                processed_successfully += 1
            else:
                failed += 1
        except Exception as e:
            logger.error(f"Unexpected error processing {image_path}: {e}")
            failed += 1

    return {
        "total_files": total,
        "processed_successfully": processed_successfully,
        "skipped": skipped,
        "failed": failed,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    """Entry point for the image tagger CLI."""
    parser = argparse.ArgumentParser(
        prog="image_tagger",
        description=(
            "Tag images with AI-generated keywords and captions. "
            "Writes XMP Subject tags, IPTC/XMP captions, and tagging "
            "provenance metadata (model name, date) to each image."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {lib.__version__}",
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing images to tag (scanned recursively).",
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help=(
            "Base URL of the OpenAI-compatible API server "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Vision-language model identifier (default: %(default)s).",
    )
    parser.add_argument(
        "--continue",
        dest="skip_tagged",
        action="store_true",
        help=(
            "Skip images that were already tagged by this tool "
            "(detected via XMP-xmp:CreatorTool)."
        ),
    )
    parser.add_argument(
        "--append-tags",
        action="store_true",
        help=(
            "Append new tags to existing XMP Subject tags instead of "
            "replacing them."
        ),
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging output.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    input_path = Path(args.input_dir)
    if not input_path.is_dir():
        logger.error(f"Input path is not a valid directory: {input_path}")
        return 1

    try:
        results = process_directory(
            input_path,
            api_url=args.api_url,
            model=args.model,
            append_tags=args.append_tags,
            skip_tagged=args.skip_tagged,
        )

        print("\n=== Tagging Complete ===")
        print(f"Total files:            {results['total_files']}")
        print(f"Successfully processed: {results['processed_successfully']}")
        print(f"Skipped (already done): {results['skipped']}")
        print(f"Failed:                 {results['failed']}")

        if results["failed"] > 0:
            print("\nSome files failed. Check the log output for details.")

    except KeyboardInterrupt:
        logger.info("Processing interrupted by user.")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
