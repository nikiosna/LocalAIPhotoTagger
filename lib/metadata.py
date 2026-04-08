"""
Image metadata reading and writing via exiftool.

Handles XMP Subject (tags), IPTC/XMP Caption, and tagging provenance
metadata (model name, tagging date).  All writes are performed through
exiftool so that XMP, IPTC and EXIF side-cars stay consistent.
"""

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from lib import __version__

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tag normalisation
# ---------------------------------------------------------------------------

def normalize_tags(tags: List[str]) -> List[str]:
    """Normalize tag capitalization – capitalize every word.

    Args:
        tags: Raw tag strings from the AI model.

    Returns:
        Cleaned list with each word capitalized and whitespace trimmed.
    """
    normalized: List[str] = []
    for tag in tags:
        tag = tag.strip()
        if tag:
            words = tag.split()
            normalized.append(" ".join(w.capitalize() for w in words))
    return normalized


# ---------------------------------------------------------------------------
# Reading helpers
# ---------------------------------------------------------------------------

CREATOR_TOOL_PREFIX = "LocalAIPhotoTagger"
CREATOR_TOOL = f"LocalAIPhotoTagger/{__version__}"


def is_already_tagged(image_path: Path) -> bool:
    """Return True if the image was already processed by this tool.

    Checks whether ``XMP-xmp:CreatorTool`` starts with
    ``"LocalAIPhotoTagger"``.

    Args:
        image_path: Path to the image file.

    Returns:
        True when the image carries this tool's provenance marker.
    """
    try:
        result = subprocess.run(
            ['exiftool', '-j', '-XMP-xmp:CreatorTool', str(image_path)],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(result.stdout)
        if data:
            creator = data[0].get('CreatorTool', '')
            return str(creator).startswith(CREATOR_TOOL_PREFIX)
        return False
    except Exception as e:
        logger.debug(f"Could not read CreatorTool from {image_path}: {e}")
        return False


def read_xmp_tags(image_path: Path) -> List[str]:
    """Read existing XMP Subject tags from an image via exiftool.

    Args:
        image_path: Path to the image file.

    Returns:
        List of tag strings (may be empty).
    """
    try:
        result = subprocess.run(
            ['exiftool', '-j', '-xmp:subject', str(image_path)],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(result.stdout)
        if data:
            subject = data[0].get('Subject', [])
            if isinstance(subject, list):
                return subject
            if isinstance(subject, str):
                return [t.strip() for t in subject.split(',') if t.strip()]
        return []
    except Exception as e:
        logger.debug(f"Could not read XMP tags from {image_path}: {e}")
        return []


# ---------------------------------------------------------------------------
# Writing helpers
# ---------------------------------------------------------------------------

def _run_exiftool(args: List[str], image_path: Path) -> bool:
    """Run an exiftool command and return success status.

    Args:
        args: List of exiftool arguments (without the binary name).
        image_path: Path to the target image (appended automatically).

    Returns:
        True if the command exited successfully.
    """
    cmd = ['exiftool', '-overwrite_original'] + args + [str(image_path)]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"exiftool failed for {image_path}: {e}")
        return False


def write_xmp_tags(
    image_path: Path,
    tags: List[str],
    append: bool = False,
) -> bool:
    """Write tags to the XMP Subject field.

    Args:
        image_path: Path to the image file.
        tags: List of tag strings to write.
        append: If True, merge with existing tags; otherwise replace.

    Returns:
        True on success.
    """
    if not tags:
        return False

    try:
        if append:
            existing = read_xmp_tags(image_path)
            all_tags = list(dict.fromkeys(existing + tags))
            logger.info(
                f"Appending {len(tags)} new tags to "
                f"{len(existing)} existing tags"
            )
        else:
            all_tags = tags
            logger.info(f"Replacing tags with {len(tags)} new tags")

        # Clear then re-add to ensure a clean state
        if not _run_exiftool(['-xmp:subject='], image_path):
            return False

        tag_args = [f'-xmp:subject+={t}' for t in all_tags]
        if not _run_exiftool(tag_args, image_path):
            return False

        logger.info(
            f"Wrote {len(all_tags)} XMP tags to {image_path.name}"
        )
        return True

    except Exception as e:
        logger.error(f"Error writing XMP tags to {image_path}: {e}")
        return False


def write_caption(image_path: Path, description: str) -> bool:
    """Write a caption / description to standard metadata fields.

    Writes to both IPTC Caption-Abstract and XMP-dc Description so
    that all common photo managers can read it.

    Args:
        image_path: Path to the image file.
        description: Caption text to write.

    Returns:
        True on success.
    """
    if not description:
        logger.debug(f"No caption to write for {image_path.name}")
        return True  # nothing to do is not an error

    args = [
        f'-IPTC:Caption-Abstract={description}',
        f'-XMP-dc:Description={description}',
    ]
    ok = _run_exiftool(args, image_path)
    if ok:
        logger.info(f"Wrote caption to {image_path.name}")
    return ok


def write_tagging_metadata(
    image_path: Path,
    model: str,
    tagging_date: Optional[datetime] = None,
) -> bool:
    """Write AI-tagging provenance metadata to the image.

    Stores the model identifier in ``XMP-xmp:CreatorTool`` and the
    tagging timestamp in ``XMP-xmp:MetadataDate``.

    Args:
        image_path: Path to the image file.
        model: AI model identifier (e.g. ``"google/gemma-3n-e4b"``).
        tagging_date: Timestamp of when tagging was performed.
            Defaults to the current UTC time.

    Returns:
        True on success.
    """
    if tagging_date is None:
        tagging_date = datetime.now(timezone.utc)

    creator_tool = f"{CREATOR_TOOL} ({model})"
    date_str = tagging_date.strftime("%Y:%m:%d %H:%M:%S%z")

    args = [
        f'-XMP-xmp:CreatorTool={creator_tool}',
        f'-XMP-xmp:MetadataDate={date_str}',
    ]
    ok = _run_exiftool(args, image_path)
    if ok:
        logger.info(
            f"Wrote tagging metadata to {image_path.name} "
            f"(model={model})"
        )
    return ok


def write_all_metadata(
    image_path: Path,
    tags: List[str],
    description: str,
    model: str,
    append_tags: bool = False,
    tagging_date: Optional[datetime] = None,
) -> bool:
    """Convenience wrapper that writes tags, caption and provenance in one go.

    Args:
        image_path: Path to the image file.
        tags: List of keyword tags.
        description: Caption / description text.
        model: AI model identifier used for tagging.
        append_tags: Merge with existing tags instead of replacing.
        tagging_date: Override the tagging timestamp (default: now UTC).

    Returns:
        True if all writes succeeded.
    """
    ok = True

    if not write_xmp_tags(image_path, tags, append=append_tags):
        logger.warning(f"Failed to write XMP tags for {image_path.name}")
        ok = False

    if not write_caption(image_path, description):
        logger.warning(f"Failed to write caption for {image_path.name}")
        ok = False

    if not write_tagging_metadata(image_path, model, tagging_date):
        logger.warning(
            f"Failed to write tagging metadata for {image_path.name}"
        )
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_xmp_tags(image_path: Path, expected_tags: List[str]) -> bool:
    """Verify that XMP Subject tags match the expected set.

    Args:
        image_path: Path to the image file.
        expected_tags: Tags that should be present.

    Returns:
        True if the stored tags match the expected tags exactly.
    """
    try:
        stored = set(read_xmp_tags(image_path))
        expected = set(expected_tags)
        if stored != expected:
            logger.warning(
                f"XMP tag verification failed for {image_path.name}. "
                f"Expected: {expected_tags}, Found: {list(stored)}"
            )
            return False
        logger.debug(f"XMP tag verification OK for {image_path.name}")
        return True
    except Exception as e:
        logger.error(
            f"Error verifying XMP tags for {image_path.name}: {e}"
        )
        return False
