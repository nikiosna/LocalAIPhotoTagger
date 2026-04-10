# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A set of Python scripts that automate tagging a local photo library using a local vision-language model. Images are sent to a local OpenAI-compatible API (e.g. LM Studio), and the returned tags and description are written directly into the image files as XMP/IPTC metadata.

Active development has moved to the Android app in `android/`. The Python scripts are kept for desktop/server use and remain functional.

## Running the Scripts

```bash
# Tag all images in a directory
python image_tagger.py /path/to/photos

# Append new tags instead of replacing
python image_tagger.py /path/to/photos --append-tags

# Use a specific model / API URL
python image_tagger.py /path/to/photos --model google/gemma-3-4b --api-url http://localhost:1234

# Deduplicate tags across the library (dry run first)
python tag_deduplicator.py /path/to/photos --dry-run
python tag_deduplicator.py /path/to/photos
```

## Dependencies

```bash
pip install requests numpy scikit-learn
```

`exiftool` must be installed and on `PATH` — used for all XMP/IPTC read/write operations.

## Project Structure

```
image_tagger.py        # Main entry point — scans dir, calls AI, writes metadata
tag_deduplicator.py    # Standalone script — clusters similar tags and deduplicates
lib/
  ai_client.py         # OpenAI-compatible API calls and response parsing
  image_utils.py       # Image format detection, base64 encoding, directory scanning
  metadata.py          # XMP/IPTC read & write via exiftool subprocess
```

## Key Conventions

- All metadata is written via `exiftool` subprocess calls (no native XMP libraries).
- The AI client expects an OpenAI-compatible `/v1/chat/completions` endpoint with vision support.
- Tag deduplication uses text embeddings (via `/v1/embeddings`) and DBSCAN clustering — requires a separate embedding model running alongside the vision model.
- Metadata written: `XMP Subject` (tags), `IPTC Caption-Abstract` / `XMP-dc Description` (description), `XMP-xmp CreatorTool` (model name), `XMP-xmp MetadataDate` (timestamp).
