> **Disclaimer:** Just another AI slop project, mainly created for personal use. Manage your expectations accordingly.

# LocalAI Photo Tagger — Android

Android companion app for LocalAIPhotoTagger. It scans your device photo library, sends images to a local OpenAI-compatible vision-language model (e.g. [LM Studio](https://lmstudio.ai/)), and writes the AI-generated tags and description directly into each JPEG as XMP metadata — readable by Aves Gallery, Lightroom, digiKam, and any other XMP-aware tool.

## Requirements

- Android 8.0+ (API 26)
- A running OpenAI-compatible vision API on your local network (LM Studio, Ollama, etc.)

## Setup

1. Install the APK (build instructions below) or sideload a release build.
2. Grant photo read/write permissions when prompted.
3. Open **Settings** and enter:
   - **API URL** — base URL of your local model server, e.g. `http://192.168.1.x:1234`
   - **Model** — model identifier as your server expects it, e.g. `google/gemma-4`
   - **Skip already-tagged photos** — skip photos that already have `dc:subject` tags
   - **Append tags** — add new tags alongside existing ones instead of replacing them
4. Tap **Tag All** from the gallery to start a batch run.

## Features

- **Gallery** with three tabs: All Photos, Folders (by album/bucket), Tags (browsable by XMP tag)
- **Batch tagging** with live per-photo progress (success / skip / fail counts)
- **Per-photo detail** — view and re-tag individual photos
- **Metadata cache** — skips re-reading XMP from disk when files haven't changed
- **XMP written in-place** — tags stored as `dc:subject`, description as `dc:description`; creator tool recorded as `xmp:CreatorTool`

## Building

Run from this directory:

```bash
./gradlew assembleDebug          # Build debug APK
./gradlew installDebug           # Build and install on a connected device/emulator
./gradlew assembleRelease        # Build release APK (ProGuard enabled)
./gradlew lint                   # Run Android Lint
./gradlew connectedAndroidTest   # Run instrumentation tests (requires connected device)
./gradlew clean                  # Clean build artifacts
```

Build config: AGP 8.9.2, Kotlin 2.0.0, compileSdk/targetSdk 34, minSdk 26, Java 17.

## Architecture

Single-activity MVVM with Jetpack Compose. `MainActivity` initialises all repositories and hands them to the Compose navigation graph.

```
ui/
  gallery/        GalleryScreen (3 tabs) + FolderDetailScreen + TagDetailScreen
  tagging/        TaggingScreen — batch job with live progress
  detail/         PhotoDetailScreen — single photo view + re-tag
  settings/       SettingsScreen
  nav/            AppNavGraph (sealed Screen routes)
data/
  MediaStoreRepository   reads photo list, writes XMP back via MediaStore
  AiApiRepository        OkHttp calls to the OpenAI-compatible vision API
  MetadataRepository     reads existing XMP from image files
  JsonMetadataCache      in-memory + JSON-persisted cache; invalidated on dateModified change
  SettingsRepository     DataStore-backed settings (API URL, model, toggles)
  model/                 Photo, TaggingResult, PhotoMetadataEntry, FolderGroup, TagGroup
util/
  XmpUtils.kt    JPEG binary parser — extracts/injects the XMP APP1 segment
```

### XMP handling

`XmpUtils.kt` is the most complex file in the project. It locates the APP1 marker in raw JPEG bytes, extracts or replaces the XMP packet, and builds/parses XMP XML with `dc:subject` (tags), `dc:description`, `xmp:CreatorTool` (`LocalAIPhotoTagger <model>`), and `xmp:MetadataDate`.

## Permissions

| Permission | Used for |
|---|---|
| `READ_MEDIA_IMAGES` (API 33+) / `READ_EXTERNAL_STORAGE` (API ≤32) | Reading the photo library |
| `WRITE_EXTERNAL_STORAGE` (API ≤28) | Writing XMP on older devices |
| `INTERNET` | HTTP calls to the local model API |
| `MediaStore.createWriteRequest` | System write-permission dialog (API 30+) |
