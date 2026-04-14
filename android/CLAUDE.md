# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the Android companion app for LocalAIPhotoTagger — it scans the device photo library, sends images to a local OpenAI-compatible vision-language model API (e.g. LM Studio), and writes AI-generated tags and descriptions directly into the image files as XMP metadata (compatible with Aves Gallery, Lightroom, digiKam).

## Build Commands

Run from the `/android` directory:

```bash
./gradlew assembleDebug          # Build debug APK
./gradlew installDebug           # Build and install on connected device
./gradlew assembleRelease        # Build release APK (ProGuard enabled)
./gradlew lint                   # Run Android Lint
./gradlew connectedAndroidTest   # Run instrumentation tests (requires device)
./gradlew clean                  # Clean build artifacts
```

Build config: AGP 8.9.2, Kotlin 2.0.0, compileSdk/targetSdk 34, minSdk 26, Java 17.

## Architecture

**Single-activity MVVM with Compose.** `MainActivity` is the sole activity; it initializes all repositories and passes them into the Compose navigation graph.

### Layers

- **UI** — Compose screens + ViewModels in `ui/{gallery,tagging,detail,settings}/`; the gallery has three tabs (All Photos, Folders, Tags) with drill-down into `FolderDetailScreen` and `TagDetailScreen`
- **Repositories** (`data/`) — one per data source, injected manually via `MainActivity`
  - `MediaStoreRepository` — reads photo list and writes XMP back to files via MediaStore
  - `AiApiRepository` — HTTP calls to the OpenAI-compatible vision API (OkHttp)
  - `MetadataRepository` — reads existing XMP tags/description from image files
  - `MetadataCache` (interface) / `JsonMetadataCache` (impl) — in-memory + JSON-persisted cache keyed by URI; invalidated when a file's `dateModified` changes
  - `SettingsRepository` — persists API URL (+ last-5 history), model name, prompt, and toggle preferences via DataStore
- **Models** (`data/model/`) — `Photo`, `TaggingResult`, `AppSettings`, `PhotoMetadataEntry`, `FolderGroup`, `TagGroup`
- **Utilities** (`util/XmpUtils.kt`) — binary JPEG parsing to extract/inject the XMP APP1 segment, and XMP XML building/reading

### Navigation (6 screens)

`Gallery` (start) → `Tagging` (batch job with live progress) / `PhotoDetail` / `FolderDetail` / `TagDetail` / `Settings`

The `Tagging` route accepts an optional `?bucket=` query param — used by the "Tag Folder" FAB in `FolderDetailScreen` to scope the job to a single folder. The "Tag All" FAB in `GalleryScreen` is only shown on the All tab.

### Key data flow for batch tagging

1. `GalleryViewModel` loads photos from `MediaStoreRepository`
2. User triggers "Tag All" → navigates to `TaggingScreen`
3. `TaggingViewModel` iterates photos: reads existing XMP (`MetadataRepository`), sends image + configured prompt to AI (`AiApiRepository`), writes updated XMP back (`MediaStoreRepository` + `XmpUtils`)
4. UI shows per-photo progress (success / skip / fail counts)

### XMP handling

`XmpUtils.kt` handles the full JPEG binary format: finding the APP1 marker, extracting/replacing the XMP packet, building XMP XML with `dc:subject` (tags), `dc:description`, `xmp:CreatorTool` (`LocalAIPhotoTagger <model>`), and `xmp:MetadataDate`. This is the most complex file in the project.

### Permissions

- Read photos: `READ_MEDIA_IMAGES` (API 33+) or `READ_EXTERNAL_STORAGE` (API <33)
- Write photos: `MediaStore.createWriteRequest` system dialog (API 30+)
