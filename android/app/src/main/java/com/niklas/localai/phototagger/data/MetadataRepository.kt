package com.niklas.localai.phototagger.data

import android.net.Uri
import android.util.Log
import com.niklas.localai.phototagger.data.model.PhotoMetadataEntry
import com.niklas.localai.phototagger.data.model.TaggingResult
import com.niklas.localai.phototagger.util.buildXmpXml
import com.niklas.localai.phototagger.util.isAlreadyTagged
import com.niklas.localai.phototagger.util.isAlreadyTaggedFromXml
import com.niklas.localai.phototagger.util.readDescriptionFromXml
import com.niklas.localai.phototagger.util.readTagsFromXml
import com.niklas.localai.phototagger.util.readXmpPacket
import com.niklas.localai.phototagger.util.writeXmpPacket
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter

private const val TAG = "MetadataRepository"

class MetadataRepository(
    private val mediaStoreRepository: MediaStoreRepository,
    private val cache: MetadataCache,
) {
    /**
     * Returns true if the photo at [uri] was tagged by this app.
     * Checks the cache first (using [dateModified] for staleness); falls back to reading the JPEG.
     */
    suspend fun isAlreadyTagged(uri: Uri, dateModified: Long = 0L): Boolean =
        withContext(Dispatchers.IO) {
            val cached = cache.get(uri.toString(), dateModified)
            if (cached != null) return@withContext cached.isTaggedByApp
            val bytes = mediaStoreRepository.openBytes(uri) ?: return@withContext false
            isAlreadyTagged(bytes)
        }

    suspend fun writeAllMetadata(
        uri: Uri,
        result: TaggingResult,
        model: String,
        appendTags: Boolean,
    ): Boolean = withContext(Dispatchers.IO) {
        val originalBytes = mediaStoreRepository.openBytes(uri)
        if (originalBytes == null) {
            Log.e(TAG, "Could not read bytes for $uri")
            return@withContext false
        }

        val existingXml = readXmpPacket(originalBytes)
        val dateIso = DateTimeFormatter.ISO_OFFSET_DATE_TIME
            .withZone(ZoneOffset.UTC)
            .format(Instant.now())

        val xmpXml = try {
            buildXmpXml(
                tags = result.tags,
                description = result.description,
                model = model,
                dateIso = dateIso,
                existingXml = existingXml,
                appendTags = appendTags,
            )
        } catch (e: Exception) {
            Log.e(TAG, "Failed to build XMP XML: $e")
            return@withContext false
        }

        val newBytes = try {
            writeXmpPacket(originalBytes, xmpXml)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to inject XMP into JPEG: $e")
            return@withContext false
        }

        val ok = mediaStoreRepository.writeBytes(uri, newBytes)
        if (!ok) {
            Log.e(TAG, "Failed to write bytes back for $uri")
            return@withContext false
        }

        // Query the post-write DATE_MODIFIED so the cache entry stays valid on next gallery open
        val freshDateModified = mediaStoreRepository.queryDateModified(uri)
            .takeIf { it > 0L } ?: (System.currentTimeMillis() / 1000L)

        val finalTags = readTagsFromXml(xmpXml)
        val finalDesc = readDescriptionFromXml(xmpXml)
        cache.put(
            PhotoMetadataEntry(
                uriString = uri.toString(),
                dateModified = freshDateModified,
                tags = finalTags,
                description = finalDesc,
                isTaggedByApp = true,
            )
        )

        true
    }

    /** Read tags and description from the XMP in the given JPEG file. */
    suspend fun readMetadata(uri: Uri): Pair<List<String>, String> = withContext(Dispatchers.IO) {
        val bytes = mediaStoreRepository.openBytes(uri) ?: return@withContext emptyList<String>() to ""
        val xmpXml = readXmpPacket(bytes) ?: return@withContext emptyList<String>() to ""
        readTagsFromXml(xmpXml) to readDescriptionFromXml(xmpXml)
    }
}
