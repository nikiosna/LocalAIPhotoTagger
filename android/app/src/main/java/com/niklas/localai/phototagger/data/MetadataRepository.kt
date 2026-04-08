package com.niklas.localai.phototagger.data

import android.net.Uri
import android.util.Log
import com.niklas.localai.phototagger.data.model.TaggingResult
import com.niklas.localai.phototagger.util.buildXmpXml
import com.niklas.localai.phototagger.util.isAlreadyTagged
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
) {
    fun isAlreadyTagged(uri: Uri): Boolean {
        val bytes = mediaStoreRepository.openBytes(uri) ?: return false
        return isAlreadyTagged(bytes)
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
        }
        ok
    }
}
