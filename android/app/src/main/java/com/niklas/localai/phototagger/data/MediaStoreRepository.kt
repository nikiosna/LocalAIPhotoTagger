package com.niklas.localai.phototagger.data

import android.app.PendingIntent
import android.content.ContentResolver
import android.content.ContentUris
import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import androidx.annotation.RequiresApi
import com.niklas.localai.phototagger.data.model.Photo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class MediaStoreRepository(private val context: Context) {

    suspend fun loadPhotos(): List<Photo> = withContext(Dispatchers.IO) {
        val photos = mutableListOf<Photo>()
        val collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL)
        } else {
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        }

        val projection = arrayOf(
            MediaStore.Images.Media._ID,
            MediaStore.Images.Media.DISPLAY_NAME,
            MediaStore.Images.Media.MIME_TYPE,
            MediaStore.Images.Media.DATE_ADDED,
            MediaStore.Images.Media.DATE_MODIFIED,
            MediaStore.Images.Media.BUCKET_DISPLAY_NAME,
        )

        val sortOrder = "${MediaStore.Images.Media.DATE_ADDED} DESC"

        context.contentResolver.query(
            collection,
            projection,
            null,
            null,
            sortOrder,
        )?.use { cursor ->
            val idCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
            val nameCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)
            val mimeCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.MIME_TYPE)
            val dateCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_ADDED)
            val modifiedCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_MODIFIED)
            val bucketCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.BUCKET_DISPLAY_NAME)

            while (cursor.moveToNext()) {
                val id = cursor.getLong(idCol)
                val uri = ContentUris.withAppendedId(collection, id)
                photos.add(
                    Photo(
                        id = id,
                        contentUri = uri,
                        displayName = cursor.getString(nameCol) ?: "unknown",
                        mimeType = cursor.getString(mimeCol) ?: "image/jpeg",
                        dateAdded = cursor.getLong(dateCol),
                        dateModified = cursor.getLong(modifiedCol),
                        bucketName = cursor.getString(bucketCol) ?: "Other",
                    )
                )
            }
        }

        photos
    }

    fun openBytes(uri: Uri): ByteArray? =
        try {
            context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
        } catch (e: Exception) {
            null
        }

    fun writeBytes(uri: Uri, bytes: ByteArray): Boolean =
        try {
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) "wt" else "w"
            context.contentResolver.openOutputStream(uri, mode)?.use { out ->
                out.write(bytes)
            }
            true
        } catch (e: Exception) {
            false
        }

    /**
     * Create a system write-permission request for the given URIs (API 30+).
     * The returned PendingIntent should be launched via StartIntentSenderForResult.
     * On API < 30, WRITE_EXTERNAL_STORAGE covers writes, so this returns null.
     */
    fun createWriteRequest(uris: List<Uri>): PendingIntent? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        return MediaStore.createWriteRequest(contentResolver, uris)
    }

    /**
     * Query the DATE_MODIFIED value for a single URI from MediaStore.
     * Returns 0 if the query fails or the URI is not found.
     */
    fun queryDateModified(uri: Uri): Long =
        try {
            context.contentResolver.query(
                uri,
                arrayOf(MediaStore.Images.Media.DATE_MODIFIED),
                null, null, null,
            )?.use { cursor ->
                if (cursor.moveToFirst()) cursor.getLong(0) else 0L
            } ?: 0L
        } catch (e: Exception) {
            0L
        }

    val contentResolver: ContentResolver get() = context.contentResolver
}
