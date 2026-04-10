package com.niklas.localai.phototagger.data.model

import android.net.Uri

data class Photo(
    val id: Long,
    val contentUri: Uri,
    val displayName: String,
    val mimeType: String,
    val dateAdded: Long,
    val dateModified: Long = 0L,
    val bucketName: String = "Other",
)
