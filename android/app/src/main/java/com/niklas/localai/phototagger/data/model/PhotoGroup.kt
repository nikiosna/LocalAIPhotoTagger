package com.niklas.localai.phototagger.data.model

import android.net.Uri

/** A folder/bucket group shown in the Folders tab. */
data class FolderGroup(
    val bucketName: String,
    val photoCount: Int,
    val thumbnailUri: Uri,
)

/** An XMP dc:subject tag group shown in the Tags tab. */
data class TagGroup(
    val tag: String,
    val photoCount: Int,
    val thumbnailUri: Uri,
)
