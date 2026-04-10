package com.niklas.localai.phototagger.data.model

/**
 * One cached metadata record for a single photo.
 *
 * @param uriString      contentUri.toString() — the primary key
 * @param dateModified   MediaStore DATE_MODIFIED (seconds) at cache-write time; used to detect staleness
 * @param tags           dc:subject list from XMP, or empty if untagged/uncached
 * @param description    dc:description from XMP, or ""
 * @param isTaggedByApp  true when xmp:CreatorTool starts with CREATOR_TOOL_PREFIX
 */
data class PhotoMetadataEntry(
    val uriString: String,
    val dateModified: Long,
    val tags: List<String>,
    val description: String,
    val isTaggedByApp: Boolean,
)
