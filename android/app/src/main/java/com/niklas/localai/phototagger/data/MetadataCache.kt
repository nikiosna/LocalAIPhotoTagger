package com.niklas.localai.phototagger.data

import com.niklas.localai.phototagger.data.model.PhotoMetadataEntry

/**
 * Contract for the photo metadata cache. All callers depend on this interface so the
 * backing implementation (currently JSON, future SQLite/Room) can be swapped in
 * MainActivity without touching any other file.
 */
interface MetadataCache {
    /**
     * Load the entire cache into memory from persistent storage.
     * Safe to call multiple times; implementations should skip if already loaded.
     */
    suspend fun warmUp()

    /**
     * Return the cached entry for [uriString] if it is fresh (i.e. its stored
     * [PhotoMetadataEntry.dateModified] matches [currentDateModified]), or null if the
     * entry is absent or stale.
     */
    suspend fun get(uriString: String, currentDateModified: Long): PhotoMetadataEntry?

    /** Write or overwrite a cache entry and persist the change. */
    suspend fun put(entry: PhotoMetadataEntry)

    /**
     * Remove entries whose keys are not present in [liveUriStrings].
     * Call after each loadPhotos() to keep the cache bounded.
     */
    suspend fun evictStale(liveUriStrings: Set<String>)
}
