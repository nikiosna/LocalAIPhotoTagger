package com.niklas.localai.phototagger.data

import android.content.Context
import android.util.Log
import com.niklas.localai.phototagger.data.model.PhotoMetadataEntry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

private const val TAG = "JsonMetadataCache"
private const val CACHE_FILE = "metadata_cache.json"

/**
 * JSON-backed implementation of [MetadataCache].
 *
 * Storage: [Context.filesDir]/metadata_cache.json — a flat JSON object mapping
 * contentUri strings to their metadata.
 *
 * To migrate to SQLite/Room later, implement [MetadataCache] in a new class and
 * replace `JsonMetadataCache(this)` with the new class in MainActivity.
 */
class JsonMetadataCache(private val context: Context) : MetadataCache {

    private val cache = mutableMapOf<String, PhotoMetadataEntry>()
    private var loaded = false

    private val cacheFile: File
        get() = File(context.filesDir, CACHE_FILE)

    override suspend fun warmUp() = withContext(Dispatchers.IO) {
        synchronized(cache) {
            if (loaded) return@withContext
            try {
                val entries = loadFromDisk()
                cache.putAll(entries)
            } catch (e: Exception) {
                Log.w(TAG, "Could not load cache from disk: $e")
            }
            loaded = true
        }
    }

    override suspend fun get(uriString: String, currentDateModified: Long): PhotoMetadataEntry? =
        withContext(Dispatchers.IO) {
            val entry = synchronized(cache) { cache[uriString] } ?: return@withContext null
            if (entry.dateModified != currentDateModified) return@withContext null
            entry
        }

    override suspend fun put(entry: PhotoMetadataEntry) = withContext(Dispatchers.IO) {
        val snapshot = synchronized(cache) {
            cache[entry.uriString] = entry
            cache.toMap()
        }
        saveToDisk(snapshot)
    }

    override suspend fun evictStale(liveUriStrings: Set<String>) = withContext(Dispatchers.IO) {
        val snapshot = synchronized(cache) {
            val stale = cache.keys.filter { it !in liveUriStrings }
            if (stale.isEmpty()) return@withContext
            stale.forEach { cache.remove(it) }
            cache.toMap()
        }
        saveToDisk(snapshot)
    }

    // --- disk I/O ---

    private fun loadFromDisk(): Map<String, PhotoMetadataEntry> {
        val file = cacheFile
        if (!file.exists()) return emptyMap()
        val text = file.readText()
        if (text.isBlank()) return emptyMap()
        val root = JSONObject(text)
        val result = mutableMapOf<String, PhotoMetadataEntry>()
        val keys = root.keys()
        while (keys.hasNext()) {
            val key = keys.next()
            try {
                result[key] = parseEntry(key, root.getJSONObject(key))
            } catch (e: Exception) {
                Log.w(TAG, "Skipping malformed cache entry for $key: $e")
            }
        }
        return result
    }

    private fun saveToDisk(snapshot: Map<String, PhotoMetadataEntry>) {
        try {
            val root = JSONObject()
            snapshot.forEach { (key, entry) -> root.put(key, encodeEntry(entry)) }
            cacheFile.writeText(root.toString())
        } catch (e: Exception) {
            Log.e(TAG, "Failed to save cache to disk: $e")
        }
    }

    private fun encodeEntry(entry: PhotoMetadataEntry): JSONObject = JSONObject().apply {
        put("dateModified", entry.dateModified)
        val tagsArray = JSONArray()
        entry.tags.forEach { tagsArray.put(it) }
        put("tags", tagsArray)
        put("description", entry.description)
        put("isTaggedByApp", entry.isTaggedByApp)
    }

    private fun parseEntry(uriString: String, obj: JSONObject): PhotoMetadataEntry {
        val tagsArray = obj.optJSONArray("tags") ?: JSONArray()
        val tags = (0 until tagsArray.length()).map { tagsArray.getString(it) }
        return PhotoMetadataEntry(
            uriString = uriString,
            dateModified = obj.getLong("dateModified"),
            tags = tags,
            description = obj.optString("description", ""),
            isTaggedByApp = obj.optBoolean("isTaggedByApp", false),
        )
    }
}
