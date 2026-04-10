package com.niklas.localai.phototagger.ui.gallery

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.model.FolderGroup
import com.niklas.localai.phototagger.data.model.Photo
import com.niklas.localai.phototagger.data.model.PhotoMetadataEntry
import com.niklas.localai.phototagger.data.model.TagGroup
import com.niklas.localai.phototagger.util.isAlreadyTaggedFromXml
import com.niklas.localai.phototagger.util.readDescriptionFromXml
import com.niklas.localai.phototagger.util.readTagsFromXml
import com.niklas.localai.phototagger.util.readXmpPacket
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class GalleryTab { ALL, FOLDERS, TAGS }

data class GalleryUiState(
    val photos: List<Photo> = emptyList(),
    val taggedIds: Set<Long> = emptySet(),
    val folderGroups: List<FolderGroup> = emptyList(),
    val tagGroups: List<TagGroup> = emptyList(),
    val selectedTab: GalleryTab = GalleryTab.ALL,
    val isLoading: Boolean = true,
    val permissionGranted: Boolean = false,
)

class GalleryViewModel(
    private val mediaStoreRepository: MediaStoreRepository,
    private val metadataRepository: MetadataRepository,
    private val metadataCache: MetadataCache,
) : ViewModel() {

    private val _uiState = MutableStateFlow(GalleryUiState())
    val uiState: StateFlow<GalleryUiState> = _uiState

    fun onPermissionGranted() {
        _uiState.value = _uiState.value.copy(permissionGranted = true)
        loadPhotos()
    }

    fun loadPhotos() {
        viewModelScope.launch {
            _uiState.value = _uiState.value.copy(isLoading = true)
            val photos = mediaStoreRepository.loadPhotos()

            withContext(Dispatchers.IO) {
                metadataCache.warmUp()
                metadataCache.evictStale(photos.map { it.contentUri.toString() }.toSet())
            }

            _uiState.value = _uiState.value.copy(photos = photos, isLoading = false)
            resolveMetadata(photos)
        }
    }

    fun onTabSelected(tab: GalleryTab) {
        _uiState.value = _uiState.value.copy(selectedTab = tab)
    }

    private fun resolveMetadata(photos: List<Photo>) {
        viewModelScope.launch(Dispatchers.IO) {
            val taggedIds = mutableSetOf<Long>()
            val tagToPhotos = mutableMapOf<String, MutableList<Photo>>()

            for (photo in photos) {
                val entry = metadataCache.get(photo.contentUri.toString(), photo.dateModified)
                val (isTagged, tags) = if (entry != null) {
                    entry.isTaggedByApp to entry.tags
                } else {
                    // Cache miss — read JPEG, then populate cache
                    val bytes = mediaStoreRepository.openBytes(photo.contentUri)
                    val xmpXml = bytes?.let { readXmpPacket(it) }
                    val t = if (xmpXml != null) readTagsFromXml(xmpXml) else emptyList()
                    val d = if (xmpXml != null) readDescriptionFromXml(xmpXml) else ""
                    val tagged = if (xmpXml != null) isAlreadyTaggedFromXml(xmpXml) else false
                    metadataCache.put(
                        PhotoMetadataEntry(
                            uriString = photo.contentUri.toString(),
                            dateModified = photo.dateModified,
                            tags = t,
                            description = d,
                            isTaggedByApp = tagged,
                        )
                    )
                    tagged to t
                }

                if (isTagged) taggedIds.add(photo.id)
                tags.forEach { tag -> tagToPhotos.getOrPut(tag) { mutableListOf() }.add(photo) }
            }

            val folderGroups = photos
                .groupBy { it.bucketName }
                .map { (name, list) -> FolderGroup(name, list.size, list.first().contentUri) }
                .sortedBy { it.bucketName }

            val tagGroupList = tagToPhotos
                .map { (tag, list) -> TagGroup(tag, list.size, list.first().contentUri) }
                .sortedByDescending { it.photoCount }

            _uiState.value = _uiState.value.copy(
                taggedIds = taggedIds,
                folderGroups = folderGroups,
                tagGroups = tagGroupList,
            )
        }
    }
}
