package com.niklas.localai.phototagger.ui.gallery

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.model.Photo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

data class FolderDetailUiState(
    val photos: List<Photo> = emptyList(),
    val taggedIds: Set<Long> = emptySet(),
    val isLoading: Boolean = true,
)

class FolderDetailViewModel(
    private val bucketName: String,
    private val mediaStoreRepository: MediaStoreRepository,
    private val metadataCache: MetadataCache,
) : ViewModel() {

    private val _uiState = MutableStateFlow(FolderDetailUiState())
    val uiState: StateFlow<FolderDetailUiState> = _uiState

    init {
        load()
    }

    private fun load() {
        viewModelScope.launch(Dispatchers.IO) {
            val all = mediaStoreRepository.loadPhotos()
            val photos = all.filter { it.bucketName == bucketName }

            val taggedIds = photos.mapNotNull { photo ->
                val entry = metadataCache.get(photo.contentUri.toString(), photo.dateModified)
                if (entry?.isTaggedByApp == true) photo.id else null
            }.toSet()

            _uiState.value = FolderDetailUiState(
                photos = photos,
                taggedIds = taggedIds,
                isLoading = false,
            )
        }
    }
}

class FolderDetailViewModelFactory(
    private val bucketName: String,
    private val mediaStoreRepository: MediaStoreRepository,
    private val metadataCache: MetadataCache,
) : ViewModelProvider.Factory {
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        @Suppress("UNCHECKED_CAST")
        return FolderDetailViewModel(bucketName, mediaStoreRepository, metadataCache) as T
    }
}
