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

data class TagDetailUiState(
    val photos: List<Photo> = emptyList(),
    val isLoading: Boolean = true,
)

class TagDetailViewModel(
    private val tag: String,
    private val mediaStoreRepository: MediaStoreRepository,
    private val metadataCache: MetadataCache,
) : ViewModel() {

    private val _uiState = MutableStateFlow(TagDetailUiState())
    val uiState: StateFlow<TagDetailUiState> = _uiState

    init {
        load()
    }

    private fun load() {
        viewModelScope.launch(Dispatchers.IO) {
            val all = mediaStoreRepository.loadPhotos()
            val photos = all.filter { photo ->
                val entry = metadataCache.get(photo.contentUri.toString(), photo.dateModified)
                entry != null && tag in entry.tags
            }
            _uiState.value = TagDetailUiState(photos = photos, isLoading = false)
        }
    }
}

class TagDetailViewModelFactory(
    private val tag: String,
    private val mediaStoreRepository: MediaStoreRepository,
    private val metadataCache: MetadataCache,
) : ViewModelProvider.Factory {
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        @Suppress("UNCHECKED_CAST")
        return TagDetailViewModel(tag, mediaStoreRepository, metadataCache) as T
    }
}
