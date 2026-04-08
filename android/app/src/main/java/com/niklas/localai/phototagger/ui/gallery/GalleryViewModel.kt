package com.niklas.localai.phototagger.ui.gallery

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.model.Photo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class GalleryUiState(
    val photos: List<Photo> = emptyList(),
    val taggedIds: Set<Long> = emptySet(),
    val isLoading: Boolean = true,
    val permissionGranted: Boolean = false,
)

class GalleryViewModel(
    private val mediaStoreRepository: MediaStoreRepository,
    private val metadataRepository: MetadataRepository,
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
            _uiState.value = _uiState.value.copy(photos = photos, isLoading = false)
            checkTaggedStatus(photos)
        }
    }

    private fun checkTaggedStatus(photos: List<Photo>) {
        viewModelScope.launch {
            val taggedIds = withContext(Dispatchers.IO) {
                photos
                    .filter { metadataRepository.isAlreadyTagged(it.contentUri) }
                    .map { it.id }
                    .toSet()
            }
            _uiState.value = _uiState.value.copy(taggedIds = taggedIds)
        }
    }
}
