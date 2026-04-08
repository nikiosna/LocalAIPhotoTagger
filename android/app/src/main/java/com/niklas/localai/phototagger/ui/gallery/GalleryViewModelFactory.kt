package com.niklas.localai.phototagger.ui.gallery

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataRepository

class GalleryViewModelFactory(
    private val mediaStoreRepository: MediaStoreRepository,
    private val metadataRepository: MetadataRepository,
) : ViewModelProvider.Factory {
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        @Suppress("UNCHECKED_CAST")
        return GalleryViewModel(mediaStoreRepository, metadataRepository) as T
    }
}
