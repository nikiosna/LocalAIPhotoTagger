package com.niklas.localai.phototagger.ui.tagging

import android.content.IntentSender
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.SettingsRepository
import com.niklas.localai.phototagger.data.model.Photo
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

private const val TAG = "TaggingViewModel"

data class TaggingUiState(
    val total: Int = 0,
    val current: Int = 0,
    val currentFileName: String = "",
    val successCount: Int = 0,
    val skippedCount: Int = 0,
    val failCount: Int = 0,
    val isRunning: Boolean = false,
    val isDone: Boolean = false,
    val lastError: String? = null,
    /** Non-null when the system write-permission dialog needs to be shown. */
    val pendingWritePermission: IntentSender? = null,
)

class TaggingViewModel(
    private val mediaStoreRepository: MediaStoreRepository,
    private val aiApiRepository: AiApiRepository,
    private val metadataRepository: MetadataRepository,
    private val metadataCache: MetadataCache,
    private val settingsRepository: SettingsRepository,
    private val bucketName: String? = null,
) : ViewModel() {

    private val _uiState = MutableStateFlow(TaggingUiState())
    val uiState: StateFlow<TaggingUiState> = _uiState

    private var taggingJob: Job? = null
    private var loadedPhotos: List<Photo> = emptyList()

    /**
     * Phase 1: load photos, then either request write permission (API 30+)
     * or start tagging immediately (API < 30 where WRITE_EXTERNAL_STORAGE suffices).
     */
    fun prepare() {
        if (_uiState.value.isRunning || _uiState.value.pendingWritePermission != null) return
        viewModelScope.launch {
            val all = mediaStoreRepository.loadPhotos()
            val photos = if (bucketName != null) all.filter { it.bucketName == bucketName } else all
            loadedPhotos = photos
            _uiState.value = TaggingUiState(total = photos.size)

            if (photos.isEmpty()) {
                _uiState.value = _uiState.value.copy(isDone = true)
                return@launch
            }

            val writeRequest = mediaStoreRepository.createWriteRequest(
                photos.map { it.contentUri }
            )
            if (writeRequest != null) {
                // Show system dialog asking user to allow writes to these photos
                _uiState.value = _uiState.value.copy(
                    pendingWritePermission = writeRequest.intentSender
                )
            } else {
                // API < 30: no per-file permission needed
                doTagging(photos)
            }
        }
    }

    /** Phase 2a: user approved the write dialog. */
    fun onWritePermissionGranted() {
        _uiState.value = _uiState.value.copy(pendingWritePermission = null)
        taggingJob = viewModelScope.launch { doTagging(loadedPhotos) }
    }

    /** Phase 2b: user denied the write dialog. */
    fun onWritePermissionDenied() {
        _uiState.value = _uiState.value.copy(
            pendingWritePermission = null,
            isDone = true,
            lastError = "Write permission denied — grant access in the system dialog to tag photos.",
        )
    }

    private suspend fun doTagging(photos: List<Photo>) {
        val settings = settingsRepository.settings.first()
        _uiState.value = _uiState.value.copy(isRunning = true)

        var success = 0
        var skipped = 0
        var failed = 0

        for ((index, photo) in photos.withIndex()) {
            _uiState.value = _uiState.value.copy(
                current = index + 1,
                currentFileName = photo.displayName,
            )

            if (settings.skipTagged && metadataRepository.isAlreadyTagged(photo.contentUri, photo.dateModified)) {
                Log.i(TAG, "Skipping already-tagged: ${photo.displayName}")
                skipped++
                _uiState.value = _uiState.value.copy(skippedCount = skipped)
                continue
            }

            val queryResult = aiApiRepository.queryImage(
                uri = photo.contentUri,
                apiUrl = settings.apiUrl,
                model = settings.model,
                prompt = settings.prompt,
            )

            if (queryResult.isFailure) {
                Log.w(TAG, "Query failed for ${photo.displayName}: ${queryResult.exceptionOrNull()?.message}")
                failed++
                _uiState.value = _uiState.value.copy(failCount = failed)
                continue
            }

            val result = queryResult.getOrThrow()
            val wrote = metadataRepository.writeAllMetadata(
                uri = photo.contentUri,
                result = result,
                model = settings.model,
                appendTags = settings.appendTags,
            )

            if (wrote) {
                success++
                _uiState.value = _uiState.value.copy(successCount = success)
            } else {
                failed++
                _uiState.value = _uiState.value.copy(failCount = failed)
            }
        }

        _uiState.value = _uiState.value.copy(isRunning = false, isDone = true)
    }

    fun cancel() {
        taggingJob?.cancel()
        _uiState.value = _uiState.value.copy(isRunning = false, isDone = true)
    }

    override fun onCleared() {
        super.onCleared()
        taggingJob?.cancel()
    }
}

class TaggingViewModelFactory(
    private val mediaStoreRepository: MediaStoreRepository,
    private val aiApiRepository: AiApiRepository,
    private val metadataRepository: MetadataRepository,
    private val metadataCache: MetadataCache,
    private val settingsRepository: SettingsRepository,
    private val bucketName: String? = null,
) : ViewModelProvider.Factory {
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        @Suppress("UNCHECKED_CAST")
        return TaggingViewModel(
            mediaStoreRepository,
            aiApiRepository,
            metadataRepository,
            metadataCache,
            settingsRepository,
            bucketName,
        ) as T
    }
}
