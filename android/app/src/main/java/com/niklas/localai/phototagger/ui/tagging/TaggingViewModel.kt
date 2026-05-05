package com.niklas.localai.phototagger.ui.tagging

import android.app.Application
import android.content.Intent
import android.content.IntentSender
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.SettingsRepository
import com.niklas.localai.phototagger.data.model.Photo
import com.niklas.localai.phototagger.service.PendingTaggingJob
import com.niklas.localai.phototagger.service.TaggingService
import kotlinx.coroutines.flow.StateFlow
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
    application: Application,
    private val mediaStoreRepository: MediaStoreRepository,
    private val aiApiRepository: AiApiRepository,
    private val metadataRepository: MetadataRepository,
    @Suppress("unused") private val metadataCache: MetadataCache,
    private val settingsRepository: SettingsRepository,
    private val bucketName: String? = null,
) : AndroidViewModel(application) {

    val uiState: StateFlow<TaggingUiState> = TaggingService.state

    private var loadedPhotos: List<Photo> = emptyList()

    /**
     * Phase 1: load photos, then either request write permission (API 30+)
     * or start the tagging service immediately (API < 30).
     * No-op if a tagging session is already in progress.
     */
    fun prepare() {
        if (TaggingService.isServiceRunning) return
        val current = TaggingService.state.value
        if (current.isRunning || current.pendingWritePermission != null) return

        TaggingService.state.value = TaggingUiState()

        viewModelScope.launch {
            val all = mediaStoreRepository.loadPhotos()
            val photos = if (bucketName != null) all.filter { it.bucketName == bucketName } else all
            loadedPhotos = photos
            TaggingService.state.value = TaggingUiState(total = photos.size)

            if (photos.isEmpty()) {
                TaggingService.state.value = TaggingService.state.value.copy(isDone = true)
                return@launch
            }

            val writeRequest = mediaStoreRepository.createWriteRequest(
                photos.map { it.contentUri }
            )
            if (writeRequest != null) {
                TaggingService.state.value = TaggingService.state.value.copy(
                    pendingWritePermission = writeRequest.intentSender
                )
            } else {
                startTaggingService(loadedPhotos)
            }
        }
    }

    /** Phase 2a: user approved the write dialog. */
    fun onWritePermissionGranted() {
        TaggingService.state.value = TaggingService.state.value.copy(pendingWritePermission = null)
        startTaggingService(loadedPhotos)
    }

    /** Phase 2b: user denied the write dialog. */
    fun onWritePermissionDenied() {
        TaggingService.state.value = TaggingService.state.value.copy(
            pendingWritePermission = null,
            isDone = true,
            lastError = "Write permission denied — grant access in the system dialog to tag photos.",
        )
    }

    private fun startTaggingService(photos: List<Photo>) {
        TaggingService.pendingJob = PendingTaggingJob(
            photos = photos,
            aiApiRepository = aiApiRepository,
            metadataRepository = metadataRepository,
            settingsRepository = settingsRepository,
        )
        val ctx = getApplication<Application>()
        ctx.startForegroundService(Intent(ctx, TaggingService::class.java))
        Log.i(TAG, "Started TaggingService for ${photos.size} photos")
    }

    fun cancel() {
        val ctx = getApplication<Application>()
        ctx.stopService(Intent(ctx, TaggingService::class.java))
        TaggingService.state.value = TaggingService.state.value.copy(isRunning = false, isDone = true)
    }
}

class TaggingViewModelFactory(
    private val application: Application,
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
            application,
            mediaStoreRepository,
            aiApiRepository,
            metadataRepository,
            metadataCache,
            settingsRepository,
            bucketName,
        ) as T
    }
}
