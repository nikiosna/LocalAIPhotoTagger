package com.niklas.localai.phototagger.ui.detail

import android.content.IntentSender
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.SettingsRepository
import com.niklas.localai.phototagger.data.model.TaggingResult
import com.niklas.localai.phototagger.util.isAlreadyTagged
import com.niklas.localai.phototagger.util.readDescriptionFromXml
import com.niklas.localai.phototagger.util.readTagsFromXml
import com.niklas.localai.phototagger.util.readXmpPacket
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class PhotoDetailUiState(
    val existingTags: List<String> = emptyList(),
    val existingDescription: String = "",
    val isAlreadyTagged: Boolean = false,
    val isTagging: Boolean = false,
    val tagSuccess: Boolean? = null,
    val errorMessage: String? = null,
    val newResult: TaggingResult? = null,
    /** Non-null when the system write-permission dialog needs to be shown. */
    val pendingWritePermission: IntentSender? = null,
)

class PhotoDetailViewModel(
    private val photoUri: Uri,
    private val mediaStoreRepository: MediaStoreRepository,
    private val aiApiRepository: AiApiRepository,
    private val metadataRepository: MetadataRepository,
    private val settingsRepository: SettingsRepository,
) : ViewModel() {

    private val _uiState = MutableStateFlow(PhotoDetailUiState())
    val uiState: StateFlow<PhotoDetailUiState> = _uiState

    // Held between the AI query and the write-permission grant
    private var pendingTagResult: TaggingResult? = null
    private var pendingModel: String = ""
    private var pendingAppendTags: Boolean = false

    init {
        loadExisting()
    }

    private fun loadExisting() {
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                val bytes = mediaStoreRepository.openBytes(photoUri) ?: return@withContext
                val tagged = isAlreadyTagged(bytes)
                val xmpXml = readXmpPacket(bytes)
                val tags = if (xmpXml != null) readTagsFromXml(xmpXml) else emptyList()
                val description = if (xmpXml != null) readDescriptionFromXml(xmpXml) else ""

                _uiState.value = _uiState.value.copy(
                    existingTags = tags,
                    existingDescription = description,
                    isAlreadyTagged = tagged,
                )
            }
        }
    }

    fun tagPhoto() {
        if (_uiState.value.isTagging) return
        viewModelScope.launch {
            _uiState.value = _uiState.value.copy(isTagging = true, tagSuccess = null, errorMessage = null)
            val settings = settingsRepository.settings.first()

            val queryResult = aiApiRepository.queryImage(
                uri = photoUri,
                apiUrl = settings.apiUrl,
                model = settings.model,
                prompt = settings.prompt,
            )

            if (queryResult.isFailure) {
                val msg = queryResult.exceptionOrNull()?.message ?: "Unknown error"
                _uiState.value = _uiState.value.copy(
                    isTagging = false, tagSuccess = false, errorMessage = msg
                )
                return@launch
            }

            val tagResult = queryResult.getOrThrow()

            // Request write permission if needed (API 30+)
            val writeRequest = mediaStoreRepository.createWriteRequest(listOf(photoUri))
            if (writeRequest != null) {
                pendingTagResult = tagResult
                pendingModel = settings.model
                pendingAppendTags = settings.appendTags
                _uiState.value = _uiState.value.copy(
                    isTagging = false,
                    pendingWritePermission = writeRequest.intentSender,
                )
            } else {
                doWrite(tagResult, settings.model, settings.appendTags)
            }
        }
    }

    fun onWritePermissionGranted() {
        val result = pendingTagResult ?: return
        _uiState.value = _uiState.value.copy(
            pendingWritePermission = null, isTagging = true
        )
        viewModelScope.launch {
            doWrite(result, pendingModel, pendingAppendTags)
            pendingTagResult = null
        }
    }

    fun onWritePermissionDenied() {
        pendingTagResult = null
        _uiState.value = _uiState.value.copy(
            pendingWritePermission = null,
            isTagging = false,
            tagSuccess = false,
            errorMessage = "Write permission denied",
        )
    }

    private suspend fun doWrite(result: TaggingResult, model: String, appendTags: Boolean) {
        val ok = metadataRepository.writeAllMetadata(
            uri = photoUri,
            result = result,
            model = model,
            appendTags = appendTags,
        )
        _uiState.value = _uiState.value.copy(
            isTagging = false,
            tagSuccess = ok,
            errorMessage = if (ok) null else "Metadata write failed",
            newResult = if (ok) result else null,
            isAlreadyTagged = ok,
            existingTags = if (ok) result.tags else _uiState.value.existingTags,
            existingDescription = if (ok) result.description else _uiState.value.existingDescription,
        )
    }
}

class PhotoDetailViewModelFactory(
    private val photoUri: Uri,
    private val mediaStoreRepository: MediaStoreRepository,
    private val aiApiRepository: AiApiRepository,
    private val metadataRepository: MetadataRepository,
    private val settingsRepository: SettingsRepository,
) : ViewModelProvider.Factory {
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        @Suppress("UNCHECKED_CAST")
        return PhotoDetailViewModel(
            photoUri, mediaStoreRepository, aiApiRepository, metadataRepository, settingsRepository
        ) as T
    }
}
