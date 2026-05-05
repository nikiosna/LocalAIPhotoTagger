package com.niklas.localai.phototagger.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import com.niklas.localai.phototagger.MainActivity
import com.niklas.localai.phototagger.R
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.SettingsRepository
import com.niklas.localai.phototagger.data.model.Photo
import com.niklas.localai.phototagger.ui.tagging.TaggingUiState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

private const val TAG = "TaggingService"

data class PendingTaggingJob(
    val photos: List<Photo>,
    val aiApiRepository: AiApiRepository,
    val metadataRepository: MetadataRepository,
    val settingsRepository: SettingsRepository,
)

class TaggingService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val job = pendingJob ?: run {
            stopSelf()
            return START_NOT_STICKY
        }
        pendingJob = null
        isServiceRunning = true

        val notification = buildNotification(job.photos.size, 0, "")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        serviceScope.launch {
            doTagging(job)
            stopSelf()
        }

        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        isServiceRunning = false
        serviceScope.cancel()
        if (state.value.isRunning) {
            state.value = state.value.copy(isRunning = false, isDone = true)
        }
        super.onDestroy()
    }

    private suspend fun doTagging(job: PendingTaggingJob) {
        val settings = job.settingsRepository.settings.first()
        state.value = state.value.copy(isRunning = true)

        var success = 0
        var skipped = 0
        var failed = 0

        for ((index, photo) in job.photos.withIndex()) {
            state.value = state.value.copy(
                current = index + 1,
                currentFileName = photo.displayName,
            )
            updateNotification(job.photos.size, index + 1, photo.displayName)

            if (settings.skipTagged && job.metadataRepository.isAlreadyTagged(photo.contentUri, photo.dateModified)) {
                Log.i(TAG, "Skipping already-tagged: ${photo.displayName}")
                skipped++
                state.value = state.value.copy(skippedCount = skipped)
                continue
            }

            val queryResult = job.aiApiRepository.queryImage(
                uri = photo.contentUri,
                apiUrl = settings.apiUrl,
                model = settings.model,
                prompt = settings.prompt,
            )

            if (queryResult.isFailure) {
                Log.w(TAG, "Query failed for ${photo.displayName}: ${queryResult.exceptionOrNull()?.message}")
                failed++
                state.value = state.value.copy(failCount = failed)
                continue
            }

            val result = queryResult.getOrThrow()
            val wrote = job.metadataRepository.writeAllMetadata(
                uri = photo.contentUri,
                result = result,
                model = settings.model,
                appendTags = settings.appendTags,
            )

            if (wrote) {
                success++
                state.value = state.value.copy(successCount = success)
            } else {
                failed++
                state.value = state.value.copy(failCount = failed)
            }
        }

        state.value = state.value.copy(isRunning = false, isDone = true)
    }

    private fun openAppIntent(): PendingIntent = PendingIntent.getActivity(
        this, 0,
        Intent(this, MainActivity::class.java).apply { flags = Intent.FLAG_ACTIVITY_SINGLE_TOP },
        PendingIntent.FLAG_IMMUTABLE,
    )

    private fun buildNotification(total: Int, current: Int, fileName: String): Notification {
        val text = when {
            total == 0 -> "Starting…"
            fileName.isNotEmpty() -> fileName
            else -> "$current / $total"
        }
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Tagging photos ($current / $total)")
            .setContentText(text)
            .setSmallIcon(R.drawable.ic_notification)
            .setOngoing(true)
            .setProgress(total, current, total == 0)
            .setContentIntent(openAppIntent())
            .build()
    }

    private fun updateNotification(total: Int, current: Int, fileName: String) {
        getSystemService(NotificationManager::class.java)
            .notify(NOTIFICATION_ID, buildNotification(total, current, fileName))
    }

    companion object {
        const val NOTIFICATION_ID = 1001
        const val CHANNEL_ID = "tagging_progress"

        /** Set this before calling startForegroundService — too large to pass via Intent. */
        var pendingJob: PendingTaggingJob? = null

        /** Shared state observed by TaggingViewModel. */
        val state = MutableStateFlow(TaggingUiState())

        /** True while the service is actively running. */
        var isServiceRunning = false
            private set

        fun createNotificationChannel(context: Context) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Photo Tagging",
                NotificationManager.IMPORTANCE_LOW,
            ).apply { description = "Shows photo tagging progress" }
            context.getSystemService(NotificationManager::class.java)
                .createNotificationChannel(channel)
        }
    }
}
