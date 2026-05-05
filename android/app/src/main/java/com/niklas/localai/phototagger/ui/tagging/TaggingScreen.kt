package com.niklas.localai.phototagger.ui.tagging

import android.Manifest
import android.app.Activity
import android.app.Application
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.SettingsRepository

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TaggingScreen(
    mediaStoreRepository: MediaStoreRepository,
    aiApiRepository: AiApiRepository,
    metadataRepository: MetadataRepository,
    metadataCache: MetadataCache,
    settingsRepository: SettingsRepository,
    onDone: () -> Unit,
    bucketName: String? = null,
) {
    val context = LocalContext.current
    val application = context.applicationContext as Application

    val vm: TaggingViewModel = viewModel(
        factory = TaggingViewModelFactory(
            application, mediaStoreRepository, aiApiRepository, metadataRepository, metadataCache, settingsRepository, bucketName
        )
    )
    val state by vm.uiState.collectAsState()

    // Launcher for the system "Allow writes to these photos?" dialog
    val writePermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) vm.onWritePermissionGranted()
        else vm.onWritePermissionDenied()
    }

    // Request POST_NOTIFICATIONS on Android 13+ so the progress notification is visible
    val notifPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { /* tagging starts regardless of outcome */ }

    // Show the write-permission dialog whenever the VM requests it
    LaunchedEffect(state.pendingWritePermission) {
        state.pendingWritePermission?.let { sender ->
            writePermLauncher.launch(IntentSenderRequest.Builder(sender).build())
        }
    }

    // Kick off phase 1 once; also request notification permission so the progress bar is visible
    LaunchedEffect(Unit) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED
            ) {
                notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        vm.prepare()
    }

    Scaffold(
        topBar = {
            TopAppBar(title = { Text(if (bucketName != null) "Tagging \"$bucketName\"" else "Tagging Photos") })
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            when {
                state.isDone -> {
                    Icon(
                        imageVector = Icons.Default.CheckCircle,
                        contentDescription = null,
                        tint = if (state.lastError != null) Color(0xFFF44336) else Color(0xFF4CAF50),
                        modifier = Modifier.align(Alignment.CenterHorizontally),
                    )
                    Text(
                        if (state.lastError != null) "Stopped" else "Done!",
                        style = MaterialTheme.typography.headlineSmall,
                        modifier = Modifier.align(Alignment.CenterHorizontally),
                    )
                    val error = state.lastError
                    if (error != null) {
                        Text(
                            error,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error,
                        )
                    }
                }
                state.pendingWritePermission != null -> {
                    Text(
                        "Waiting for write permission…",
                        style = MaterialTheme.typography.titleMedium,
                        modifier = Modifier.align(Alignment.CenterHorizontally),
                    )
                }
                else -> {
                    Text(
                        "Processing ${state.current} / ${state.total}",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    LinearProgressIndicator(
                        progress = { if (state.total > 0) state.current.toFloat() / state.total else 0f },
                        modifier = Modifier.fillMaxWidth(),
                    )
                    if (state.currentFileName.isNotEmpty()) {
                        Text(
                            state.currentFileName,
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }
            }

            Spacer(Modifier.height(8.dp))

            Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
                StatLabel("Done", state.successCount, Color(0xFF4CAF50))
                StatLabel("Skipped", state.skippedCount, Color(0xFF9E9E9E))
                StatLabel("Failed", state.failCount, Color(0xFFF44336))
            }

            Spacer(Modifier.weight(1f))

            if (state.isDone) {
                Button(
                    onClick = onDone,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Back to Gallery")
                }
            } else if (state.isRunning) {
                OutlinedButton(
                    onClick = { vm.cancel() },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Cancel")
                }
            }
        }
    }
}

@Composable
private fun StatLabel(label: String, count: Int, color: Color) {
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Text(
            count.toString(),
            style = MaterialTheme.typography.headlineMedium,
            color = color,
        )
        Text(label, style = MaterialTheme.typography.labelSmall)
    }
}
