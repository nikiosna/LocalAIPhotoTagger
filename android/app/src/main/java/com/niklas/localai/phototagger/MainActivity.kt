package com.niklas.localai.phototagger

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.SettingsRepository
import com.niklas.localai.phototagger.ui.nav.AppNavGraph
import com.niklas.localai.phototagger.ui.theme.AppTheme

class MainActivity : ComponentActivity() {

    private val mediaStoreRepository by lazy { MediaStoreRepository(this) }
    private val aiApiRepository by lazy { AiApiRepository(mediaStoreRepository) }
    private val metadataRepository by lazy { MetadataRepository(mediaStoreRepository) }
    private val settingsRepository by lazy { SettingsRepository(this) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            AppTheme {
                AppNavGraph(
                    mediaStoreRepository = mediaStoreRepository,
                    aiApiRepository = aiApiRepository,
                    metadataRepository = metadataRepository,
                    settingsRepository = settingsRepository,
                )
            }
        }
    }
}
