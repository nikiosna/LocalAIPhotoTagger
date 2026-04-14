package com.niklas.localai.phototagger.ui.gallery

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.model.Photo

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun FolderDetailScreen(
    bucketName: String,
    mediaStoreRepository: MediaStoreRepository,
    metadataCache: MetadataCache,
    onPhotoClick: (Photo) -> Unit,
    onTagFolder: () -> Unit,
    onBack: () -> Unit,
) {
    val vm: FolderDetailViewModel = viewModel(
        factory = FolderDetailViewModelFactory(bucketName, mediaStoreRepository, metadataCache)
    )
    val state by vm.uiState.collectAsState()

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(bucketName) },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                },
            )
        },
        floatingActionButton = {
            if (!state.isLoading && state.photos.isNotEmpty()) {
                ExtendedFloatingActionButton(
                    onClick = onTagFolder,
                    icon = { Icon(Icons.Default.AutoAwesome, contentDescription = null) },
                    text = { Text("Tag Folder") },
                )
            }
        },
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            when {
                state.isLoading -> CircularProgressIndicator(modifier = Modifier.align(Alignment.Center))
                state.photos.isEmpty() -> Text(
                    "No photos in this folder.",
                    modifier = Modifier.align(Alignment.Center),
                )
                else -> LazyVerticalGrid(
                    columns = GridCells.Adaptive(minSize = 120.dp),
                    contentPadding = PaddingValues(2.dp),
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    items(state.photos, key = { it.id }) { photo ->
                        PhotoThumbnail(
                            photo = photo,
                            isTagged = photo.id in state.taggedIds,
                            onClick = { onPhotoClick(photo) },
                        )
                    }
                }
            }
        }
    }
}
