package com.niklas.localai.phototagger.ui.gallery

import android.Manifest
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.model.FolderGroup
import com.niklas.localai.phototagger.data.model.Photo
import com.niklas.localai.phototagger.data.model.TagGroup

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GalleryScreen(
    mediaStoreRepository: MediaStoreRepository,
    metadataRepository: MetadataRepository,
    metadataCache: MetadataCache,
    onNavigateToSettings: () -> Unit,
    onNavigateToTagging: () -> Unit,
    onPhotoClick: (Photo) -> Unit,
    onFolderClick: (String) -> Unit,
    onTagClick: (String) -> Unit,
) {
    val vm: GalleryViewModel = viewModel(
        factory = GalleryViewModelFactory(mediaStoreRepository, metadataRepository, metadataCache)
    )
    val state by vm.uiState.collectAsState()

    val permission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        Manifest.permission.READ_MEDIA_IMAGES
    } else {
        Manifest.permission.READ_EXTERNAL_STORAGE
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> if (granted) vm.onPermissionGranted() }

    LaunchedEffect(Unit) {
        permissionLauncher.launch(permission)
    }

    val tabs = listOf("All", "Folders", "Tags")
    val selectedTabIndex = state.selectedTab.ordinal

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("AI Photo Tagger") },
                actions = {
                    IconButton(onClick = onNavigateToSettings) {
                        Icon(Icons.Default.Settings, contentDescription = "Settings")
                    }
                }
            )
        },
        floatingActionButton = {
            if (state.permissionGranted && state.photos.isNotEmpty() && state.selectedTab == GalleryTab.ALL) {
                ExtendedFloatingActionButton(
                    onClick = onNavigateToTagging,
                    icon = { Icon(Icons.Default.AutoAwesome, contentDescription = null) },
                    text = { Text("Tag All") },
                )
            }
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            if (state.permissionGranted && !state.isLoading) {
                TabRow(selectedTabIndex = selectedTabIndex) {
                    tabs.forEachIndexed { index, title ->
                        Tab(
                            selected = selectedTabIndex == index,
                            onClick = { vm.onTabSelected(GalleryTab.entries[index]) },
                            text = { Text(title, style = MaterialTheme.typography.labelLarge) },
                        )
                    }
                }
            }

            Box(modifier = Modifier.fillMaxSize()) {
                when {
                    !state.permissionGranted -> {
                        Text(
                            "Photo access is required to use this app.",
                            modifier = Modifier.align(Alignment.Center),
                        )
                    }
                    state.isLoading -> {
                        CircularProgressIndicator(modifier = Modifier.align(Alignment.Center))
                    }
                    state.photos.isEmpty() -> {
                        Text(
                            "No photos found on this device.",
                            modifier = Modifier.align(Alignment.Center),
                        )
                    }
                    else -> when (state.selectedTab) {
                        GalleryTab.ALL -> AllPhotosGrid(
                            photos = state.photos,
                            taggedIds = state.taggedIds,
                            onPhotoClick = onPhotoClick,
                        )
                        GalleryTab.FOLDERS -> GroupGrid(
                            items = state.folderGroups,
                            key = { it.bucketName },
                            card = { group -> FolderCard(group, onClick = { onFolderClick(group.bucketName) }) },
                            emptyMessage = "No folders found.",
                        )
                        GalleryTab.TAGS -> GroupGrid(
                            items = state.tagGroups,
                            key = { it.tag },
                            card = { group -> TagCard(group, onClick = { onTagClick(group.tag) }) },
                            emptyMessage = "No tags found. Tag some photos first.",
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun AllPhotosGrid(
    photos: List<Photo>,
    taggedIds: Set<Long>,
    onPhotoClick: (Photo) -> Unit,
) {
    LazyVerticalGrid(
        columns = GridCells.Adaptive(minSize = 120.dp),
        contentPadding = PaddingValues(2.dp),
        horizontalArrangement = Arrangement.spacedBy(2.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        items(photos, key = { it.id }) { photo ->
            PhotoThumbnail(
                photo = photo,
                isTagged = photo.id in taggedIds,
                onClick = { onPhotoClick(photo) },
            )
        }
    }
}

@Composable
private fun <T> GroupGrid(
    items: List<T>,
    key: (T) -> Any,
    card: @Composable (T) -> Unit,
    emptyMessage: String,
) {
    if (items.isEmpty()) {
        Box(modifier = Modifier.fillMaxSize()) {
            Text(emptyMessage, modifier = Modifier.align(Alignment.Center))
        }
        return
    }
    LazyVerticalGrid(
        columns = GridCells.Adaptive(minSize = 160.dp),
        contentPadding = PaddingValues(8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        items(items, key = { key(it) }) { item -> card(item) }
    }
}
