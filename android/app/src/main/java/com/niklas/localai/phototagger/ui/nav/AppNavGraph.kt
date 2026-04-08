package com.niklas.localai.phototagger.ui.nav

import androidx.compose.runtime.Composable
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.SettingsRepository
import com.niklas.localai.phototagger.ui.detail.PhotoDetailScreen
import com.niklas.localai.phototagger.ui.gallery.GalleryScreen
import com.niklas.localai.phototagger.ui.settings.SettingsScreen
import com.niklas.localai.phototagger.ui.tagging.TaggingScreen

sealed class Screen(val route: String) {
    object Gallery : Screen("gallery")
    object Settings : Screen("settings")
    object Tagging : Screen("tagging")
    object PhotoDetail : Screen("detail/{photoId}") {
        fun createRoute(photoId: Long) = "detail/$photoId"
    }
}

@Composable
fun AppNavGraph(
    mediaStoreRepository: MediaStoreRepository,
    aiApiRepository: AiApiRepository,
    metadataRepository: MetadataRepository,
    settingsRepository: SettingsRepository,
    navController: NavHostController = rememberNavController(),
) {
    NavHost(navController = navController, startDestination = Screen.Gallery.route) {
        composable(Screen.Gallery.route) {
            GalleryScreen(
                mediaStoreRepository = mediaStoreRepository,
                metadataRepository = metadataRepository,
                onNavigateToSettings = { navController.navigate(Screen.Settings.route) },
                onNavigateToTagging = { navController.navigate(Screen.Tagging.route) },
                onPhotoClick = { photo ->
                    navController.navigate(Screen.PhotoDetail.createRoute(photo.id))
                },
            )
        }
        composable(Screen.Settings.route) {
            SettingsScreen(
                settingsRepository = settingsRepository,
                onBack = { navController.popBackStack() },
            )
        }
        composable(Screen.Tagging.route) {
            TaggingScreen(
                mediaStoreRepository = mediaStoreRepository,
                aiApiRepository = aiApiRepository,
                metadataRepository = metadataRepository,
                settingsRepository = settingsRepository,
                onDone = { navController.popBackStack() },
            )
        }
        composable(Screen.PhotoDetail.route) { backStackEntry ->
            val photoId = backStackEntry.arguments?.getString("photoId")?.toLongOrNull()
            if (photoId != null) {
                PhotoDetailScreen(
                    photoId = photoId,
                    mediaStoreRepository = mediaStoreRepository,
                    aiApiRepository = aiApiRepository,
                    metadataRepository = metadataRepository,
                    settingsRepository = settingsRepository,
                    onBack = { navController.popBackStack() },
                )
            }
        }
    }
}
