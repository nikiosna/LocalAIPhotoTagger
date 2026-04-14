package com.niklas.localai.phototagger.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.dataStore: DataStore<Preferences> by preferencesDataStore(name = "settings")

data class AppSettings(
    val apiUrl: String = "http://192.168.1.x:1234",
    val model: String = "google/gemma-4",
    val skipTagged: Boolean = false,
    val appendTags: Boolean = false,
    val prompt: String = DEFAULT_PROMPT,
    val urlHistory: List<String> = emptyList(),
) {
    companion object {
        val DEFAULT_PROMPT = """
Analyze the image and return a JSON object with:

1. "tags" – a list of concise, descriptive keyword strings useful for searching
   and categorizing the image.
2. "description" – a short one- or two-sentence caption describing the image.

Example:
{
  "tags": ["Sunset", "Beach", "Ocean"],
  "description": "A golden sunset over a calm ocean beach."
}

The result MUST be a valid JSON object and nothing else.
        """.trimIndent()
    }
}

class SettingsRepository(private val context: Context) {
    private object Keys {
        val API_URL = stringPreferencesKey("api_url")
        val MODEL = stringPreferencesKey("model")
        val SKIP_TAGGED = booleanPreferencesKey("skip_tagged")
        val APPEND_TAGS = booleanPreferencesKey("append_tags")
        val PROMPT = stringPreferencesKey("prompt")
        val URL_HISTORY = stringPreferencesKey("url_history")
    }

    val settings: Flow<AppSettings> = context.dataStore.data.map { prefs ->
        AppSettings(
            apiUrl = prefs[Keys.API_URL] ?: AppSettings().apiUrl,
            model = prefs[Keys.MODEL] ?: AppSettings().model,
            skipTagged = prefs[Keys.SKIP_TAGGED] ?: false,
            appendTags = prefs[Keys.APPEND_TAGS] ?: false,
            prompt = prefs[Keys.PROMPT] ?: AppSettings.DEFAULT_PROMPT,
            urlHistory = prefs[Keys.URL_HISTORY]
                ?.split("\n")
                ?.filter { it.isNotBlank() }
                ?: emptyList(),
        )
    }

    suspend fun save(settings: AppSettings) {
        val newUrl = settings.apiUrl.trim()
        val updatedHistory = (listOf(newUrl) + settings.urlHistory)
            .distinct()
            .filter { it.isNotBlank() }
            .take(5)
        context.dataStore.edit { prefs ->
            prefs[Keys.API_URL] = newUrl
            prefs[Keys.MODEL] = settings.model
            prefs[Keys.SKIP_TAGGED] = settings.skipTagged
            prefs[Keys.APPEND_TAGS] = settings.appendTags
            prefs[Keys.PROMPT] = settings.prompt
            prefs[Keys.URL_HISTORY] = updatedHistory.joinToString("\n")
        }
    }
}
