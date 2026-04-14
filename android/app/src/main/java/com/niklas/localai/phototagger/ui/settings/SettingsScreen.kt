package com.niklas.localai.phototagger.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MenuAnchorType
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.niklas.localai.phototagger.data.AppSettings
import com.niklas.localai.phototagger.data.AppSettings.Companion.DEFAULT_PROMPT
import com.niklas.localai.phototagger.data.SettingsRepository
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    settingsRepository: SettingsRepository,
    onBack: () -> Unit,
) {
    val scope = rememberCoroutineScope()
    val savedSettings by settingsRepository.settings.collectAsState(initial = AppSettings())

    var apiUrl by remember(savedSettings.apiUrl) { mutableStateOf(savedSettings.apiUrl) }
    var model by remember(savedSettings.model) { mutableStateOf(savedSettings.model) }
    var skipTagged by remember(savedSettings.skipTagged) { mutableStateOf(savedSettings.skipTagged) }
    var appendTags by remember(savedSettings.appendTags) { mutableStateOf(savedSettings.appendTags) }
    var prompt by remember(savedSettings.prompt) { mutableStateOf(savedSettings.prompt) }

    var urlMenuExpanded by remember { mutableStateOf(false) }
    val urlHistory = savedSettings.urlHistory.filter { it != apiUrl }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Settings") },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(24.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Text("AI Server", style = MaterialTheme.typography.titleMedium)

            ExposedDropdownMenuBox(
                expanded = urlMenuExpanded && urlHistory.isNotEmpty(),
                onExpandedChange = { urlMenuExpanded = it },
            ) {
                OutlinedTextField(
                    value = apiUrl,
                    onValueChange = { apiUrl = it },
                    label = { Text("API URL") },
                    placeholder = { Text("http://192.168.1.x:1234") },
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                    singleLine = true,
                    trailingIcon = {
                        if (urlHistory.isNotEmpty()) {
                            ExposedDropdownMenuDefaults.TrailingIcon(expanded = urlMenuExpanded)
                        }
                    },
                    modifier = Modifier
                        .fillMaxWidth()
                        .menuAnchor(MenuAnchorType.PrimaryEditable)
                        .onFocusChanged { if (it.isFocused) urlMenuExpanded = true },
                )
                ExposedDropdownMenu(
                    expanded = urlMenuExpanded && urlHistory.isNotEmpty(),
                    onDismissRequest = { urlMenuExpanded = false },
                ) {
                    urlHistory.forEach { url ->
                        DropdownMenuItem(
                            text = { Text(url, style = MaterialTheme.typography.bodyMedium) },
                            onClick = {
                                apiUrl = url
                                urlMenuExpanded = false
                            },
                        )
                    }
                }
            }

            OutlinedTextField(
                value = model,
                onValueChange = { model = it },
                label = { Text("Model") },
                placeholder = { Text("google/gemma-4") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )

            Spacer(Modifier.height(8.dp))
            Text("Behaviour", style = MaterialTheme.typography.titleMedium)

            ToggleRow(
                label = "Skip already-tagged photos",
                description = "Equivalent to --continue",
                checked = skipTagged,
                onCheckedChange = { skipTagged = it },
            )

            ToggleRow(
                label = "Append tags",
                description = "Merge new tags with existing ones instead of replacing",
                checked = appendTags,
                onCheckedChange = { appendTags = it },
            )

            Spacer(Modifier.height(8.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("Prompt", style = MaterialTheme.typography.titleMedium)
                TextButton(onClick = { prompt = DEFAULT_PROMPT }) {
                    Text("Reset to default")
                }
            }

            OutlinedTextField(
                value = prompt,
                onValueChange = { prompt = it },
                label = { Text("Prompt") },
                minLines = 5,
                maxLines = 12,
                modifier = Modifier.fillMaxWidth(),
            )

            Spacer(Modifier.height(8.dp))

            Button(
                onClick = {
                    scope.launch {
                        settingsRepository.save(
                            AppSettings(
                                apiUrl = apiUrl.trim(),
                                model = model.trim(),
                                skipTagged = skipTagged,
                                appendTags = appendTags,
                                prompt = prompt.trim(),
                                urlHistory = savedSettings.urlHistory,
                            )
                        )
                        onBack()
                    }
                },
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Save")
            }
        }
    }
}

@Composable
private fun ToggleRow(
    label: String,
    description: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(label, style = MaterialTheme.typography.bodyLarge)
            Text(description, style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}
