package com.niklas.localai.phototagger.data

import android.net.Uri
import android.util.Base64
import android.util.Log
import com.niklas.localai.phototagger.data.model.TaggingResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

private const val TAG = "AiApiRepository"

private val TAG_PROMPT = """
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

class AiApiRepository(
    private val mediaStoreRepository: MediaStoreRepository,
) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .build()

    suspend fun queryImage(
        uri: Uri,
        apiUrl: String,
        model: String,
    ): Result<TaggingResult> = withContext(Dispatchers.IO) {
        val imageBytes = mediaStoreRepository.openBytes(uri)
            ?: return@withContext Result.failure(Exception("Could not read image bytes"))

        val base64Image = Base64.encodeToString(imageBytes, Base64.NO_WRAP)

        val payload = JSONObject().apply {
            put("model", model)
            put("messages", JSONArray().apply {
                put(JSONObject().apply {
                    put("role", "user")
                    put("content", JSONArray().apply {
                        put(JSONObject().apply {
                            put("type", "text")
                            put("text", TAG_PROMPT)
                        })
                        put(JSONObject().apply {
                            put("type", "image_url")
                            put("image_url", JSONObject().apply {
                                put("url", "data:image/jpeg;base64,$base64Image")
                            })
                        })
                    })
                })
            })
            put("max_tokens", 500)
            put("temperature", 0.3)
        }

        val body = payload.toString().toRequestBody("application/json".toMediaType())
        val request = Request.Builder()
            .url("${apiUrl.trimEnd('/')}/v1/chat/completions")
            .post(body)
            .build()

        try {
            val response = client.newCall(request).execute()
            if (!response.isSuccessful) {
                val errBody = response.body?.string() ?: ""
                Log.e(TAG, "API error ${response.code}: $errBody")
                return@withContext Result.failure(Exception("HTTP ${response.code}: $errBody"))
            }
            val responseBody = response.body?.string()
                ?: return@withContext Result.failure(Exception("Empty response body"))
            parseResponse(responseBody)
        } catch (e: Exception) {
            Log.e(TAG, "Request failed for $uri: $e")
            Result.failure(e)
        }
    }

    private fun parseResponse(responseBody: String): Result<TaggingResult> {
        return try {
            val root = JSONObject(responseBody)
            val content = root
                .getJSONArray("choices")
                .getJSONObject(0)
                .getJSONObject("message")
                .getString("content")

            Log.d(TAG, "Raw model content: $content")

            val cleaned = stripMarkdownFences(content)
            Log.d(TAG, "After fence strip: $cleaned")

            val data = try {
                JSONObject(cleaned)
            } catch (e: Exception) {
                val msg = "Model returned non-JSON: $cleaned"
                Log.e(TAG, msg)
                return Result.failure(Exception(msg))
            }

            val tagsArray = data.optJSONArray("tags") ?: run {
                val keys = data.keys().asSequence().toList()
                val msg = "Missing 'tags' in JSON. Keys present: $keys"
                Log.e(TAG, msg)
                return Result.failure(Exception(msg))
            }

            val tags = (0 until tagsArray.length())
                .mapNotNull { tagsArray.optString(it).trim().takeIf { s -> s.isNotEmpty() } }

            if (tags.isEmpty()) {
                return Result.failure(Exception("'tags' array was empty"))
            }

            val description = data.optString("description", "").trim()
            Result.success(TaggingResult(tags = tags, description = description))
        } catch (e: Exception) {
            Log.e(TAG, "Failed to parse AI response: $e\nBody was: $responseBody")
            Result.failure(e)
        }
    }

    private fun stripMarkdownFences(text: String): String {
        var s = text.trim()
        if (s.startsWith("```json")) s = s.removePrefix("```json")
        else if (s.startsWith("```")) s = s.removePrefix("```")
        if (s.endsWith("```")) s = s.removeSuffix("```")
        return s.trim()
    }
}
