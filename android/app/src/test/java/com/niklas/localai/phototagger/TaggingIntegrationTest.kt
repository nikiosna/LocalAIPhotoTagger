package com.niklas.localai.phototagger

import android.net.Uri
import com.niklas.localai.phototagger.data.AiApiRepository
import com.niklas.localai.phototagger.data.MediaStoreRepository
import com.niklas.localai.phototagger.data.MetadataCache
import com.niklas.localai.phototagger.data.MetadataRepository
import com.niklas.localai.phototagger.data.model.TaggingResult
import com.niklas.localai.phototagger.util.isAlreadyTagged
import com.niklas.localai.phototagger.util.readDescriptionFromXml
import com.niklas.localai.phototagger.util.readTagsFromXml
import com.niklas.localai.phototagger.util.readXmpPacket
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import kotlinx.coroutines.test.runTest
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * Integration test for the end-to-end tagging flow:
 *
 *   MockWebServer (fake AI API) → AiApiRepository → TaggingResult
 *       → MetadataRepository.writeAllMetadata() → XMP-embedded JPEG bytes
 *
 * MediaStoreRepository is the only mock: it supplies the test JPEG and
 * captures what bytes were written back so we can inspect them.
 * Everything else (AiApiRepository, MetadataRepository, XmpUtils) runs real code.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [33])
class TaggingIntegrationTest {

    // A minimal valid JPEG: just SOI + EOI markers (4 bytes).
    // XmpUtils will insert an XMP APP1 segment after the SOI.
    private val minimalJpeg = byteArrayOf(
        0xFF.toByte(), 0xD8.toByte(), // SOI
        0xFF.toByte(), 0xD9.toByte(), // EOI
    )

    private val server = MockWebServer()
    private val testUri: Uri = Uri.parse("content://media/external/images/media/42")
    private val writtenBytesSlot = slot<ByteArray>()

    private lateinit var mediaStoreRepository: MediaStoreRepository
    private lateinit var metadataCache: MetadataCache
    private lateinit var metadataRepository: MetadataRepository
    private lateinit var aiApiRepository: AiApiRepository

    @Before
    fun setUp() {
        server.start()

        mediaStoreRepository = mockk {
            // Both AiApiRepository and MetadataRepository read the image
            every { openBytes(any()) } returns minimalJpeg
            // Capture the written bytes for assertions
            every { writeBytes(any(), capture(writtenBytesSlot)) } returns true
            // Return a plausible post-write timestamp
            every { queryDateModified(any()) } returns 1_700_000_000L
        }

        metadataCache = mockk(relaxed = true)

        metadataRepository = MetadataRepository(mediaStoreRepository, metadataCache)
        aiApiRepository = AiApiRepository(mediaStoreRepository)
    }

    @After
    fun tearDown() {
        server.shutdown()
    }

    @Test
    fun `tagging writes valid XMP into JPEG with correct tags and description`() = runTest {
        // Arrange: fake AI API response in OpenAI chat-completions format
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """
                    {
                      "choices": [{
                        "message": {
                          "role": "assistant",
                          "content": "{\"tags\":[\"Sunset\",\"Beach\",\"Ocean\"],\"description\":\"Golden hour at the coast.\"}"
                        }
                      }]
                    }
                    """.trimIndent()
                )
        )

        val baseUrl = server.url("/").toString().trimEnd('/')

        // Act: query the AI model
        val queryResult = aiApiRepository.queryImage(
            uri = testUri,
            apiUrl = baseUrl,
            model = "test-model",
        )

        assertTrue("AI query should succeed", queryResult.isSuccess)
        val taggingResult = queryResult.getOrThrow()

        // Act: write the metadata into the JPEG
        val wrote = metadataRepository.writeAllMetadata(
            uri = testUri,
            result = taggingResult,
            model = "test-model",
            appendTags = false,
        )

        // Assert: write reported success
        assertTrue("writeAllMetadata should return true", wrote)

        // Assert: bytes were actually passed to the repository
        assertTrue("writeBytes should have been called", writtenBytesSlot.isCaptured)
        val output = writtenBytesSlot.captured

        // Assert: output is still a valid JPEG (SOI marker intact)
        assertTrue(
            "Output must start with JPEG SOI marker",
            output.size >= 2 &&
                output[0] == 0xFF.toByte() &&
                output[1] == 0xD8.toByte(),
        )

        // Assert: XMP packet is present and parseable
        val xmpXml = readXmpPacket(output)
        assertNotNull("XMP packet should be embedded in output JPEG", xmpXml)

        // Assert: tags match the mock API response
        val tags = readTagsFromXml(xmpXml!!)
        assertEquals(
            "Tags in XMP should match AI response",
            listOf("Sunset", "Beach", "Ocean"),
            tags,
        )

        // Assert: description matches
        val description = readDescriptionFromXml(xmpXml)
        assertEquals(
            "Description in XMP should match AI response",
            "Golden hour at the coast.",
            description,
        )

        // Assert: file is marked as tagged by this app (CreatorTool check)
        assertTrue(
            "Output JPEG should be marked as tagged by this app",
            isAlreadyTagged(output),
        )

        // Assert: cache was updated with the correct data
        coVerify {
            metadataCache.put(
                match { entry ->
                    entry.uriString == testUri.toString() &&
                        entry.isTaggedByApp &&
                        "Sunset" in entry.tags &&
                        entry.description == "Golden hour at the coast."
                }
            )
        }
    }

    @Test
    fun `tagging with model wrapping response in markdown fences still succeeds`() = runTest {
        // Some models wrap JSON in ```json ... ``` — verify the fence-stripping logic
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """
                    {
                      "choices": [{
                        "message": {
                          "role": "assistant",
                          "content": "```json\n{\"tags\":[\"Mountain\",\"Snow\"],\"description\":\"A snowy peak.\"}\n```"
                        }
                      }]
                    }
                    """.trimIndent()
                )
        )

        val baseUrl = server.url("/").toString().trimEnd('/')
        val queryResult = aiApiRepository.queryImage(testUri, baseUrl, "test-model")

        assertTrue("AI query with fenced JSON should succeed", queryResult.isSuccess)
        val result: TaggingResult = queryResult.getOrThrow()
        assertEquals(listOf("Mountain", "Snow"), result.tags)
        assertEquals("A snowy peak.", result.description)
    }

    @Test
    fun `tagging fails gracefully on HTTP error`() = runTest {
        server.enqueue(MockResponse().setResponseCode(500).setBody("Internal Server Error"))

        val baseUrl = server.url("/").toString().trimEnd('/')
        val queryResult = aiApiRepository.queryImage(testUri, baseUrl, "test-model")

        assertTrue("AI query should fail on HTTP 500", queryResult.isFailure)
    }

    @Test
    fun `tagging with appendTags merges existing XMP tags with new ones`() = runTest {
        // Arrange: image already has XMP with one tag
        val existingXmp = """<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
        xmlns:dc="http://purl.org/dc/elements/1.1/"
        xmlns:xmp="http://ns.adobe.com/xap/1.0/">
      <dc:subject><rdf:Bag><rdf:li>Existing</rdf:li></rdf:Bag></dc:subject>
      <xmp:CreatorTool>SomeOtherApp</xmp:CreatorTool>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""

        val xmpBytes = "http://ns.adobe.com/xap/1.0/\u0000$existingXmp".toByteArray()
        val xmpLen = xmpBytes.size + 2
        val preTaggedJpeg = byteArrayOf(
            0xFF.toByte(), 0xD8.toByte(),                    // SOI
            0xFF.toByte(), 0xE1.toByte(),                    // APP1 marker
            ((xmpLen shr 8) and 0xFF).toByte(),              // length high byte
            (xmpLen and 0xFF).toByte(),                      // length low byte
        ) + xmpBytes + byteArrayOf(0xFF.toByte(), 0xD9.toByte()) // EOI

        every { mediaStoreRepository.openBytes(any()) } returns preTaggedJpeg

        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """
                    {
                      "choices": [{
                        "message": {
                          "content": "{\"tags\":[\"NewTag\"],\"description\":\"New description.\"}"
                        }
                      }]
                    }
                    """.trimIndent()
                )
        )

        val baseUrl = server.url("/").toString().trimEnd('/')
        val queryResult = aiApiRepository.queryImage(testUri, baseUrl, "test-model")
        assertTrue(queryResult.isSuccess)

        val wrote = metadataRepository.writeAllMetadata(
            uri = testUri,
            result = queryResult.getOrThrow(),
            model = "test-model",
            appendTags = true, // merge mode
        )

        assertTrue(wrote)
        val xmpXml = readXmpPacket(writtenBytesSlot.captured)
        assertNotNull(xmpXml)
        val tags = readTagsFromXml(xmpXml!!)
        assertTrue("Should contain existing tag", "Existing" in tags)
        assertTrue("Should contain new tag", "Newtag" in tags || "NewTag" in tags)
    }
}
