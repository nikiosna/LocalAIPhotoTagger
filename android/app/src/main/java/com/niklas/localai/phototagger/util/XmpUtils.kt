package com.niklas.localai.phototagger.util

import android.util.Log
import org.w3c.dom.Element
import org.xml.sax.InputSource
import java.io.StringReader
import javax.xml.parsers.DocumentBuilderFactory

private const val TAG = "XmpUtils"

// JPEG marker bytes
private const val MARKER_PREFIX = 0xFF.toByte()
private const val MARKER_APP1 = 0xE1.toByte()
private const val MARKER_SOI = 0xD8.toByte()

// XMP namespace identifier prepended to XMP XML in an APP1 segment
private val XMP_NAMESPACE_BYTES = "http://ns.adobe.com/xap/1.0/\u0000".toByteArray(Charsets.UTF_8)

const val CREATOR_TOOL_PREFIX = "LocalAIPhotoTagger"
const val APP_VERSION = "1.0.0"

// XML namespaces
private const val NS_DC = "http://purl.org/dc/elements/1.1/"
private const val NS_XMP = "http://ns.adobe.com/xap/1.0/"
private const val NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

// ---------------------------------------------------------------------------
// XMP XML building
// ---------------------------------------------------------------------------

/**
 * Build an XMP XML packet string with tags, description, and provenance metadata.
 * Optionally merges with existing XMP when appendTags = true.
 */
fun buildXmpXml(
    tags: List<String>,
    description: String,
    model: String,
    dateIso: String,
    existingXml: String? = null,
    appendTags: Boolean = false,
): String {
    val normalizedNew = normalizeTags(tags)
    val allTags = if (appendTags && existingXml != null) {
        val existing = readTagsFromXml(existingXml)
        (existing + normalizedNew).distinct()
    } else {
        normalizedNew
    }

    val creatorTool = "$CREATOR_TOOL_PREFIX/$APP_VERSION ($model)"
    val tagItems = allTags.joinToString("\n          ") { "<rdf:li>${escapeXml(it)}</rdf:li>" }
    val descriptionBlock = if (description.isNotEmpty()) """
      <dc:description>
        <rdf:Alt>
          <rdf:li xml:lang="x-default">${escapeXml(description)}</rdf:li>
        </rdf:Alt>
      </dc:description>""" else ""

    return """<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
        xmlns:dc="http://purl.org/dc/elements/1.1/"
        xmlns:xmp="http://ns.adobe.com/xap/1.0/">
      <dc:subject>
        <rdf:Bag>
          $tagItems
        </rdf:Bag>
      </dc:subject>$descriptionBlock
      <xmp:CreatorTool>${escapeXml(creatorTool)}</xmp:CreatorTool>
      <xmp:MetadataDate>$dateIso</xmp:MetadataDate>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""
}

// ---------------------------------------------------------------------------
// XMP XML reading (using Android's built-in DocumentBuilder)
// ---------------------------------------------------------------------------

/**
 * Return true if the XMP XML contains a CreatorTool starting with CREATOR_TOOL_PREFIX.
 */
fun isAlreadyTaggedFromXml(xmpXml: String): Boolean {
    return try {
        val doc = newDocumentBuilder().parse(InputSource(StringReader(xmpXml)))
        val nodes = doc.getElementsByTagNameNS(NS_XMP, "CreatorTool")
        for (i in 0 until nodes.length) {
            if (nodes.item(i).textContent.trim().startsWith(CREATOR_TOOL_PREFIX)) return true
        }
        false
    } catch (e: Exception) {
        false
    }
}

/**
 * Read dc:subject tags from an XMP XML string.
 */
fun readTagsFromXml(xmpXml: String): List<String> {
    return try {
        val doc = newDocumentBuilder().parse(InputSource(StringReader(xmpXml)))
        val subjects = doc.getElementsByTagNameNS(NS_DC, "subject")
        val tags = mutableListOf<String>()
        for (i in 0 until subjects.length) {
            val liNodes = (subjects.item(i) as? Element)
                ?.getElementsByTagNameNS(NS_RDF, "li") ?: continue
            for (j in 0 until liNodes.length) {
                liNodes.item(j).textContent.trim().takeIf { it.isNotEmpty() }?.let { tags.add(it) }
            }
        }
        tags
    } catch (e: Exception) {
        Log.w(TAG, "Could not parse XMP tags: $e")
        emptyList()
    }
}

/**
 * Read dc:description (x-default lang) from an XMP XML string.
 */
fun readDescriptionFromXml(xmpXml: String): String {
    return try {
        val doc = newDocumentBuilder().parse(InputSource(StringReader(xmpXml)))
        val descs = doc.getElementsByTagNameNS(NS_DC, "description")
        for (i in 0 until descs.length) {
            val liNodes = (descs.item(i) as? Element)
                ?.getElementsByTagNameNS(NS_RDF, "li") ?: continue
            for (j in 0 until liNodes.length) {
                val text = liNodes.item(j).textContent.trim()
                if (text.isNotEmpty()) return text
            }
        }
        ""
    } catch (e: Exception) {
        ""
    }
}

private fun newDocumentBuilder() =
    DocumentBuilderFactory.newInstance().also { it.isNamespaceAware = true }.newDocumentBuilder()

// ---------------------------------------------------------------------------
// JPEG XMP segment injection / extraction
// ---------------------------------------------------------------------------

/**
 * Check if bytes contain an XMP packet with CreatorTool starting with CREATOR_TOOL_PREFIX.
 */
fun isAlreadyTagged(bytes: ByteArray): Boolean {
    val xmpXml = readXmpPacket(bytes) ?: return false
    return isAlreadyTaggedFromXml(xmpXml)
}

/**
 * Find and return the XMP XML packet from JPEG bytes, or null if not present.
 *
 * XMP is stored in a JPEG APP1 segment (0xFFE1) whose payload starts with
 * the null-terminated string "http://ns.adobe.com/xap/1.0/\0".
 */
fun readXmpPacket(bytes: ByteArray): String? {
    if (bytes.size < 2 || bytes[0] != MARKER_PREFIX || bytes[1] != MARKER_SOI) return null
    var i = 2

    while (i + 3 < bytes.size) {
        if (bytes[i] != MARKER_PREFIX) { i++; continue }
        val marker = bytes[i + 1]
        val segmentLength = ((bytes[i + 2].toInt() and 0xFF) shl 8) or (bytes[i + 3].toInt() and 0xFF)
        val payloadStart = i + 4
        val payloadLength = segmentLength - 2

        if (marker == MARKER_APP1 && payloadLength > XMP_NAMESPACE_BYTES.size) {
            if (bytesStartWith(bytes, payloadStart, XMP_NAMESPACE_BYTES)) {
                val xmlStart = payloadStart + XMP_NAMESPACE_BYTES.size
                val xmlLength = payloadLength - XMP_NAMESPACE_BYTES.size
                if (xmlStart + xmlLength <= bytes.size) {
                    return String(bytes, xmlStart, xmlLength, Charsets.UTF_8).trim()
                }
            }
        }

        if (segmentLength < 2 || payloadStart + payloadLength > bytes.size) break
        i = payloadStart + payloadLength
    }
    return null
}

/**
 * Embed an XMP XML string into JPEG bytes, replacing any existing XMP segment.
 */
fun writeXmpPacket(bytes: ByteArray, xmpXml: String): ByteArray {
    val xmpBytes = XMP_NAMESPACE_BYTES + xmpXml.toByteArray(Charsets.UTF_8)
    val segmentLength = xmpBytes.size + 2
    val newSegment = byteArrayOf(MARKER_PREFIX, MARKER_APP1) +
            byteArrayOf(
                ((segmentLength shr 8) and 0xFF).toByte(),
                (segmentLength and 0xFF).toByte(),
            ) +
            xmpBytes

    var i = 2
    while (i + 3 < bytes.size) {
        if (bytes[i] != MARKER_PREFIX) { i++; continue }
        val marker = bytes[i + 1]
        val segLen = ((bytes[i + 2].toInt() and 0xFF) shl 8) or (bytes[i + 3].toInt() and 0xFF)
        val payloadStart = i + 4
        val payloadLen = segLen - 2

        if (marker == MARKER_APP1 && payloadLen > XMP_NAMESPACE_BYTES.size &&
            bytesStartWith(bytes, payloadStart, XMP_NAMESPACE_BYTES)
        ) {
            return bytes.copyOfRange(0, i) +
                    newSegment +
                    bytes.copyOfRange(payloadStart + payloadLen, bytes.size)
        }

        if (segLen < 2 || payloadStart + payloadLen > bytes.size) break
        i = payloadStart + payloadLen
    }

    // No existing XMP — insert after SOI
    return bytes.copyOfRange(0, 2) + newSegment + bytes.copyOfRange(2, bytes.size)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fun normalizeTags(tags: List<String>): List<String> =
    tags.mapNotNull { tag ->
        val trimmed = tag.trim()
        if (trimmed.isEmpty()) null
        else trimmed.split(" ").joinToString(" ") { word ->
            word.replaceFirstChar { it.uppercaseChar() }
        }
    }

private fun escapeXml(text: String): String = text
    .replace("&", "&amp;")
    .replace("<", "&lt;")
    .replace(">", "&gt;")
    .replace("\"", "&quot;")
    .replace("'", "&apos;")

private fun bytesStartWith(haystack: ByteArray, offset: Int, needle: ByteArray): Boolean {
    if (offset + needle.size > haystack.size) return false
    for (j in needle.indices) {
        if (haystack[offset + j] != needle[j]) return false
    }
    return true
}
