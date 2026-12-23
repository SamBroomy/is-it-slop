package io.github.sambroomy.isitslop

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class AnalysisTest {
    @Test
    fun humanProbabilityIsComplement() {
        val analysis =
            Analysis(
                aiProbability = 0.8f,
                structureAiProbability = 0.85f,
                wordChoiceAiProbability = 0.75f,
                branchGap = 0.10f,
                classification = Classification.Ai,
                basis = Basis.Score,
                strength = Strength.Clear,
                chunkCount = 1,
                chunkDispersion = null,
                tokenCount = 120,
                aiShare = 0.9f,
                aiAssistedShare = 0.05f,
                humanShare = 0.05f,
                rawTokenAiMean = 0.88f,
                isShortText = false,
                isMixedContent = false,
                isTruncated = false,
                truncation = null,
                chunks = listOf(Chunk(0, 500, 0.8f)),
                spans = null,
                topAiSentences = emptyList(),
                threshold = null,
                tokenProbabilities = listOf(0.9f, 0.7f),
            )
        assertEquals(0.2f, analysis.humanProbability, 1e-6f)
        assertEquals(0.2f, analysis.chunks.single().humanProbability, 1e-6f)

        assertEquals(Classification.Ai, analysis.classificationAt(0.8f))
        assertEquals(Classification.Human, analysis.classificationAt(0.81f))
        assertTrue(analysis.isAiAt(0f))
        assertEquals(false, analysis.isAiAt(1f))
        assertFailsWith<IllegalArgumentException> { analysis.classificationAt(1.5f) }
        assertFailsWith<IllegalArgumentException> { analysis.isAiAt(Float.NaN) }
    }

    @Test
    fun decodesWireFormatWithPresentAndBlankEntries() {
        val buf = ByteBuffer.allocate(256).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(2) // count
        // Entry 0: present
        buf.put(1)
        buf.putFloat(0.75f) // aiProbability
        buf.putFloat(0.80f) // structure
        buf.putFloat(0.70f) // word choice
        buf.putFloat(0.10f) // gap
        buf.put(2) // Mixed
        buf.put(1) // Spans
        buf.put(1) // Close
        buf.put(7) // short_text | mixed_content | truncated
        buf.putInt(1) // chunkCount
        buf.putFloat(Float.NaN) // chunkDispersion -> null
        buf.putInt(42) // tokenCount
        buf.putFloat(0.4f) // aiShare
        buf.putFloat(0.1f) // aiAssistedShare
        buf.putFloat(0.5f) // humanShare
        buf.putFloat(0.45f) // rawTokenAiMean
        buf.putFloat(0.6f) // threshold
        buf.putInt(90) // truncation.tokensRead
        buf.putInt(300) // truncation.charsRead
        buf.putInt(500) // truncation.charsTotal
        buf.putInt(1) // chunksLen
        buf.putInt(0)
        buf.putInt(12)
        buf.putFloat(0.75f)
        buf.put(1) // hasSpans
        buf.putInt(1) // spansLen
        buf.putInt(0)
        buf.putInt(12)
        buf.put(1)
        buf.putInt(5)
        buf.putFloat(0.6f)
        buf.putInt(1) // topSentencesLen
        buf.putInt(0)
        buf.putInt(12)
        buf.putInt(5)
        buf.putFloat(0.7f)
        buf.putInt(2) // tokenProbabilitiesLen
        buf.putFloat(0.25f)
        buf.putFloat(0.5f)
        // Entry 1: blank
        buf.put(0)

        val bytes = ByteArray(buf.position())
        buf.flip()
        buf.get(bytes)

        val decoded = decodeAnalysisBatch(bytes)
        assertEquals(2, decoded.size)
        val first = assertNotNull(decoded[0])
        assertNull(decoded[1])
        assertEquals(0.75f, first.aiProbability, 1e-6f)
        assertEquals(Classification.Mixed, first.classification)
        assertEquals(Basis.Spans, first.basis)
        assertEquals(Strength.Close, first.strength)
        assertTrue(first.isShortText)
        assertTrue(first.isMixedContent)
        assertTrue(first.isTruncated)
        assertEquals(Truncation(tokensRead = 90, charsRead = 300, charsTotal = 500), first.truncation)
        assertNull(first.chunkDispersion)
        assertEquals(1, first.chunks.size)
        assertEquals(SpanLabel.AiAssisted, first.spans?.single()?.label)
        assertEquals(1, first.topAiSentences.size)
        assertEquals(0.6f, first.threshold)
        assertEquals(listOf(0.25f, 0.5f), first.tokenProbabilities)
    }

    @Test
    fun rejectsInvalidInputsBeforeCallingNative() {
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking("") }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking("   \n\t ") }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking("hello", threshold = -0.1f) }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking("hello", threshold = 1.1f) }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking("hello", threshold = Float.NaN) }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking("hello", topSentences = -1) }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBatchBlocking(emptyList()) }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBatchBlocking(listOf("ok", " ")) }
        val error = assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBatchBlocking(listOf("ok", "fine", "\u0085")) }
        assertEquals("texts[2] is blank; use analyzeEach to keep blank texts as null", error.message)
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeEachBlocking(emptyList(), threshold = 2.0f) }
        assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking("hello", docsPerForward = 0) }
        assertFailsWith<IllegalArgumentException> { IsItSlop.classifyBlocking("hello", docsPerForward = -1) }
    }
}
