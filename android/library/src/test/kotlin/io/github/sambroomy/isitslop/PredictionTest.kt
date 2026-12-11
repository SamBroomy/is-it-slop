package io.github.sambroomy.isitslop

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

/** Pure JVM tests: no native library is loaded because every threshold here is explicit. */
class PredictionTest {
    private fun prediction(ai: Float) =
        Prediction(
            aiProbability = ai,
            classification = Classification.Uncertain,
            basis = Basis.Score,
            strength = Strength.Close,
            numChunks = 1,
            chunkDispersion = null,
            tokenCount = 0,
            aiShare = 0f,
            humanShare = 0f,
            aiAssistedShare = 0f,
        )

    @Test
    fun classifyIsInclusiveAtTheThreshold() {
        assertEquals(Classification.Ai, prediction(0.5f).classify(0.5f))
        assertEquals(Classification.Human, prediction(0.49f).classify(0.5f))
    }

    @Test
    fun invalidThresholdIsRejected() {
        assertFailsWith<IllegalArgumentException> { prediction(0.5f).classify(1.5f) }
        assertFailsWith<IllegalArgumentException> { prediction(0.5f).classify(-0.1f) }
    }

    @Test
    fun nanRowsDecodeToNullAndRowsToPredictions() {
        val nan = Float.NaN
        val rows = floatArrayOf(
            0.9f, 2f, 0.1f, 300f, 0.5f, 0.3f, 0.2f, 42f, // Mixed (2) + mixed_content (8) + spans (32), clear
            nan, nan, nan, nan, nan, nan, nan, nan,
            0.2f, 1f, nan, 40f, 0f, 0.75f, 0.25f, 132f, // Human (0) + short_text (4) + close (128)
        )

        val decoded = Prediction.fromRows(rows)

        assertEquals(3, decoded.size)
        assertEquals(
            Prediction(
                0.9f, Classification.Mixed, Basis.Spans, Strength.Clear, 2, 0.1f, 300, 0.5f, 0.3f, 0.2f,
                isMixedContent = true,
            ),
            decoded[0],
        )
        assertNull(decoded[1])
        assertEquals(
            Prediction(
                0.2f, Classification.Human, Basis.Score, Strength.Close, 1, null, 40, 0f, 0.75f, 0.25f,
                isShortText = true,
            ),
            decoded[2],
        )
    }

    @Test
    fun malformedNativeResultIsRejected() {
        assertFailsWith<IllegalArgumentException> { Prediction.fromRows(floatArrayOf(0.1f, 0.2f)) }
    }
}
