package io.github.sambroomy.isitslop

import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class IsItSlopNativeTest {
    private val humanText =
        "Four score and seven years ago our fathers brought forth on this continent, " +
            "a new nation, conceived in Liberty, and dedicated to the proposition that all men " +
            "are created equal. Now we are engaged in a great civil war, testing whether that " +
            "nation, or any nation so conceived and so dedicated, can long endure."

    private val aiText =
        "Artificial intelligence has fundamentally transformed the landscape of modern technology, " +
            "revolutionizing industries ranging from healthcare to finance. By leveraging sophisticated " +
            "machine learning algorithms and neural network architectures, organizations can unlock " +
            "unprecedented insights from vast datasets, thereby streamlining operations and fostering " +
            "innovation at an extraordinary pace. Furthermore, it is crucial to navigate the ethical " +
            "implications of these advancements thoughtfully."

    @Test
    fun constantsAreExposed() {
        assertTrue(IsItSlop.MODEL_VERSION.isNotBlank())
        assertTrue(IsItSlop.DOC_AI_THRESHOLD in 0f..1f)
        assertTrue(IsItSlop.DOC_HUMAN_THRESHOLD in 0f..IsItSlop.DOC_AI_THRESHOLD)
        assertTrue(IsItSlop.SHORT_TEXT_WARNING_TOKENS > 0)
        assertEquals(16, IsItSlop.MIN_JUDGED_TOKENS)
        assertTrue(IsItSlop.MIXED_MIN_SHARE in 0f..1f)
        assertTrue(IsItSlop.BRANCH_SPLIT_GAP in 0f..1f)
    }

    @Test
    fun analyzesHumanAndAiTextAndMatchesClassify() =
        runBlocking {
            IsItSlop.warmUp()
            val human = IsItSlop.analyze(humanText, spans = true, topSentences = 2)
            val ai = IsItSlop.analyze(aiText, spans = true, topSentences = 2)

            assertTrue(human.aiProbability < ai.aiProbability)
            assertEquals(Classification.Ai, ai.classification)
            assertEquals(ai.classification, IsItSlop.classify(aiText))
            assertEquals(1f, human.aiProbability + human.humanProbability, 1e-5f)
            assertEquals(1f, human.aiShare + human.aiAssistedShare + human.humanShare, 1e-4f)
            assertTrue(human.tokenCount > 0)
            assertTrue(human.chunkCount >= 1)
            assertEquals(human.chunkCount, human.chunks.size)
            assertNotNull(human.spans)
            assertTrue(human.spans!!.isNotEmpty())
            assertTrue(ai.topAiSentences.size <= 2)
            assertTrue(ai.topAiSentences.isNotEmpty())

            // Without spans/topSentences, spans is null and topAiSentences is empty.
            val minimal = IsItSlop.analyze(aiText)
            assertNull(minimal.spans)
            assertTrue(minimal.topAiSentences.isEmpty())
        }

    @Test
    fun thresholdOverrideProducesBinaryThresholdBasis() {
        val low = IsItSlop.analyzeBlocking(humanText, threshold = 0.0f)
        assertEquals(Classification.Ai, low.classification)
        assertEquals(Basis.Threshold, low.basis)

        val high = IsItSlop.analyzeBlocking(aiText, threshold = 1.0f)
        assertEquals(Classification.Human, high.classification)
        assertEquals(Basis.Threshold, high.basis)
    }

    @Test
    fun veryShortTextIsUncertainAsTooShortUnlessAThresholdForcesIt() {
        val short = IsItSlop.analyzeBlocking("See you at 3pm.")
        assertEquals(Classification.Uncertain, short.classification)
        assertEquals(Basis.TooShort, short.basis)
        assertEquals(Strength.Close, short.strength)
        assertTrue(short.aiProbability > 0f && short.aiProbability < 1f)
        assertEquals(Basis.Threshold, IsItSlop.analyzeBlocking("See you at 3pm.", threshold = 0.0f).basis)
    }

    @Test
    fun thresholdRoundTripsAndReclassifiesWithoutRerunning() {
        val base = IsItSlop.analyzeBlocking(humanText)
        assertNull(base.threshold)
        assertEquals(0.25f, IsItSlop.analyzeBlocking(humanText, threshold = 0.25f).threshold)
        for (t in listOf(0f, 0.25f, base.aiProbability, 1f)) {
            val at = IsItSlop.analyzeBlocking(humanText, threshold = t)
            assertEquals(at.classification, base.classificationAt(t))
            assertEquals(at.classification == Classification.Ai, base.isAiAt(t))
        }
    }

    @Test
    fun truncationReportsWhatTheModelRead() {
        val short = IsItSlop.analyzeBlocking(humanText)
        assertEquals(false, short.isTruncated)
        assertNull(short.truncation)

        val text = "The quick brown fox jumps over the lazy dog. ".repeat(10_000)
        val long = IsItSlop.analyzeBlocking(text)
        assertTrue(long.isTruncated)
        val cut = assertNotNull(long.truncation)
        assertEquals(long.tokenCount, cut.tokensRead)
        assertTrue(cut.charsRead in 1 until cut.charsTotal)
        assertEquals(text.length, cut.charsTotal)
    }

    @Test
    fun tokenProbabilitiesCoverEveryToken() {
        val result = IsItSlop.analyzeBlocking(aiText)
        assertTrue(result.tokenCount > 0)
        assertEquals(result.tokenCount, result.tokenProbabilities.size)
        assertTrue(result.tokenProbabilities.all { it in 0f..1f })
    }

    @Test
    fun backendSelectionKeepsResultsAndListsBackends() {
        val available = IsItSlop.availableBackends()
        assertTrue(available.contains(Backend.Flex))
        val base = IsItSlop.analyzeBlocking(humanText)
        val flex = IsItSlop.analyzeBlocking(humanText, backend = Backend.Flex)
        assertEquals(base.aiProbability, flex.aiProbability, 1e-6f)
        assertEquals(base.classification, flex.classification)
        assertEquals(flex.classification, IsItSlop.classifyBlocking(humanText, backend = Backend.Flex))
        assertEquals(
            base.aiProbability,
            IsItSlop.analyzeBlocking(humanText, backend = Backend.Flex, cpuFallback = false).aiProbability,
            1e-6f,
        )
        assertEquals(BackendInfo(Backend.Flex, "flex"), IsItSlop.backendInfo(Backend.Flex))
        assertNull(IsItSlop.fallbackReport(Backend.Flex))
        IsItSlop.warmUpBlocking(Backend.Flex)
        // Every name is one Rust knows: it runs, or this build or host lacks it.
        for (backend in Backend.entries) {
            if (backend == Backend.Auto || backend in available) {
                IsItSlop.backendInfo(backend)
            } else {
                val error = assertFailsWith<IllegalArgumentException> { IsItSlop.backendInfo(backend) }
                assertTrue("unavailable" in error.message.orEmpty(), error.message)
            }
        }
        if (!available.contains(Backend.Cuda)) {
            assertFailsWith<IllegalArgumentException> { IsItSlop.backendInfo(Backend.Cuda) }
            assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeBlocking(humanText, backend = Backend.Cuda) }
            assertFailsWith<IllegalArgumentException> { IsItSlop.analyzeEachBlocking(emptyList(), backend = Backend.Cuda) }
        }
    }

    @Test
    fun emptyListStillValidatesBackendAndNullInputsThrowIllegalArgument() {
        val unavailable = Backend.entries.firstOrNull { it != Backend.Auto && it !in IsItSlop.availableBackends() }
        if (unavailable != null) {
            assertFailsWith<IllegalArgumentException> {
                IsItSlop.analyzeEachBlocking(emptyList(), backend = unavailable)
            }
            val batchError =
                assertFailsWith<IllegalArgumentException> {
                    IsItSlop.analyzeBatchBlocking(listOf("   "), backend = unavailable)
                }
            assertTrue("unavailable" in batchError.message.orEmpty(), batchError.message)
        }
        @Suppress("UNCHECKED_CAST")
        val withNull = arrayOf("ok", null) as Array<String>
        assertFailsWith<IllegalArgumentException> {
            NativeBridge.analyzeEach(
                texts = withNull,
                hasThreshold = false,
                threshold = 0f,
                hasDocsPerForward = false,
                docsPerForward = 0,
                hasConcurrent = false,
                concurrent = false,
                spans = false,
                topSentences = 0,
                backend = null,
                cpuFallback = -1,
            )
        }
    }

    @Test
    fun enumWireNamesMatchTheCli() {
        assertEquals("ai", Classification.Ai.wire)
        assertEquals("AI", Classification.Ai.label)
        assertEquals("ai_assisted", SpanLabel.AiAssisted.wire)
    }

    @Test
    fun schedulingOptionsKeepResults() {
        val texts = listOf(humanText, aiText, "A third, short text.")
        val base = IsItSlop.analyzeBatchBlocking(texts)
        for ((docsPerForward, concurrent) in listOf(1 to false, 2 to true, null to false, 3 to null)) {
            val tuned = IsItSlop.analyzeBatchBlocking(texts, docsPerForward = docsPerForward, concurrent = concurrent)
            for (i in texts.indices) {
                assertEquals(base[i].aiProbability, tuned[i].aiProbability, 1e-5f)
                assertEquals(base[i].classification, tuned[i].classification)
            }
        }
    }

    @Test
    fun batchAndEachHandleBlanksAndEmptyLists() {
        assertEquals(emptyList(), IsItSlop.analyzeEachBlocking(emptyList()))

        val each = IsItSlop.analyzeEachBlocking(listOf(humanText, "   ", aiText))
        assertEquals(3, each.size)
        assertNotNull(each[0])
        assertNull(each[1])
        assertNotNull(each[2])

        val batch = IsItSlop.analyzeBatchBlocking(listOf(humanText, aiText))
        assertEquals(2, batch.size)
        assertEquals(each[0]!!.aiProbability, batch[0].aiProbability, 1e-5f)
        assertEquals(each[2]!!.aiProbability, batch[1].aiProbability, 1e-5f)
    }

    @Test
    fun utf16OffsetsSliceSurrogatePairsCleanly() {
        val text = "🚀 Launch notes: " + aiText + " 🎉 Final line."
        val result = IsItSlop.analyzeBlocking(text, spans = true, topSentences = 3)
        for (chunk in result.chunks) {
            assertTrue(chunk.start in 0..chunk.end)
            assertTrue(chunk.end <= text.length)
            text.substring(chunk.start, chunk.end)
        }
        for (span in result.spans!!) {
            assertTrue(span.start in 0..span.end)
            assertTrue(span.end <= text.length)
            assertTrue(text.substring(span.start, span.end).isNotEmpty())
        }
        for (sent in result.topAiSentences) {
            assertTrue(sent.start in 0..sent.end)
            assertTrue(sent.end <= text.length)
            assertTrue(text.substring(sent.start, sent.end).isNotEmpty())
        }
    }
}
