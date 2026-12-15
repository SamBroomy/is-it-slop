package io.github.sambroomy.isitslop

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Top-level four-way document classification. */
enum class Classification(
    val label: String,
) {
    Human("Human"),
    Ai("AI"),
    Mixed("Mixed"),
    Uncertain("Uncertain"),
}

/** Which decision rule produced [Analysis.classification]. */
enum class Basis(
    val label: String,
) {
    Score("score"),
    Spans("spans"),
    Contradiction("contradiction"),
    Threshold("threshold"),
}

/** Whether the classification cleared its decision boundary comfortably. */
enum class Strength(
    val label: String,
) {
    Clear("clear"),
    Close("close"),
}

/** Span-level classification for a sentence-aligned [Hotspot]. */
enum class Verdict(
    val label: String,
) {
    Human("Human"),
    AiAssisted("AI-assisted"),
    Ai("AI"),
}

/** Score for a single sliding window covering `text.substring(start, end)` (UTF-16 offsets). */
data class Chunk(
    val start: Int,
    val end: Int,
    val aiProbability: Float,
) {
    val humanProbability: Float
        get() = 1f - aiProbability
}

/** Contiguous sentence-aligned span carrying a [Verdict] (`text.substring(start, end)`). */
data class Hotspot(
    val start: Int,
    val end: Int,
    val verdict: Verdict,
    val tokens: Int,
    val aiProbability: Float,
)

/** Sentence ranked by its AI probability (`text.substring(start, end)`). */
data class SentenceScore(
    val start: Int,
    val end: Int,
    val tokens: Int,
    val aiProbability: Float,
)

/** Inference backend selection. */
enum class Backend(
    val wire: String,
) {
    /** First available accelerator, else Flex. */
    Auto("auto"),

    /** Pure-Rust CPU. */
    Flex("flex"),

    /** NVIDIA CUDA. */
    Cuda("cuda"),

    /** AMD ROCm. */
    Rocm("rocm"),

    /** Apple Metal. */
    Metal("metal"),

    /** wgpu automatic graphics API. */
    Wgpu("wgpu"),

    /** wgpu pinned to Vulkan (experimental). */
    Vulkan("vulkan"),
}

/** Full result of analyzing a document with [IsItSlop]. */
data class Analysis(
    val aiProbability: Float,
    val syntacticAiProbability: Float,
    val lexicalAiProbability: Float,
    val branchDisagreement: Float,
    val classification: Classification,
    val basis: Basis,
    val strength: Strength,
    val numChunks: Int,
    val chunkDispersion: Float?,
    val tokenCount: Int,
    val aiShare: Float,
    val aiAssistedShare: Float,
    val humanShare: Float,
    val rawTokenAiMean: Float,
    val isShortText: Boolean,
    val isMixedContent: Boolean,
    val isTruncated: Boolean,
    val chunks: List<Chunk>,
    val hotspots: List<Hotspot>?,
    val topAiSentences: List<SentenceScore>,
    /** The `threshold` the analysis was made with, or `null` for the four-way bands. */
    val threshold: Float?,
    /** Per-token CRF AI probabilities, [tokenCount] long. */
    val tokenProbabilities: List<Float>,
) {
    val humanProbability: Float
        get() = 1f - aiProbability

    /**
     * Binary verdict at [threshold] (`Ai` if `aiProbability >= threshold`, else `Human`), without running the model again.
     *
     * @throws IllegalArgumentException if [threshold] is outside `[0.0, 1.0]`.
     */
    fun classificationAt(threshold: Float): Classification = if (isAiAt(threshold)) Classification.Ai else Classification.Human

    /**
     * Whether [aiProbability] reaches [threshold].
     *
     * @throws IllegalArgumentException if [threshold] is outside `[0.0, 1.0]`.
     */
    fun isAiAt(threshold: Float): Boolean {
        requireValidThreshold(threshold)
        return aiProbability >= threshold
    }
}

internal fun requireValidThreshold(threshold: Float) {
    require(threshold.isFinite() && threshold in 0f..1f) {
        "threshold must be finite and within [0.0, 1.0], got $threshold"
    }
}

/** Raised when the native inference layer fails unexpectedly. */
class IsItSlopException(
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

/**
 * On-device AI text detector backed by an embedded Rust/Burn model.
 *
 * The native model loads lazily on first inference (or ahead of time via [warmUp]) and is safe
 * to call from multiple threads concurrently. All string offsets in [Chunk], [Hotspot], and
 * [SentenceScore] are UTF-16 code units, matching [String.substring].
 */
object IsItSlop {
    val MODEL_VERSION: String by lazy { runNative { NativeBridge.modelVersion() } }
    val DOC_AI_THRESHOLD: Float by lazy { runNative { NativeBridge.docAiThreshold() } }
    val DOC_HUMAN_THRESHOLD: Float by lazy { runNative { NativeBridge.docHumanThreshold() } }
    val SHORT_TEXT_WARNING_TOKENS: Int by lazy { runNative { NativeBridge.shortTextWarningTokens() } }
    val MIXED_MIN_SHARE: Float by lazy { runNative { NativeBridge.mixedMinShare() } }
    val BRANCH_SPLIT_GAP: Float by lazy { runNative { NativeBridge.branchSplitGap() } }

    /**
     * The inference backends this build can run on this machine.
     */
    fun availableBackends(): List<Backend> =
        runNative {
            NativeBridge
                .availableBackends()
                .split(',')
                .mapNotNull { wire -> Backend.entries.firstOrNull { it.wire == wire } }
        }

    /**
     * Eagerly load the embedded model and tokenizer on [Dispatchers.Default].
     */
    suspend fun warmUp(): Unit = withContext(Dispatchers.Default) { warmUpBlocking() }

    /**
     * Blocking variant of [warmUp] for non-coroutine callers.
     */
    @JvmStatic
    fun warmUpBlocking() {
        runNative { NativeBridge.warmUp() }
    }

    /**
     * Analyze a single document on [Dispatchers.Default].
     *
     * [docsPerForward] and [concurrent] tune batch scheduling (`null` keeps the library default); they change speed, never results. Set [cpuFallback] to `false` to panic instead of falling back to Flex after a runtime accelerator failure; set [waitForDevice] to `true` to block until the accelerator is ready instead of scoring on Flex while it warms up.
     *
     * @throws IllegalArgumentException if [text] is blank, [threshold] is outside `[0.0, 1.0]`,
     *   [docsPerForward] is below 1, or [topSentences] is negative.
     */
    suspend fun analyze(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): Analysis =
        withContext(Dispatchers.Default) {
            analyzeBlocking(text, threshold, docsPerForward, concurrent, spans, topSentences, backend, cpuFallback, waitForDevice)
        }

    /** Blocking variant of [analyze] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    fun analyzeBlocking(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): Analysis {
        validateOptions(threshold, docsPerForward, topSentences)
        require(text.isNotBlank()) { "text must not be empty or whitespace-only" }
        val results =
            invokeAnalyzeEach(
                arrayOf(text),
                threshold,
                docsPerForward,
                concurrent,
                spans,
                topSentences,
                backend,
                cpuFallback,
                waitForDevice,
            )
        return results.single()
            ?: throw IsItSlopException("unexpected empty result for non-blank text")
    }

    /**
     * Analyze a non-empty batch of texts on [Dispatchers.Default]. Fails if [texts] is empty or
     * contains any blank entry.
     */
    suspend fun analyzeBatch(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): List<Analysis> =
        withContext(Dispatchers.Default) {
            analyzeBatchBlocking(texts, threshold, docsPerForward, concurrent, spans, topSentences, backend, cpuFallback, waitForDevice)
        }

    /** Blocking variant of [analyzeBatch] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    fun analyzeBatchBlocking(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): List<Analysis> {
        validateOptions(threshold, docsPerForward, topSentences)
        require(texts.isNotEmpty()) { "texts must not be empty" }
        texts.forEachIndexed { index, text ->
            require(text.isNotBlank()) { "texts[$index] must not be empty or whitespace-only" }
        }
        val decoded =
            invokeAnalyzeEach(
                texts.toTypedArray(),
                threshold,
                docsPerForward,
                concurrent,
                spans,
                topSentences,
                backend,
                cpuFallback,
                waitForDevice,
            )
        return decoded.mapIndexed { index, analysis ->
            analysis ?: throw IsItSlopException("unexpected empty result for texts[$index]")
        }
    }

    /**
     * Analyze each text in [texts] on [Dispatchers.Default], returning `null` in place for blank
     * entries and an empty list when [texts] is empty.
     */
    suspend fun analyzeEach(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): List<Analysis?> =
        withContext(Dispatchers.Default) {
            analyzeEachBlocking(texts, threshold, docsPerForward, concurrent, spans, topSentences, backend, cpuFallback, waitForDevice)
        }

    /** Blocking variant of [analyzeEach] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    fun analyzeEachBlocking(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): List<Analysis?> {
        validateOptions(threshold, docsPerForward, topSentences)
        if (texts.isEmpty()) {
            return emptyList()
        }
        return invokeAnalyzeEach(
            texts.toTypedArray(),
            threshold,
            docsPerForward,
            concurrent,
            spans,
            topSentences,
            backend,
            cpuFallback,
            waitForDevice,
        )
    }

    /** Convenience shorthand returning only [Analysis.classification]. */
    suspend fun classify(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): Classification =
        withContext(Dispatchers.Default) {
            classifyBlocking(text, threshold, docsPerForward, concurrent, backend, cpuFallback, waitForDevice)
        }

    /** Blocking variant of [classify] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    fun classifyBlocking(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean = true,
        waitForDevice: Boolean = false,
    ): Classification =
        analyzeBlocking(
            text,
            threshold = threshold,
            docsPerForward = docsPerForward,
            concurrent = concurrent,
            backend = backend,
            cpuFallback = cpuFallback,
            waitForDevice = waitForDevice,
        ).classification

    private fun validateOptions(
        threshold: Float?,
        docsPerForward: Int?,
        topSentences: Int,
    ) {
        if (threshold != null) {
            requireValidThreshold(threshold)
        }
        if (docsPerForward != null) {
            require(docsPerForward >= 1) { "docsPerForward must be >= 1, got $docsPerForward" }
        }
        require(topSentences >= 0) { "topSentences must be >= 0, got $topSentences" }
    }

    private fun invokeAnalyzeEach(
        texts: Array<String>,
        threshold: Float?,
        docsPerForward: Int?,
        concurrent: Boolean?,
        spans: Boolean,
        topSentences: Int,
        backend: Backend?,
        cpuFallback: Boolean,
        waitForDevice: Boolean,
    ): List<Analysis?> {
        val bytes =
            runNative {
                NativeBridge.analyzeEach(
                    texts = texts,
                    hasThreshold = threshold != null,
                    threshold = threshold ?: 0f,
                    hasDocsPerForward = docsPerForward != null,
                    docsPerForward = docsPerForward ?: 0,
                    hasConcurrent = concurrent != null,
                    concurrent = concurrent ?: false,
                    spans = spans,
                    topSentences = topSentences,
                    backend = backend?.wire ?: Backend.Auto.wire,
                    cpuFallback = cpuFallback,
                    waitForDevice = waitForDevice,
                )
            }
        return decodeAnalysisBatch(bytes)
    }

    private inline fun <T> runNative(block: () -> T): T {
        NativeBridge.ensureLoaded()
        return try {
            block()
        } catch (err: IllegalStateException) {
            throw IsItSlopException(err.message ?: "native inference failed", err)
        }
    }
}

internal fun decodeAnalysisBatch(bytes: ByteArray): List<Analysis?> {
    val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    val count = buf.int
    val out = ArrayList<Analysis?>(count)
    repeat(count) {
        val present = buf.get().toInt()
        if (present == 0) {
            out.add(null)
        } else {
            out.add(decodeAnalysis(buf))
        }
    }
    return out
}

private fun decodeAnalysis(buf: ByteBuffer): Analysis {
    val aiProbability = buf.float
    val syntacticAiProbability = buf.float
    val lexicalAiProbability = buf.float
    val branchDisagreement = buf.float
    val classification =
        when (buf.get().toInt()) {
            0 -> Classification.Human
            1 -> Classification.Ai
            2 -> Classification.Mixed
            else -> Classification.Uncertain
        }
    val basis =
        when (buf.get().toInt()) {
            0 -> Basis.Score
            1 -> Basis.Spans
            2 -> Basis.Contradiction
            else -> Basis.Threshold
        }
    val strength =
        when (buf.get().toInt()) {
            0 -> Strength.Clear
            else -> Strength.Close
        }
    val flags = buf.get().toInt()
    val isShortText = (flags and 1) != 0
    val isMixedContent = (flags and 2) != 0
    val isTruncated = (flags and 4) != 0

    val numChunks = buf.int
    val rawDispersion = buf.float
    val chunkDispersion = if (rawDispersion.isNaN()) null else rawDispersion
    val tokenCount = buf.int
    val aiShare = buf.float
    val aiAssistedShare = buf.float
    val humanShare = buf.float
    val rawTokenAiMean = buf.float
    val rawThreshold = buf.float
    val threshold = if (rawThreshold.isNaN()) null else rawThreshold

    val chunksLen = buf.int
    val chunks =
        List(chunksLen) {
            Chunk(
                start = buf.int,
                end = buf.int,
                aiProbability = buf.float,
            )
        }

    val hasHotspots = buf.get().toInt() != 0
    val hotspotsLen = buf.int
    val hotspots =
        if (hasHotspots) {
            List(hotspotsLen) {
                val start = buf.int
                val end = buf.int
                val verdict =
                    when (buf.get().toInt()) {
                        0 -> Verdict.Human
                        1 -> Verdict.AiAssisted
                        else -> Verdict.Ai
                    }
                val tokens = buf.int
                val prob = buf.float
                Hotspot(start, end, verdict, tokens, prob)
            }
        } else {
            null
        }

    val topSentencesLen = buf.int
    val topAiSentences =
        List(topSentencesLen) {
            SentenceScore(
                start = buf.int,
                end = buf.int,
                tokens = buf.int,
                aiProbability = buf.float,
            )
        }

    // A primitive array behind a List view: no boxing per token, and content equality for the data class.
    val tokenProbabilities = FloatArray(buf.int) { buf.float }.asList()

    return Analysis(
        aiProbability = aiProbability,
        syntacticAiProbability = syntacticAiProbability,
        lexicalAiProbability = lexicalAiProbability,
        branchDisagreement = branchDisagreement,
        classification = classification,
        basis = basis,
        strength = strength,
        numChunks = numChunks,
        chunkDispersion = chunkDispersion,
        tokenCount = tokenCount,
        aiShare = aiShare,
        aiAssistedShare = aiAssistedShare,
        humanShare = humanShare,
        rawTokenAiMean = rawTokenAiMean,
        isShortText = isShortText,
        isMixedContent = isMixedContent,
        isTruncated = isTruncated,
        chunks = chunks,
        hotspots = hotspots,
        topAiSentences = topAiSentences,
        threshold = threshold,
        tokenProbabilities = tokenProbabilities,
    )
}
