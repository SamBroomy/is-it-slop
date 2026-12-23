package io.github.sambroomy.isitslop

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder

// Each enum's `wire` is its machine name, as in the CLI's JSON output and the other bindings.

/** Top-level four-way document classification. */
public enum class Classification(
    public val wire: String,
    /** Display label, such as `AI`. */
    public val label: String,
) {
    Human("human", "Human"),
    Ai("ai", "AI"),
    Mixed("mixed", "Mixed"),
    Uncertain("uncertain", "Uncertain"),
}

/** Which decision rule produced [Analysis.classification]. */
public enum class Basis(
    public val wire: String,
) {
    Score("score"),
    Spans("spans"),
    Contradiction("contradiction"),
    Threshold("threshold"),
    TooShort("too_short"),
}

/** Whether the classification cleared its decision boundary comfortably. */
public enum class Strength(
    public val wire: String,
) {
    Clear("clear"),
    Close("close"),
}

/** What a sentence-aligned [Span] reads as. */
public enum class SpanLabel(
    public val wire: String,
    /** Display label, such as `AI-assisted`. */
    public val label: String,
) {
    Human("human", "Human"),
    AiAssisted("ai_assisted", "AI-assisted"),
    Ai("ai", "AI"),
}

/** The backend and device a call with the given options runs on. */
public data class BackendInfo(
    /** The concrete backend; never [Backend.Auto]. */
    val backend: Backend,
    /** Device label, such as `flex` or `cuda:0`. */
    val device: String,
)

/** What the accelerator fallback did after a runtime device failure. */
public data class FallbackReport(
    /** The accelerator that failed. */
    val backend: Backend,
    /** Failed accelerator forward passes since the process started. */
    val failures: Long,
    /** Groups scored on Flex because of a failure or cooldown. */
    val cpuGroups: Long,
    /** Consecutive failures still blocking the accelerator; `0` means it recovered. */
    val consecutiveFailures: Int,
    /** First line of the most recent device error. */
    val lastError: String?,
    /** Milliseconds until the next accelerator probe while cooling down. */
    val retryInMs: Double?,
)

/** Score for a single sliding window covering `text.substring(start, end)` (UTF-16 offsets). */
public data class Chunk(
    val start: Int,
    val end: Int,
    val aiProbability: Float,
) {
    val humanProbability: Float
        get() = 1f - aiProbability
}

/** Contiguous sentence-aligned span carrying a [SpanLabel] (`text.substring(start, end)`). */
public data class Span(
    val start: Int,
    val end: Int,
    val label: SpanLabel,
    val tokens: Int,
    val aiProbability: Float,
)

/** Sentence ranked by its AI probability (`text.substring(start, end)`). */
public data class SentenceScore(
    val start: Int,
    val end: Int,
    val tokens: Int,
    val aiProbability: Float,
)

/** Inference backend selection. */
public enum class Backend(
    public val wire: String,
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

/**
 * How much of a too-long text the model read, always from its start.
 *
 * The character counts are Unicode code points, not UTF-16 code units, so they are smaller than
 * [String.length] when the text has characters outside the Basic Multilingual Plane such as emoji.
 */
public data class Truncation(
    val tokensRead: Int,
    val charsRead: Int,
    val charsTotal: Int,
)

/** Full result of analyzing a document with [IsItSlop]. */
public data class Analysis(
    val aiProbability: Float,
    val structureAiProbability: Float,
    val wordChoiceAiProbability: Float,
    val branchGap: Float,
    val classification: Classification,
    val basis: Basis,
    val strength: Strength,
    val chunkCount: Int,
    val chunkDispersion: Float?,
    val tokenCount: Int,
    val aiShare: Float,
    val aiAssistedShare: Float,
    val humanShare: Float,
    val rawTokenAiMean: Float,
    val isShortText: Boolean,
    val isMixedContent: Boolean,
    val isTruncated: Boolean,
    /** The part of the text the model read, or `null` unless [isTruncated]. */
    val truncation: Truncation?,
    val chunks: List<Chunk>,
    val spans: List<Span>?,
    val topAiSentences: List<SentenceScore>,
    /** The `threshold` the analysis was made with, or `null` for the four-way bands. */
    val threshold: Float?,
    /** Per-token CRF AI probabilities, [tokenCount] long. */
    val tokenProbabilities: List<Float>,
) {
    val humanProbability: Float
        get() = 1f - aiProbability

    /**
     * Binary classification at [threshold] (`Ai` if `aiProbability >= threshold`, else `Human`), without running the model again.
     *
     * @throws IllegalArgumentException if [threshold] is outside `[0.0, 1.0]`.
     */
    public fun classificationAt(threshold: Float): Classification = if (isAiAt(threshold)) Classification.Ai else Classification.Human

    /**
     * Whether [aiProbability] reaches [threshold].
     *
     * @throws IllegalArgumentException if [threshold] is outside `[0.0, 1.0]`.
     */
    public fun isAiAt(threshold: Float): Boolean {
        requireValidThreshold(threshold)
        return aiProbability >= threshold
    }
}

internal fun requireValidThreshold(threshold: Float) {
    require(threshold.isFinite() && threshold in 0f..1f) {
        "threshold must be in [0.0, 1.0], got $threshold"
    }
}

/** Raised when the native inference layer fails unexpectedly. */
public class IsItSlopException(
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

/**
 * On-device AI text detector backed by an embedded Rust/Burn model.
 *
 * The native model loads lazily on first inference (or ahead of time via [warmUp]) and is safe
 * to call from multiple threads concurrently. There is no detector instance: options are passed
 * on each call, and `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK` are read on each call where
 * `backend` and `cpuFallback` are `null`. All string offsets in [Chunk], [Span], and
 * [SentenceScore] are UTF-16 code units, matching [String.substring].
 */
public object IsItSlop {
    @JvmStatic public val MODEL_VERSION: String by lazy { runNative { NativeBridge.modelVersion() } }

    @JvmStatic public val DOC_AI_THRESHOLD: Float by lazy { runNative { NativeBridge.docAiThreshold() } }

    @JvmStatic public val DOC_HUMAN_THRESHOLD: Float by lazy { runNative { NativeBridge.docHumanThreshold() } }

    @JvmStatic public val SHORT_TEXT_WARNING_TOKENS: Int by lazy { runNative { NativeBridge.shortTextWarningTokens() } }

    /** Below this many tokens the default classification is [Classification.Uncertain] with [Basis.TooShort]. */
    @JvmStatic public val MIN_JUDGED_TOKENS: Int by lazy { runNative { NativeBridge.minJudgedTokens() } }

    @JvmStatic public val MIXED_MIN_SHARE: Float by lazy { runNative { NativeBridge.mixedMinShare() } }

    @JvmStatic public val BRANCH_SPLIT_GAP: Float by lazy { runNative { NativeBridge.branchSplitGap() } }

    /** The inference backends this build can run on this host. */
    @JvmStatic
    public fun availableBackends(): List<Backend> =
        runNative {
            NativeBridge
                .availableBackends()
                .split(',')
                .map(::backendOf)
        }

    /**
     * The backend and device a call with [backend] runs on; `null` reads `IS_IT_SLOP_BACKEND`, else `Auto`.
     *
     * @throws IllegalArgumentException if [backend] is unavailable in this build.
     */
    @JvmStatic
    @JvmOverloads
    public fun backendInfo(backend: Backend? = null): BackendInfo =
        runNative {
            val (name, device) = NativeBridge.backendInfo(backend?.wire).split('\n', limit = 2)
            BackendInfo(backendOf(name), device)
        }

    /**
     * What the accelerator fallback has done in this process for [backend], or `null` if its device has not failed.
     *
     * @throws IllegalArgumentException if [backend] is unavailable in this build.
     */
    @JvmStatic
    @JvmOverloads
    public fun fallbackReport(backend: Backend? = null): FallbackReport? =
        decodeFallbackReport(runNative { NativeBridge.fallbackReport(backend?.wire) })

    /**
     * Prepare the model for [backend] on [Dispatchers.Default], waiting until an accelerator is ready.
     *
     * @throws IllegalArgumentException if [backend] is unavailable in this build.
     * @throws IsItSlopException if the accelerator fails to initialise.
     */
    public suspend fun warmUp(
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
    ): Unit = withContext(Dispatchers.Default) { warmUpBlocking(backend, cpuFallback) }

    /**
     * Blocking variant of [warmUp] for non-coroutine callers.
     */
    @JvmStatic
    @JvmOverloads
    public fun warmUpBlocking(
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
    ) {
        runNative { NativeBridge.warmUp(backend?.wire, triState(cpuFallback)) }
    }

    /**
     * Analyze a single document on [Dispatchers.Default].
     *
     * [docsPerForward] and [concurrent] tune batch scheduling (`null` keeps the library default); they change speed, never results. Set [cpuFallback] to `false` to fail instead of falling back to Flex after a runtime accelerator failure. Left `null`, [backend] and [cpuFallback] read `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK`, then default to `Auto` and `true`; `Auto` scores each call on Flex or the device, whichever it predicts is faster, and naming a device always uses it.
     *
     * @throws IllegalArgumentException if [text] is blank, [threshold] is outside `[0.0, 1.0]`,
     *   [docsPerForward] is below 1, [topSentences] is negative, or [backend] is unavailable.
     * @throws IsItSlopException if the accelerator fails and cannot fall back to Flex.
     */
    public suspend fun analyze(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
    ): Analysis =
        withContext(Dispatchers.Default) {
            analyzeBlocking(text, threshold, docsPerForward, concurrent, backend, cpuFallback, spans, topSentences)
        }

    /** Blocking variant of [analyze] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    public fun analyzeBlocking(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
    ): Analysis {
        validateOptions(threshold, docsPerForward, topSentences)
        val results =
            invokeAnalyzeEach(
                arrayOf(text),
                threshold,
                docsPerForward,
                concurrent,
                backend,
                cpuFallback,
                spans,
                topSentences,
            )
        // The core decides what is blank, so a `null` result is the blank text.
        return requireNotNull(results.single()) { "text must not be empty or whitespace-only" }
    }

    /**
     * Analyze a non-empty batch of texts on [Dispatchers.Default]. Fails with [IllegalArgumentException]
     * if [texts] is empty or contains any blank entry.
     */
    public suspend fun analyzeBatch(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
    ): List<Analysis> =
        withContext(Dispatchers.Default) {
            analyzeBatchBlocking(texts, threshold, docsPerForward, concurrent, backend, cpuFallback, spans, topSentences)
        }

    /** Blocking variant of [analyzeBatch] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    public fun analyzeBatchBlocking(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
    ): List<Analysis> {
        validateOptions(threshold, docsPerForward, topSentences)
        require(texts.isNotEmpty()) { "texts must not be empty" }
        // Validate backend availability and IS_IT_SLOP_* env vars before rejecting blank text.
        invokeAnalyzeEach(
            emptyArray(),
            threshold,
            docsPerForward,
            concurrent,
            backend,
            cpuFallback,
            spans = false,
            topSentences = 0,
        )
        // Refuse a blank text before any text is scored; the core's rule says which is blank.
        val blank = runNative { NativeBridge.firstBlank(texts.toTypedArray()) }
        require(blank < 0) { "texts[$blank] is blank; use analyzeEach to keep blank texts as null" }
        val decoded =
            invokeAnalyzeEach(
                texts.toTypedArray(),
                threshold,
                docsPerForward,
                concurrent,
                backend,
                cpuFallback,
                spans,
                topSentences,
            )
        return decoded.mapIndexed { index, analysis ->
            requireNotNull(analysis) { "texts[$index] must not be empty or whitespace-only" }
        }
    }

    /**
     * Analyze each text in [texts] on [Dispatchers.Default], returning `null` in place for blank
     * entries and an empty list when [texts] is empty. A device error (with `cpuFallback = false`)
     * fails the whole call.
     */
    public suspend fun analyzeEach(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
    ): List<Analysis?> =
        withContext(Dispatchers.Default) {
            analyzeEachBlocking(texts, threshold, docsPerForward, concurrent, backend, cpuFallback, spans, topSentences)
        }

    /** Blocking variant of [analyzeEach] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    public fun analyzeEachBlocking(
        texts: List<String>,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
        spans: Boolean = false,
        topSentences: Int = 0,
    ): List<Analysis?> {
        validateOptions(threshold, docsPerForward, topSentences)
        return invokeAnalyzeEach(
            texts.toTypedArray(),
            threshold,
            docsPerForward,
            concurrent,
            backend,
            cpuFallback,
            spans,
            topSentences,
        )
    }

    /** Convenience shorthand returning only [Analysis.classification]. */
    public suspend fun classify(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
    ): Classification =
        withContext(Dispatchers.Default) {
            classifyBlocking(text, threshold, docsPerForward, concurrent, backend, cpuFallback)
        }

    /** Blocking variant of [classify] for non-coroutine and Java callers. */
    @JvmStatic
    @JvmOverloads
    public fun classifyBlocking(
        text: String,
        threshold: Float? = null,
        docsPerForward: Int? = null,
        concurrent: Boolean? = null,
        backend: Backend? = null,
        cpuFallback: Boolean? = null,
    ): Classification =
        analyzeBlocking(
            text,
            threshold = threshold,
            docsPerForward = docsPerForward,
            concurrent = concurrent,
            backend = backend,
            cpuFallback = cpuFallback,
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
            require(docsPerForward >= 1) { "docsPerForward must be an integer of at least 1, got $docsPerForward" }
        }
        require(topSentences >= 0) { "topSentences must be >= 0, got $topSentences" }
    }

    private fun invokeAnalyzeEach(
        texts: Array<String>,
        threshold: Float?,
        docsPerForward: Int?,
        concurrent: Boolean?,
        backend: Backend?,
        cpuFallback: Boolean?,
        spans: Boolean,
        topSentences: Int,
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
                    backend = backend?.wire,
                    cpuFallback = triState(cpuFallback),
                )
            }
        return decodeAnalysisBatch(bytes)
    }

    /** JNI tri-state: `-1` unset, `0` false, `1` true. */
    private fun triState(value: Boolean?): Int =
        when (value) {
            null -> -1
            false -> 0
            true -> 1
        }

    private fun backendOf(wire: String): Backend =
        Backend.entries.firstOrNull { it.wire == wire }
            ?: throw IsItSlopException("native library reported an unknown backend '$wire'")

    private fun decodeFallbackReport(bytes: ByteArray): FallbackReport? {
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.get().toInt() == 0) {
            return null
        }
        val backend = backendOf(buf.readString())
        val failures = buf.long
        val cpuGroups = buf.long
        val consecutiveFailures = buf.int
        val retryInMs = buf.double.takeUnless { it.isNaN() }
        val hasError = buf.get().toInt() != 0
        val lastError = buf.readString().takeIf { hasError }
        return FallbackReport(backend, failures, cpuGroups, consecutiveFailures, lastError, retryInMs)
    }

    private fun ByteBuffer.readString(): String {
        val bytes = ByteArray(int)
        get(bytes)
        return bytes.toString(Charsets.UTF_8)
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
    val structureAiProbability = buf.float
    val wordChoiceAiProbability = buf.float
    val branchGap = buf.float
    val classification =
        when (buf.get().toInt()) {
            0 -> Classification.Human
            1 -> Classification.Ai
            2 -> Classification.Mixed
            3 -> Classification.Uncertain
            else -> error("unknown classification code")
        }
    val basis =
        when (buf.get().toInt()) {
            0 -> Basis.Score
            1 -> Basis.Spans
            2 -> Basis.Contradiction
            3 -> Basis.Threshold
            4 -> Basis.TooShort
            else -> error("unknown basis code")
        }
    val strength =
        when (buf.get().toInt()) {
            0 -> Strength.Clear
            1 -> Strength.Close
            else -> error("unknown strength code")
        }
    val flags = buf.get().toInt()
    val isShortText = (flags and 1) != 0
    val isMixedContent = (flags and 2) != 0
    val isTruncated = (flags and 4) != 0

    val chunkCount = buf.int
    val rawDispersion = buf.float
    val chunkDispersion = if (rawDispersion.isNaN()) null else rawDispersion
    val tokenCount = buf.int
    val aiShare = buf.float
    val aiAssistedShare = buf.float
    val humanShare = buf.float
    val rawTokenAiMean = buf.float
    val rawThreshold = buf.float
    val threshold = if (rawThreshold.isNaN()) null else rawThreshold
    val truncation =
        if (isTruncated) {
            Truncation(tokensRead = buf.int, charsRead = buf.int, charsTotal = buf.int)
        } else {
            null
        }

    val chunksLen = buf.int
    val chunks =
        List(chunksLen) {
            Chunk(
                start = buf.int,
                end = buf.int,
                aiProbability = buf.float,
            )
        }

    val hasSpans = buf.get().toInt() != 0
    val spansLen = buf.int
    val spans =
        if (hasSpans) {
            List(spansLen) {
                val start = buf.int
                val end = buf.int
                val label =
                    when (buf.get().toInt()) {
                        0 -> SpanLabel.Human
                        1 -> SpanLabel.AiAssisted
                        2 -> SpanLabel.Ai
                        else -> error("unknown span label code")
                    }
                val tokens = buf.int
                val prob = buf.float
                Span(start, end, label, tokens, prob)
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
        structureAiProbability = structureAiProbability,
        wordChoiceAiProbability = wordChoiceAiProbability,
        branchGap = branchGap,
        classification = classification,
        basis = basis,
        strength = strength,
        chunkCount = chunkCount,
        chunkDispersion = chunkDispersion,
        tokenCount = tokenCount,
        aiShare = aiShare,
        aiAssistedShare = aiAssistedShare,
        humanShare = humanShare,
        rawTokenAiMean = rawTokenAiMean,
        isShortText = isShortText,
        isMixedContent = isMixedContent,
        isTruncated = isTruncated,
        truncation = truncation,
        chunks = chunks,
        spans = spans,
        topAiSentences = topAiSentences,
        threshold = threshold,
        tokenProbabilities = tokenProbabilities,
    )
}
