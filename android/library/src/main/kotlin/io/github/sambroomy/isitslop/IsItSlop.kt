package io.github.sambroomy.isitslop

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Detect AI-generated text, entirely on device.
 *
 * ```
 * val prediction = IsItSlop.predict("Some text")      // suspend; safe from the main thread
 * if (prediction.classification == Classification.Ai) { ... }
 * ```
 *
 * Inference is CPU work. The `suspend` functions run on [Dispatchers.Default]; the `*Blocking`
 * variants run on the calling thread, so never call those from the main thread. The first call
 * loads the native library and the model, so it is slower; call [warmUp] early if that matters.
 *
 * All functions are thread safe and may run concurrently.
 */
object IsItSlop {
    /**
     * Calibrated probability at or above which a document reads as [Classification.Ai]
     * (fitted at 1% validation FPR).
     */
    val docAiThreshold: Float by lazy { guarded { NativeBridge.docAiThreshold() } }

    /**
     * Calibrated probability at or below which a document reads as [Classification.Human]
     * (fitted at 2% validation FNR).
     */
    val docHumanThreshold: Float by lazy { guarded { NativeBridge.docHumanThreshold() } }

    /** Version of the embedded model. */
    val modelVersion: String by lazy { guarded { NativeBridge.modelVersion() } }

    /** Load the native library and model now, so the first real call is fast. */
    suspend fun warmUp() = withContext(Dispatchers.Default) { warmUpBlocking() }

    /** Blocking [warmUp]. */
    fun warmUpBlocking() {
        predictBlocking("warm up")
    }

    /**
     * Predict a single [text].
     *
     * @throws IsItSlopException.EmptyInput if [text] is blank.
     * @throws IsItSlopException.Native if the native layer fails.
     */
    suspend fun predict(text: String): Prediction = withContext(Dispatchers.Default) { predictBlocking(text) }

    /** Blocking [predict]. Do not call from the main thread. */
    fun predictBlocking(text: String): Prediction =
        predictEachBlocking(listOf(text)).single() ?: throw IsItSlopException.EmptyInput()

    /**
     * Predict many texts at once. All or nothing: a blank text fails the whole call.
     * Use [predictEach] to get a result per text instead.
     *
     * @throws IsItSlopException.EmptyInput if [texts] is empty or any text is blank.
     */
    suspend fun predictAll(texts: List<String>): List<Prediction> =
        withContext(Dispatchers.Default) { predictAllBlocking(texts) }

    /** Blocking [predictAll]. Do not call from the main thread. */
    fun predictAllBlocking(texts: List<String>): List<Prediction> {
        if (texts.isEmpty() || texts.any { it.isBlank() }) throw IsItSlopException.EmptyInput()
        return predictEachBlocking(texts).map { it ?: throw IsItSlopException.EmptyInput() }
    }

    /**
     * Predict many texts at once, one result per text, in order. A blank text gives `null` at
     * its position instead of failing the others.
     */
    suspend fun predictEach(texts: List<String>): List<Prediction?> =
        withContext(Dispatchers.Default) { predictEachBlocking(texts) }

    /** Blocking [predictEach]. Do not call from the main thread. */
    fun predictEachBlocking(texts: List<String>): List<Prediction?> {
        if (texts.isEmpty()) return emptyList()
        val rows = guarded { NativeBridge.predictEach(texts.toTypedArray()) }
        return Prediction.fromRows(rows)
    }

    private inline fun <T> guarded(block: () -> T): T {
        NativeLibrary.ensureLoaded()
        return try {
            block()
        } catch (e: UnsatisfiedLinkError) {
            throw IsItSlopException.Native("native library does not match this version of the library", e)
        } catch (e: IllegalStateException) {
            // Thrown from native code, including caught Rust panics.
            throw IsItSlopException.Native(e.message ?: "native failure", e)
        }
    }
}

/** Four-way authorship verdict for a text. */
enum class Classification { Human, Ai, Mixed, Uncertain }

/** How firmly the evidence supports a [Classification]. */
enum class Strength {
    /** Well past the line that decided it, with the structure and word-choice signals agreeing
     * and enough text to score reliably. */
    Clear,

    /** Near the line that decided it, the two signals disagree, or the text is short.
     * Uncertain is always close. */
    Close,
}

/** The rule that produced a [Classification]. */
enum class Basis {
    /** The calibrated score against the Human and AI bands: Human, Ai or Uncertain. */
    Score,

    /** The sentence-level shares: substantial human and AI writing, or substantial AI-assisted
     * rewriting. Always Mixed, whatever the score. */
    Spans,

    /** The score reached the AI band but the sentences read strongly human. Always Uncertain. */
    Contradiction,
}

/**
 * Result of analysing one text.
 *
 * @property aiProbability Calibrated probability the text is AI-generated, in `0.0..1.0`.
 * @property classification Calibrated four-way verdict computed by the model.
 * @property basis The rule that produced [classification].
 * @property strength How firmly the evidence supports [classification].
 * @property numChunks Number of 256-token chunks the text produced (1 for short texts).
 * @property chunkDispersion Standard deviation of per-chunk AI probabilities; high values suggest
 *   mixed human and AI content. `null` for single-chunk texts.
 * @property tokenCount Number of tokens the model read.
 * @property aiShare Fraction of tokens that read as AI-written, in `0.0..1.0`.
 * @property humanShare Fraction of tokens that read as human-written.
 * @property aiAssistedShare Fraction of tokens decoded as AI-assisted; the three shares add up to 1.
 * @property isShortText Whether the text is short enough that its probability is less reliable.
 * @property isMixedContent Whether opposing token shares suggest a mix of human and AI writing.
 * @property isTruncated Whether the text exceeded the model's maximum chunk cap.
 */
data class Prediction(
    val aiProbability: Float,
    val classification: Classification,
    val basis: Basis,
    val strength: Strength,
    val numChunks: Int,
    val chunkDispersion: Float?,
    val tokenCount: Int,
    val aiShare: Float,
    val humanShare: Float,
    val aiAssistedShare: Float,
    val isShortText: Boolean = false,
    val isMixedContent: Boolean = false,
    val isTruncated: Boolean = false,
) {
    /** Probability the text is human-written. */
    val humanProbability: Float get() = 1f - aiProbability

    /**
     * Binary classification under an explicit [threshold] (in `0.0..1.0`): [Classification.Ai] if
     * [aiProbability] is at or above [threshold], else [Classification.Human].
     */
    fun classify(threshold: Float): Classification {
        require(threshold in 0f..1f) { "threshold must be in 0.0..1.0, got $threshold" }
        return if (aiProbability >= threshold) Classification.Ai else Classification.Human
    }

    internal companion object {
        /** Values per text in the native result; keep in sync with `STRIDE` in the Rust crate. */
        const val STRIDE = 8

        /** Decode the flat native result. A row of `NaN`s is a blank text. */
        fun fromRows(rows: FloatArray): List<Prediction?> {
            require(rows.size % STRIDE == 0) { "native result has unexpected length ${rows.size}" }
            return List(rows.size / STRIDE) { i ->
                val o = i * STRIDE
                if (rows[o].isNaN()) {
                    null
                } else {
                    val packed = rows[o + 7].toInt()
                    val classification = when (packed and 0x3) {
                        0 -> Classification.Human
                        1 -> Classification.Ai
                        2 -> Classification.Mixed
                        else -> Classification.Uncertain
                    }
                    val basis = when ((packed shr 5) and 0x3) {
                        0 -> Basis.Score
                        1 -> Basis.Spans
                        2 -> Basis.Contradiction
                        else -> error("native result has an unknown basis in $packed")
                    }
                    Prediction(
                        aiProbability = rows[o],
                        classification = classification,
                        basis = basis,
                        strength = if ((packed shr 7) and 0x1 == 0) Strength.Clear else Strength.Close,
                        numChunks = rows[o + 1].toInt(),
                        chunkDispersion = rows[o + 2].takeUnless { it.isNaN() },
                        tokenCount = rows[o + 3].toInt(),
                        aiShare = rows[o + 4],
                        humanShare = rows[o + 5],
                        aiAssistedShare = rows[o + 6],
                        isShortText = (packed and 4) != 0,
                        isMixedContent = (packed and 8) != 0,
                        isTruncated = (packed and 16) != 0,
                    )
                }
            }
        }
    }
}

/** Errors from [IsItSlop]. */
sealed class IsItSlopException(message: String, cause: Throwable? = null) : RuntimeException(message, cause) {
    /** The input was empty or blank. */
    class EmptyInput : IsItSlopException("Input text is empty")

    /** The native library failed to load or run. */
    class Native(message: String, cause: Throwable? = null) : IsItSlopException(message, cause)
}

internal object NativeLibrary {
    private val loadError: Throwable? by lazy {
        try {
            System.loadLibrary("is_it_slop_android")
            null
        } catch (e: UnsatisfiedLinkError) {
            e
        }
    }

    fun ensureLoaded() {
        loadError?.let { throw IsItSlopException.Native("could not load libis_it_slop_android.so", it) }
    }
}
