package io.github.sambroomy.isitslop

internal object NativeBridge {
    init {
        System.loadLibrary("is_it_slop_kotlin")
    }

    @JvmStatic
    external fun analyzeEach(
        texts: Array<String>,
        hasThreshold: Boolean,
        threshold: Float,
        spans: Boolean,
        topSentences: Int,
    ): ByteArray

    @JvmStatic
    external fun modelVersion(): String

    @JvmStatic
    external fun docAiThreshold(): Float

    @JvmStatic
    external fun docHumanThreshold(): Float

    @JvmStatic
    external fun shortTextWarningTokens(): Int

    @JvmStatic
    external fun mixedMinShare(): Float

    @JvmStatic
    external fun branchSplitGap(): Float
}
