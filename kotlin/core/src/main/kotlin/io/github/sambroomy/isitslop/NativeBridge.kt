package io.github.sambroomy.isitslop

import java.util.concurrent.atomic.AtomicBoolean

internal object NativeBridge {
    private val loaded = AtomicBoolean(false)

    fun ensureLoaded() {
        if (loaded.get()) {
            return
        }
        synchronized(this) {
            if (loaded.get()) {
                return
            }
            try {
                System.loadLibrary("is_it_slop_kotlin")
                loaded.set(true)
            } catch (err: UnsatisfiedLinkError) {
                throw IsItSlopException(
                    "Could not load native library 'is_it_slop_kotlin'. " +
                        "On JVM, pass -Djava.library.path pointing to the directory containing " +
                        "libis_it_slop_kotlin; on Android, depend on io.github.sambroomy:is-it-slop-android.",
                    err,
                )
            }
        }
    }

    @JvmStatic
    external fun analyzeEach(
        texts: Array<String>,
        hasThreshold: Boolean,
        threshold: Float,
        hasDocsPerForward: Boolean,
        docsPerForward: Int,
        hasConcurrent: Boolean,
        concurrent: Boolean,
        spans: Boolean,
        topSentences: Int,
        backend: String,
        cpuFallback: Boolean,
        waitForDevice: Boolean,
    ): ByteArray

    @JvmStatic
    external fun warmUp()

    @JvmStatic
    external fun availableBackends(): String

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
