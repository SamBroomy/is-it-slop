package io.github.sambroomy.isitslop

import java.nio.file.Files

internal object NativeBridge {
    private const val LIBRARY = "is_it_slop_kotlin"

    // `lazy` retries after a failure, so a later call reports the load error again.
    private val loaded: Unit by lazy { load() }

    fun ensureLoaded() = loaded

    private fun load() {
        val bundledError =
            try {
                if (loadBundled()) return
                null
            } catch (err: Exception) {
                err
            } catch (err: UnsatisfiedLinkError) {
                err
            }
        try {
            System.loadLibrary(LIBRARY)
        } catch (err: UnsatisfiedLinkError) {
            throw IsItSlopException(
                "Could not load native library '$LIBRARY' from bundled resources or " +
                    "java.library.path. On Android, depend on io.github.sambroomy:is-it-slop-android.",
                err,
            ).apply { bundledError?.let(::addSuppressed) }
        }
    }

    /** Extract and load this platform's library from the JAR; `false` if the JAR has none. */
    private fun loadBundled(): Boolean {
        val resource = bundledResource() ?: return false
        val stream = NativeBridge::class.java.classLoader?.getResourceAsStream(resource) ?: return false
        val dir = Files.createTempDirectory("is-it-slop-native")
        val path = dir.resolve(resource.substringAfterLast('/'))
        // Deleted in reverse order of registration: the file, then its directory.
        dir.toFile().deleteOnExit()
        path.toFile().deleteOnExit()
        stream.use { Files.copy(it, path) }
        System.load(path.toAbsolutePath().toString())
        return true
    }

    private fun bundledResource(): String? {
        val os = System.getProperty("os.name")?.lowercase() ?: return null
        val arch = System.getProperty("os.arch")?.lowercase() ?: return null
        val platformOs =
            when {
                os.contains("linux") -> "linux"
                os.contains("mac") || os.contains("darwin") -> "macos"
                os.contains("win") -> "windows"
                else -> return null
            }
        val platformArch =
            when (arch) {
                "amd64", "x86_64" -> "x86_64"
                "aarch64", "arm64" -> "aarch64"
                else -> return null
            }
        val library =
            when (platformOs) {
                "linux" -> "libis_it_slop_kotlin.so"
                "macos" -> "libis_it_slop_kotlin.dylib"
                else -> "is_it_slop_kotlin.dll"
            }
        return "native/$platformOs-$platformArch/$library"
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
        backend: String?,
        cpuFallback: Int,
    ): ByteArray

    /** The index of the first blank text by the core's rule, or `-1`. */
    @JvmStatic
    external fun firstBlank(texts: Array<String>): Int

    @JvmStatic
    external fun warmUp(
        backend: String?,
        cpuFallback: Int,
    )

    @JvmStatic
    external fun backendInfo(backend: String?): String

    @JvmStatic
    external fun fallbackReport(backend: String?): ByteArray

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
    external fun minJudgedTokens(): Int

    @JvmStatic
    external fun mixedMinShare(): Float

    @JvmStatic
    external fun branchSplitGap(): Float
}
