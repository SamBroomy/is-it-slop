package io.github.sambroomy.isitslop

import java.nio.file.Files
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
                if (!loadBundled()) {
                    System.loadLibrary("is_it_slop_kotlin")
                }
                // Dropping the detector the library keeps between calls waits for any GPU warm-up.
                Runtime.getRuntime().addShutdownHook(Thread { releaseKeptDetector() })
                loaded.set(true)
            } catch (err: UnsatisfiedLinkError) {
                throw IsItSlopException(
                    "Could not load native library 'is_it_slop_kotlin' from bundled resources or " +
                        "java.library.path. On Android, depend on io.github.sambroomy:is-it-slop-android.",
                    err,
                )
            }
        }
    }

    private fun loadBundled(): Boolean {
        val resource = bundledResource() ?: return false
        val bytes =
            try {
                NativeBridge::class.java.classLoader
                    .getResourceAsStream(resource)
                    ?.use { it.readBytes() }
            } catch (_: Exception) {
                null
            } ?: return false
        val file =
            try {
                val dir = Files.createTempDirectory("is-it-slop-native")
                val path = dir.resolve(resource.substringAfterLast('/'))
                Files.write(path, bytes)
                Runtime.getRuntime().addShutdownHook(
                    Thread {
                        try {
                            Files.deleteIfExists(path)
                            Files.deleteIfExists(dir)
                        } catch (_: Exception) {
                            // Best-effort temporary file cleanup.
                        }
                    },
                )
                path
            } catch (_: Exception) {
                return false
            }
        return try {
            System.load(file.toAbsolutePath().toString())
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    private fun bundledResource(): String? {
        val os = System.getProperty("os.name").lowercase()
        val arch = System.getProperty("os.arch").lowercase()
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
        waitForDevice: Int,
    ): ByteArray

    @JvmStatic
    external fun releaseKeptDetector()

    @JvmStatic
    external fun warmUp(
        backend: String?,
        cpuFallback: Int,
        waitForDevice: Int,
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
    external fun mixedMinShare(): Float

    @JvmStatic
    external fun branchSplitGap(): Float
}
