import com.vanniktech.maven.publish.AndroidSingleVariantLibrary
import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.SourcesJar

plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.maven.publish)
}

val repoRoot = rootDir.parentFile
val libraryVersion: String = Regex("""\[workspace\.package][^\[]*?\nversion\s*=\s*"([^"]+)"""")
    .find(repoRoot.resolve("Cargo.toml").readText())
    ?.groupValues?.get(1)
    ?: error("could not find [workspace.package] version in Cargo.toml")

val abis = listOf("arm64-v8a", "armeabi-v7a", "x86_64", "x86")
val rustJniLibs = layout.buildDirectory.dir("rustJniLibs")

android {
    namespace = "io.github.sambroomy.isitslop.android"
    compileSdk = 35

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    sourceSets["main"].java.srcDir("../core/src/main/kotlin")
    sourceSets["main"].jniLibs.srcDir(rustJniLibs)
}

val cargoNdk by tasks.registering(Exec::class) {
    workingDir = repoRoot
    val args = abis.flatMap { listOf("-t", it) } +
        listOf(
            "-o",
            rustJniLibs.get().asFile.path,
            "build",
            "--release",
            "-p",
            "is-it-slop-kotlin",
            "--features",
            "wgpu",
        )
    commandLine(listOf("cargo", "ndk") + args)
    inputs.files(fileTree(repoRoot.resolve("crates")) { include("**/*.rs", "**/Cargo.toml") })
    inputs.files(fileTree(rootDir.resolve("rust")) { include("**/*.rs", "Cargo.toml") })
    outputs.dir(rustJniLibs)
}

tasks.matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }
    .configureEach { dependsOn(cargoNdk) }

dependencies {
    implementation(libs.kotlinx.coroutines.core)
    implementation(libs.kotlinx.coroutines.android)
}

mavenPublishing {
    configure(
        AndroidSingleVariantLibrary(
            variant = "release",
            javadocJar = JavadocJar.None(),
            sourcesJar = SourcesJar.Sources(),
        )
    )
    coordinates("io.github.sambroomy", "is-it-slop-android", libraryVersion)
    if (providers.gradleProperty("signingInMemoryKey").isPresent) {
        publishToMavenCentral()
        signAllPublications()
    }
    pom {
        name.set("is-it-slop-android")
        description.set("Android AAR bundling native libraries for is-it-slop.")
        url.set("https://github.com/SamBroomy/is-it-slop")
        licenses {
            license {
                name.set("MIT License")
                url.set("https://opensource.org/licenses/MIT")
            }
        }
        developers {
            developer {
                id.set("SamBroomy")
                name.set("SamBroomy")
                url.set("https://github.com/SamBroomy")
            }
        }
        scm {
            url.set("https://github.com/SamBroomy/is-it-slop")
            connection.set("scm:git:https://github.com/SamBroomy/is-it-slop.git")
            developerConnection.set("scm:git:ssh://git@github.com/SamBroomy/is-it-slop.git")
        }
    }
}
