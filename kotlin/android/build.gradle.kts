import com.vanniktech.maven.publish.AndroidSingleVariantLibrary
import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.SourcesJar
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.maven.publish)
}

val repoRoot = rootDir.parentFile
val libraryVersion: String =
    Regex("""\[workspace\.package][^\[]*?\nversion\s*=\s*"([^"]+)"""")
        .find(repoRoot.resolve("Cargo.toml").readText())
        ?.groupValues
        ?.get(1)
        ?: error("could not find [workspace.package] version in Cargo.toml")

// 32-bit ABIs are Flex-only: cubecl's `buildid` dependency hard-codes the 64-bit ELF header type and
// does not compile for 32-bit targets.
val gpuAbis = listOf("arm64-v8a", "x86_64")
val flexAbis = listOf("armeabi-v7a", "x86")
val rustJniLibs = layout.buildDirectory.dir("rustJniLibs")

// The MIT notice travels with the artifact as META-INF/LICENSE.
val licenseDir = layout.buildDirectory.dir("license")
val stageLicense by tasks.registering(Copy::class) {
    from(repoRoot.resolve("LICENSE"))
    into(licenseDir.map { it.dir("META-INF") })
}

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

    sourceSets["main"].java.srcDir("../core/src/main/kotlin")
    sourceSets["main"].jniLibs.srcDir(rustJniLibs)
    sourceSets["main"].resources.srcDir(files(licenseDir).builtBy(stageLicense))
}

kotlin {
    explicitApi()
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

fun registerCargoNdk(
    name: String,
    abis: List<String>,
    features: List<String>,
) = tasks.register<Exec>(name) {
    workingDir = repoRoot
    commandLine(
        listOf("cargo", "ndk") + abis.flatMap { listOf("-t", it) } +
            listOf("-o", rustJniLibs.get().asFile.path, "build", "--profile", "dist", "--locked", "-p", "is-it-slop-kotlin") +
            features.flatMap { listOf("--features", it) },
    )
    inputs.files(repoRoot.resolve("Cargo.toml"), repoRoot.resolve("Cargo.lock"))
    inputs.files(fileTree(repoRoot.resolve("crates")) { include("**/*.rs", "**/Cargo.toml") })
    inputs.files(fileTree(repoRoot.resolve("crates/is-it-slop-model")))
    inputs.files(fileTree(repoRoot.resolve("crates/is-it-slop-preprocessing/assets")))
    inputs.files(fileTree(rootDir.resolve("rust")) { include("**/*.rs", "Cargo.toml") })
    abis.forEach { abi -> outputs.dir(rustJniLibs.map { it.dir(abi) }) }
}

val cargoNdkGpu = registerCargoNdk("cargoNdkGpu", gpuAbis, listOf("wgpu"))
val cargoNdkFlex = registerCargoNdk("cargoNdkFlex", flexAbis, emptyList())

tasks
    .matching { (it.name.startsWith("process") && it.name.endsWith("JavaRes")) || it.name.endsWith("SourcesJar") }
    .configureEach { dependsOn(stageLicense) }

tasks
    .matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }
    .configureEach { dependsOn(cargoNdkGpu, cargoNdkFlex) }

dependencies {
    implementation(libs.kotlinx.coroutines.core)
    implementation(libs.kotlinx.coroutines.android)
}

mavenPublishing {
    configure(
        AndroidSingleVariantLibrary(
            variant = "release",
            javadocJar = JavadocJar.Empty(),
            sourcesJar = SourcesJar.Sources(),
        ),
    )
    coordinates("io.github.sambroomy", "is-it-slop-android", libraryVersion)
    if (providers.gradleProperty("signingInMemoryKey").isPresent) {
        publishToMavenCentral()
        signAllPublications()
    }
    pom {
        name.set("is-it-slop-android")
        description.set("Detect AI-generated text on Android.")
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
