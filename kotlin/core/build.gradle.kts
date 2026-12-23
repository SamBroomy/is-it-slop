import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.KotlinJvm
import com.vanniktech.maven.publish.SourcesJar

plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.maven.publish)
}

val repoRoot = rootDir.parentFile
val libraryVersion: String =
    Regex("""\[workspace\.package][^\[]*?\nversion\s*=\s*"([^"]+)"""")
        .find(repoRoot.resolve("Cargo.toml").readText())
        ?.groupValues
        ?.get(1)
        ?: error("could not find [workspace.package] version in Cargo.toml")

kotlin {
    jvmToolchain(17)
    explicitApi()
}

// The MIT notice travels with the artifact as META-INF/LICENSE.
val licenseDir = layout.buildDirectory.dir("license")
val stageLicense by tasks.registering(Copy::class) {
    from(repoRoot.resolve("LICENSE"))
    into(licenseDir.map { it.dir("META-INF") })
}
kotlin.sourceSets["main"].resources.srcDir(files(licenseDir).builtBy(stageLicense))

// Release packaging stages per-platform native libraries under native/<os>-<arch>/.
providers.gradleProperty("isItSlopNativeDir").orNull?.let { dir ->
    kotlin.sourceSets["main"].resources.srcDir(file(dir))
}

val cargoBuildHost by tasks.registering(Exec::class) {
    workingDir = repoRoot
    commandLine("cargo", "build", "--release", "-p", "is-it-slop-kotlin")
}

tasks.withType<Test>().configureEach {
    dependsOn(cargoBuildHost)
    systemProperty("java.library.path", repoRoot.resolve("target/release").path)
}

dependencies {
    implementation(libs.kotlinx.coroutines.core)
    testImplementation(libs.kotlin.test)
}

mavenPublishing {
    configure(
        KotlinJvm(
            javadocJar = JavadocJar.Empty(),
            sourcesJar = SourcesJar.Sources(),
        ),
    )
    coordinates("io.github.sambroomy", "is-it-slop", libraryVersion)
    if (providers.gradleProperty("signingInMemoryKey").isPresent) {
        publishToMavenCentral()
        signAllPublications()
    }
    pom {
        name.set("is-it-slop")
        description.set("Detect AI-generated text with a small model embedded in the package.")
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
