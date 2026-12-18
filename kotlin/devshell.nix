# Tools for the Kotlin bindings (`just kotlin::*`), added on top of the base shell by flake.nix.
# `jvm` covers the host JNI library and Gradle tests; `android` adds the SDK, NDK and cargo-ndk.
{
  nixpkgs,
  pkgs,
  system,
  rustTargetsHook,
}:
let
  # Android SDK and NDK are unfree and ~2 GB, so they stay in the opt-in `android` shell.
  androidPkgs = import nixpkgs {
    inherit system;
    config = {
      allowUnfree = true;
      android_sdk.accept_license = true;
    };
  };
  ndkVersion = "27.0.12077973";
  buildToolsVersion = "35.0.0";
  androidSdk =
    (androidPkgs.androidenv.composeAndroidPackages {
      platformVersions = [ "35" ];
      buildToolsVersions = [ buildToolsVersion ];
      includeNDK = true;
      ndkVersions = [ ndkVersion ];
    }).androidsdk;
  androidSdkRoot = "${androidSdk}/libexec/android-sdk";
  jvm = {
    packages = [ pkgs.jdk17 ];
    env.JAVA_HOME = "${pkgs.jdk17.home}";
    shellHook = "";
  };
in
{
  inherit jvm;

  android = {
    packages = jvm.packages ++ [
      androidPkgs.cargo-ndk
      androidSdk
    ];
    env = jvm.env // {
      ANDROID_HOME = androidSdkRoot;
      ANDROID_SDK_ROOT = androidSdkRoot;
      ANDROID_NDK_HOME = "${androidSdkRoot}/ndk/${ndkVersion}";
      GRADLE_OPTS = "-Dorg.gradle.project.android.aapt2FromMavenOverride=${androidSdkRoot}/build-tools/${buildToolsVersion}/aapt2";
    };
    shellHook = rustTargetsHook "aarch64-linux-android armv7-linux-androideabi x86_64-linux-android i686-linux-android";
  };
}
