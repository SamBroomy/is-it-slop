{
  description = "is-it-slop development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems =
        f:
        nixpkgs.lib.genAttrs systems (
          system:
          f {
            inherit system;
            pkgs = nixpkgs.legacyPackages.${system};
          }
        );
    in
    {
      devShells = forAllSystems (
        { system, pkgs }:
        let
          basePackages = with pkgs; [
            rustup
            just
            uv
            pkg-config
            taplo
            cargo-shear
            cargo-audit
            prek
            powershell
            shellcheck
          ];

          # Android SDK and NDK are unfree and ~2 GB, so keep them in an opt-in shell (`nix develop .#android`).
          androidPkgs = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              android_sdk.accept_license = true;
            };
          };
          ndkVersion = "27.0.12077973";
          buildToolsVersion = "35.0.0";
          androidComposition = androidPkgs.androidenv.composeAndroidPackages {
            platformVersions = [ "35" ];
            buildToolsVersions = [ buildToolsVersion ];
            includeNDK = true;
            ndkVersions = [ ndkVersion ];
          };
          androidSdk = androidComposition.androidsdk;
          androidSdkRoot = "${androidSdk}/libexec/android-sdk";
        in
        {
          # mkShellNoCC avoids injecting Nix's cc-wrapper/glibc over host CUDA and system linkers on non-NixOS Linux.
          default = pkgs.mkShellNoCC {
            packages = basePackages;
          };

          android = androidPkgs.mkShellNoCC {
            packages =
              basePackages
              ++ (with androidPkgs; [
                jdk17
                cargo-ndk
                androidSdk
              ]);

            JAVA_HOME = "${androidPkgs.jdk17.home}";
            ANDROID_HOME = androidSdkRoot;
            ANDROID_SDK_ROOT = androidSdkRoot;
            ANDROID_NDK_HOME = "${androidSdkRoot}/ndk/${ndkVersion}";
            GRADLE_OPTS = "-Dorg.gradle.project.android.aapt2FromMavenOverride=${androidSdkRoot}/build-tools/${buildToolsVersion}/aapt2";

            shellHook = ''
              required_targets="aarch64-linux-android armv7-linux-androideabi x86_64-linux-android i686-linux-android"
              installed_targets="$(rustup target list --installed 2>/dev/null | tr '\n' ' ' || true)"
              missing_targets=""
              for target in $required_targets; do
                case " $installed_targets " in
                  *" $target "*) ;;
                  *) missing_targets="$missing_targets $target" ;;
                esac
              done
              if [ -n "$missing_targets" ]; then
                echo "Missing Android Rust targets; install with:"
                echo "  rustup target add$missing_targets"
              fi
            '';
          };
        }
      );

      formatter = forAllSystems ({ pkgs, ... }: pkgs.nixfmt-tree);
    };
}
