{
  description = "is-it-slop: detect AI-generated text";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    # `rust-version` can be newer than nixpkgs' rustc, so the package builds with the toolchain from rust-toolchain.toml.
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
      ...
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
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
      packages = forAllSystems (
        { system, pkgs }:
        let
          toolchain = (pkgs.extend rust-overlay.overlays.default).rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          rustPlatform = pkgs.makeRustPlatform {
            cargo = toolchain;
            rustc = toolchain;
          };
          workspace = (fromTOML (builtins.readFile ./Cargo.toml)).workspace.package;
          fs = pkgs.lib.fileset;
        in
        {
          default = self.packages.${system}.is-it-slop;
          is-it-slop = rustPlatform.buildRustPackage {
            pname = "is-it-slop";
            inherit (workspace) version;
            # Cargo needs every workspace member's manifest to load the workspace.
            src = fs.toSource {
              root = ./.;
              fileset = fs.unions [
                ./Cargo.toml
                ./Cargo.lock
                ./crates
                ./c/rust
                ./kotlin/rust
                ./js/wasm/rust
                ./js/node/rust
                ./python/is-it-slop/rust
                ./python/preprocessing/rust
              ];
            };
            cargoLock.lockFile = ./Cargo.lock;
            cargoBuildFlags = [
              "-p"
              "is-it-slop-cli"
            ];
            # CI runs the tests; the full workspace suite is slow.
            doCheck = false;
            meta = {
              inherit (workspace) description;
              homepage = workspace.repository;
              license = pkgs.lib.licenses.mit;
              mainProgram = "is-it-slop";
            };
          };
        }
      );

      apps = forAllSystems (
        { system, pkgs }:
        {
          default = {
            type = "app";
            program = pkgs.lib.getExe self.packages.${system}.default;
          };
        }
      );

      devShells = forAllSystems (
        { system, pkgs }:
        let
          # Base tooling + lightweight linters for every binding so pre-commit works in `default`.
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
            actionlint
            biome
            typescript
            ktlint
            clang-tools
            cppcheck
            wasm-tools
          ];

          kotlinPackages = with pkgs; [
            jdk17
          ];

          jsPackages = with pkgs; [
            nodejs
            wasm-bindgen-cli
            binaryen
          ];

          checkRustTargetsHook = targets: ''
            required_targets="${targets}"
            installed_targets="$(rustup target list --installed 2>/dev/null | tr '\n' ' ' || true)"
            missing_targets=""
            for target in $required_targets; do
              case " $installed_targets " in
                *" $target "*) ;;
                *) missing_targets="$missing_targets $target" ;;
              esac
            done
            if [ -n "$missing_targets" ]; then
              echo "Missing Rust targets; install with:"
              echo "  rustup target add$missing_targets"
            fi
          '';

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

          kotlin = pkgs.mkShellNoCC {
            packages = basePackages ++ kotlinPackages;
            JAVA_HOME = "${pkgs.jdk17.home}";
          };

          js = pkgs.mkShellNoCC {
            packages = basePackages ++ jsPackages;
            shellHook = checkRustTargetsHook "wasm32-unknown-unknown";
          };

          # Everything needed to build and test Rust, Python, C, Kotlin/JVM, JS/WASM, and JS/Node locally
          # without pulling the ~2 GB unfree Android SDK (`nix develop .#android` adds Android on top of `kotlin`).
          bindings = pkgs.mkShellNoCC {
            packages = basePackages ++ kotlinPackages ++ jsPackages;
            JAVA_HOME = "${pkgs.jdk17.home}";
            shellHook = checkRustTargetsHook "wasm32-unknown-unknown";
          };

          android = androidPkgs.mkShellNoCC {
            packages =
              basePackages
              ++ kotlinPackages
              ++ (with androidPkgs; [
                cargo-ndk
                androidSdk
              ]);

            JAVA_HOME = "${pkgs.jdk17.home}";
            ANDROID_HOME = androidSdkRoot;
            ANDROID_SDK_ROOT = androidSdkRoot;
            ANDROID_NDK_HOME = "${androidSdkRoot}/ndk/${ndkVersion}";
            GRADLE_OPTS = "-Dorg.gradle.project.android.aapt2FromMavenOverride=${androidSdkRoot}/build-tools/${buildToolsVersion}/aapt2";

            shellHook = checkRustTargetsHook "aarch64-linux-android armv7-linux-androideabi x86_64-linux-android i686-linux-android";
          };
        }
      );

      formatter = forAllSystems ({ pkgs, ... }: pkgs.nixfmt-tree);
    };
}
