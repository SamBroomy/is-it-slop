{
  description = "is-it-slop: detect AI-generated text";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    # `rust-version` can be newer than nixpkgs' rustc, so the package builds with the toolchain from rust-toolchain.toml.
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # Structural linter, not packaged in nixpkgs; built from upstream Cargo.lock.
    deslop-please = {
      url = "github:deterministic-machines/deslop-please";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
      deslop-please,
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
          deslopPlease = pkgs.rustPlatform.buildRustPackage {
            pname = "deslop-please";
            version = (fromTOML (builtins.readFile "${deslop-please}/Cargo.toml")).package.version;
            src = deslop-please;
            cargoLock.lockFile = "${deslop-please}/Cargo.lock";
            doCheck = false;
          };

          # Base tooling + file linters for every language; heavy build/test checks are in prek stages.
          basePackages = with pkgs; [
            rustup
            just
            uv
            pkg-config
            prek
            shellcheck
            actionlint
            zizmor
            nixfmt
            statix
            deadnix
            nixf
            tombi
            # Only its wrapped binary: as a plain input, yamllint's Python setup hook exports PYTHONPATH and
            # _PYTHON_SYSCONFIGDATA_NAME for Python 3.14, which make maturin name extensions cp314 in any venv.
            (pkgs.writeShellScriptBin "yamllint" ''exec ${pkgs.yamllint}/bin/yamllint "$@"'')
            yamlfmt
            rumdl
            oxlint
            oxfmt
            typescript
            ktlint
            clang-tools
            cppcheck
            cargo-shear
            cargo-nextest
            cargo-hack
            cargo-deny
            deslopPlease
          ];

          # The binding shells build native extensions and test binaries, so they carry their own C
          # compiler and linker; the default shell uses the host's (see `default` below).
          ccPackages = [ pkgs.stdenv.cc ];

          kotlinPackages = with pkgs; [
            jdk17
          ];

          jsPackages = with pkgs; [
            nodejs
            wasm-bindgen-cli
            wasm-tools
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
              echo "Installing missing Rust targets:$missing_targets"
              rustup target add $missing_targets
            fi
          '';

          # Cross C/C++ compilers for cross-target `cargo check` / tests on x86_64 Linux.
          # cc-rs looks for the target-prefixed compiler in C/C++ build scripts, not just rustc's target.
          crossShellHook =
            pkgs.lib.optionalString (pkgs.stdenv.hostPlatform.isLinux && pkgs.stdenv.hostPlatform.isx86_64)
              ''
                export CC_aarch64_unknown_linux_gnu="${pkgs.pkgsCross.aarch64-multiplatform.stdenv.cc}/bin/aarch64-unknown-linux-gnu-gcc"
                export CXX_aarch64_unknown_linux_gnu="${pkgs.pkgsCross.aarch64-multiplatform.stdenv.cc}/bin/aarch64-unknown-linux-gnu-g++"
                export AR_aarch64_unknown_linux_gnu="${pkgs.pkgsCross.aarch64-multiplatform.stdenv.cc}/bin/aarch64-unknown-linux-gnu-ar"
                export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="${pkgs.pkgsCross.aarch64-multiplatform.stdenv.cc}/bin/aarch64-unknown-linux-gnu-gcc"
                export CC_x86_64_unknown_linux_musl="${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-gcc"
                export CXX_x86_64_unknown_linux_musl="${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-g++"
                export AR_x86_64_unknown_linux_musl="${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-ar"
                export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-gcc"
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

          # Cross-target C/C++ toolchains are only needed when checking other triples; keep them out
          # of the everyday shells (large closure) and use `nix develop .#cross`.
          cross = pkgs.mkShellNoCC {
            packages = basePackages;
            shellHook = crossShellHook;
          };

          kotlin = pkgs.mkShellNoCC {
            packages = basePackages ++ ccPackages ++ kotlinPackages;
            JAVA_HOME = "${pkgs.jdk17.home}";
          };

          js = pkgs.mkShellNoCC {
            packages = basePackages ++ ccPackages ++ jsPackages;
            shellHook = checkRustTargetsHook "wasm32-unknown-unknown";
          };

          # Everything needed to build and test Rust, Python, C, Kotlin/JVM, JS/WASM, and JS/Node locally
          # without pulling the ~2 GB unfree Android SDK (`nix develop .#android` adds Android on top of `kotlin`).
          bindings = pkgs.mkShellNoCC {
            packages = basePackages ++ ccPackages ++ kotlinPackages ++ jsPackages;
            JAVA_HOME = "${pkgs.jdk17.home}";
            shellHook = checkRustTargetsHook "wasm32-unknown-unknown";
          };

          android = androidPkgs.mkShellNoCC {
            packages =
              basePackages
              ++ ccPackages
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
