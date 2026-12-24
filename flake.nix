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
              description = "Detect AI-generated text from the command line.";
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
          pkgsRust = pkgs.extend rust-overlay.overlays.default;
          # Pinned nightly rustfmt for rustfmt.toml's unstable options, shared by hooks, editors and CI.
          # Keep the date equal to `nightly` in crates/rust.just.
          nightlyRustfmt = pkgsRust.rust-bin.nightly."2026-12-11".rustfmt;

          deslopPlease = pkgs.rustPlatform.buildRustPackage {
            pname = "deslop-please";
            version = (fromTOML (builtins.readFile "${deslop-please}/Cargo.toml")).package.version;
            src = deslop-please;
            cargoLock.lockFile = "${deslop-please}/Cargo.lock";
            doCheck = false;
          };

          # Base tooling + file linters for every language; heavy build/test checks are in prek stages.
          basePackages = with pkgs; [
            nightlyRustfmt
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
            typos
            cargo-shear
            cargo-nextest
            cargo-hack
            cargo-deny
            deslopPlease
          ];

          # The Android shell carries its own C compiler and linker; the others use the host's.
          ccPackages = [ pkgs.stdenv.cc ];

          # Per-module tools live next to each module's justfile.
          rustTargetsHook = import ./nix/rust-targets.nix;
          js = import ./js/devshell.nix { inherit pkgs rustTargetsHook; };
          kotlin = import ./kotlin/devshell.nix {
            inherit
              nixpkgs
              pkgs
              system
              rustTargetsHook
              ;
          };

          # mkShellNoCC avoids injecting Nix's cc-wrapper/glibc over host CUDA and system linkers on non-NixOS Linux.
          mkShell =
            {
              packages ? [ ],
              env ? { },
              shellHook ? "",
            }:
            pkgs.mkShellNoCC {
              inherit shellHook;
              env = {
                RUSTFMT = "${nightlyRustfmt}/bin/rustfmt";
              }
              // env;
              packages = basePackages ++ packages;
            };
        in
        {
          # Every module but Android: the JDK, Node and WASM tools cost ~0.7 GB and let editors and
          # every `just` recipe find them without switching shells.
          default = mkShell {
            packages = kotlin.jvm.packages ++ js.packages;
            inherit (kotlin.jvm) env;
            inherit (js) shellHook;
          };

          # Cross-target C/C++ toolchains are only needed when checking other triples; keep them out
          # of the everyday shells (large closure) and use `nix develop .#cross`.
          cross = mkShell { shellHook = import ./nix/cross.nix { inherit pkgs; }; };

          # The ~2 GB unfree Android SDK and NDK; `just kotlin::build-aar` enters it when needed.
          android = mkShell {
            packages = ccPackages ++ kotlin.android.packages;
            inherit (kotlin.android) env shellHook;
          };
        }
      );

      formatter = forAllSystems ({ pkgs, ... }: pkgs.nixfmt-tree);
    };
}
