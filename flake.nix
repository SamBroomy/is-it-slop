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
        "x86_64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        # mkShellNoCC avoids injecting Nix's cc-wrapper/glibc over host CUDA and system linkers on non-NixOS Linux.
        default = pkgs.mkShellNoCC {
          packages = with pkgs; [
            rustup
            just
            uv
            cmake
            ninja
            pkg-config
            taplo
            cargo-shear
            cargo-audit
            prek
          ];
        };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt-tree);
    };
}
