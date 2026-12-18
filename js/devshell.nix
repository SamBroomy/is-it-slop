# Tools for the JS bindings (`just js::*`), added on top of the base shell by flake.nix.
{ pkgs, rustTargetsHook }:
{
  packages = with pkgs; [
    nodejs
    wasm-bindgen-cli
    wasm-tools
  ];
  shellHook = rustTargetsHook "wasm32-unknown-unknown";
}
