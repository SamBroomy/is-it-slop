#!/bin/sh
# Usage: in-shell.sh <flake-shell> <tool|env:VAR>[,...] <command> [args...]
# Runs the command directly when every tool is on PATH and every `env:VAR` is set (inside the right dev shell, or on CI
# where setup actions provide them); otherwise runs it in `nix develop .#<flake-shell>`.
set -eu

shell=$1
tools=$2
shift 2

missing=""
for tool in $(echo "$tools" | tr ',' ' '); do
    case $tool in
        env:*) printenv "${tool#env:}" >/dev/null || missing="$missing ${tool#env:}" ;;
        *) command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool" ;;
    esac
done

if [ -z "$missing" ]; then
    exec "$@"
fi

root=$(cd "$(dirname "$0")/.." && pwd)
echo "in-shell: missing${missing}; running in nix develop .#${shell}" >&2
exec nix develop "$root#$shell" -c "$@"
