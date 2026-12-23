#!/usr/bin/env bash
# Assemble the C library release archive for one target.
# Usage: c/scripts/package.sh <target> <version> <built-dir> <out-dir>
#   <built-dir> holds the libraries cargo built, e.g. target/x86_64-unknown-linux-gnu/dist
set -euo pipefail

target=$1
version=$2
built=$3
out=$4

root=$(cd "$(dirname "$0")/../.." && pwd)
name="is-it-slop-c-${version}-${target}"
stage="${out}/${name}"

rm -rf "$stage"
mkdir -p "$stage/include" "$stage/lib"
cp "$root/c/include/is_it_slop.h" "$stage/include/"
cp "$root/LICENSE" "$root/c/README.md" "$stage/"

copied=0
for lib in libis_it_slop_c.so libis_it_slop_c.dylib libis_it_slop_c.a \
  is_it_slop_c.dll is_it_slop_c.dll.lib is_it_slop_c.lib; do
  if [ -f "$built/$lib" ]; then
    cp "$built/$lib" "$stage/lib/"
    copied=$((copied + 1))
  fi
done
test "$copied" -ge 2 || { echo "no libraries found in $built" >&2; exit 1; }

# pkg-config is not a Windows convention: Windows users link `is_it_slop_c.dll.lib` (see README).
# The archive unpacks anywhere, so the prefix is relative to the .pc file, and the library
# directory goes on the runtime search path so a linked program finds the shared library.
# Libs.private is what `rustc --print native-static-libs` reports, plus `-lstdc++` on Linux glibc
# where release archives include CUDA/ROCm (`cubecl-llvm` links C++).
case "$target" in
  *windows*) ;;
  *)
    case "$target" in
      *linux-gnu*) private="Libs.private: -lstdc++ -lgcc_s -lutil -lrt -lpthread -lm -ldl" ;;
      *linux*) private="Libs.private: -lm -ldl -lpthread" ;;
      *darwin*) private="Libs.private: -framework Foundation -framework Security -framework Metal -framework QuartzCore -framework CoreGraphics -framework IOKit -framework CoreFoundation -lobjc -liconv -lm" ;;
      *) private="" ;;
    esac
    mkdir -p "$stage/lib/pkgconfig"
    {
      cat <<PC
prefix=\${pcfiledir}/../..
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: is-it-slop
Description: Detect AI-generated text (C ABI)
Version: ${version}
Libs: -L\${libdir} -Wl,-rpath,\${libdir} -lis_it_slop_c
PC
      [ -z "$private" ] || printf '%s\n' "$private"
      printf 'Cflags: -I%s\n' "\${includedir}"
    } > "$stage/lib/pkgconfig/is-it-slop.pc"
    ;;
esac

mkdir -p "$out"
case "$target" in
  *windows*)
    archive="${name}.zip"
    (cd "$out" && powershell.exe -NoProfile -Command "Compress-Archive -LiteralPath '${name}' -DestinationPath '${archive}' -Force")
    ;;
  *) archive="${name}.tar.gz"; tar -C "$out" -czf "$out/$archive" "$name" ;;
esac
(cd "$out" && { sha256sum "$archive" 2>/dev/null || shasum -a 256 "$archive"; } > "${archive}.sha256")
echo "$out/$archive"
