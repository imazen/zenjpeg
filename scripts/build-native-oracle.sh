#!/usr/bin/env bash
# Test-only, SHA-256-pinned libjpeg-turbo. No oracle is linked into zenjpeg.
set -euo pipefail
root=${1:?oracle build directory required}
mkdir -p "$root"
if [[ ! -f "$root/turbo.tar.gz" ]]; then
  curl -fL --retry 3 https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.2.1/libjpeg-turbo-3.2.1.tar.gz -o "$root/turbo.tar.gz"
fi
echo "c27ad72a68da151177929aa969ae773a2da5ac2af9ce946079314fdac8cece7f  $root/turbo.tar.gz" | sha256sum -c -
if [[ ! -d "$root/libjpeg-turbo-3.2.1" ]]; then
  tar -xzf "$root/turbo.tar.gz" -C "$root"
fi
cmake -S "$root/libjpeg-turbo-3.2.1" -B "$root/build" -DENABLE_SHARED=OFF -DWITH_SIMD=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$root/build" --target cjpeg-static djpeg-static jpegtran-static --parallel 2
cc -Wall -Wextra -Werror -I"$root/build" -I"$root/libjpeg-turbo-3.2.1/src" zenjpeg/tests/support/native_components.c "$root/build/libjpeg.a" -lm -o "$root/build/native-components-oracle"
