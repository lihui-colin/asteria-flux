#!/usr/bin/env bash
# Invoke from the repository root. Use a separate build for the Loyal patch.
set -euo pipefail
root=$(realpath -m "${1:-output/loyal6}")
runtime=$(realpath "${2:-data/models/LoyalAI/loyal-6gb/runtime}")
revision=1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c
patch_path="$runtime/llama-cpp-explicit-post.patch"
test "$(cat "$runtime/llama-cpp-base-commit.txt")" = "$revision"
echo "ca5c760cb0879a83279f9d0675892b1b8b9e0f7b62a736bb960a87f8784c39b6  $patch_path" | sha256sum -c -
src="$root/llama.cpp"
build="$root/runtime"
if [[ ! -e "$src" ]]; then
    git init "$src"
    git -C "$src" remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C "$src" fetch --depth 1 origin "$revision"
    git -C "$src" checkout --detach FETCH_HEAD
fi
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
if git -C "$src" apply --check --reverse "$patch_path" 2>/dev/null; then
    echo "Loyal patch already present"
else
    git -C "$src" apply --check "$patch_path"
    git -C "$src" apply "$patch_path"
fi
cmake -S "$src" -B "$build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-80}" \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j "${JOBS:-24}" --target llama-completion llama-perplexity llama-quantize llama-server llama-bench llama-batched-bench llama-tokenize
c++ -std=c++17 -O3 -shared -fPIC tools/ggml_dequant.cpp -I"$src/ggml/include" \
    -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml-base -o "$root/ggml_dequant.so.tmp"
mv "$root/ggml_dequant.so.tmp" "$root/ggml_dequant.so"
c++ -std=c++17 -O3 -DASTERIA_USE_LLAMA_BATCH_EXT \
    -DASTERIA_LLAMA_REVISION="\"$revision+explicit-post\"" tools/llama_reference.cpp \
    -I"$src/include" -I"$src/ggml/include" -L"$build/bin" -Wl,-rpath,"$build/bin" \
    -lllama -o "$root/llama_reference.tmp"
mv "$root/llama_reference.tmp" "$root/llama_reference"
