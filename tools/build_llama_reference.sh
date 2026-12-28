#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 LLAMA_CPP_SOURCE OUTPUT_DIRECTORY" >&2
    exit 2
fi
llama_source=$(realpath "$1")
mkdir -p "$2"
reference_output=$(realpath "$2")
tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cmake -S "$llama_source" -B "$reference_output/build" \
    -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$reference_output/build" --target llama -j 12
llama_revision=$(git -C "$llama_source" rev-parse HEAD)
c++ -std=c++17 -O2 "$tools_dir/llama_reference.cpp" \
    "-DASTERIA_LLAMA_REVISION=\"$llama_revision\"" \
    -I"$llama_source/include" -I"$llama_source/ggml/include" \
    -L"$reference_output/build/bin" -Wl,-rpath,"$reference_output/build/bin" \
    -lllama -lggml -lggml-base -o "$reference_output/llama_reference"
c++ -std=c++17 -O2 -shared -fPIC "$tools_dir/ggml_dequant.cpp" \
    -I"$llama_source/ggml/include" -L"$reference_output/build/bin" \
    -Wl,-rpath,"$reference_output/build/bin" -lggml-base \
    -o "$reference_output/ggml_dequant.so"
echo "$llama_revision" > "$reference_output/llama_revision.txt"
