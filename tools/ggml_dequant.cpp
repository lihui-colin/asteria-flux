// Independent C dequantizer for validating gguf-py's decoding of actual blocks.
#include "ggml.h"
#include <cstring>
extern "C" int asteria_dequantize(int type, const void *src, float *dst, int64_t n) {
    if (type < 0 || type >= GGML_TYPE_COUNT) return 1;
    if (type == GGML_TYPE_F32) { std::memcpy(dst, src, n * sizeof(float)); return 0; }
    const auto *traits = ggml_get_type_traits(static_cast<ggml_type>(type));
    if (!traits || !traits->to_float || n % traits->blck_size != 0) return 2;
    traits->to_float(src, dst, n);
    return 0;
}
