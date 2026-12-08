// S42 step 1 (C17): smoke-test kernel for the shader library.
#include <metal_stdlib>
using namespace metal;

kernel void smoke_scale(device const float* a,
                        device float* out,
                        constant float& k,
                        uint idx [[thread_position_in_grid]]) {
    out[idx] = a[idx] * k;
}