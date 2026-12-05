#include <metal_stdlib>
using namespace metal;

// Metal counterpart of ../cuda/src/ldmatrix-mma.cu.
//
// One simdgroup (32 threads, lika a warp in cuda) computes
//
//   C (16 x 8, float) = A (16 x 32, half) * B (32 x 8, half)
//
// with the same three operations that ggml-metal's kernel_mul_mm uses
// (ggml/src/ggml-metal/kernels/mul_mm.metal):
//
//   simdgroup_load                  (like ldmatrix / load_ldmatrix in CUDA)
//   simdgroup_multiply_accumulate   (like mma.sync)
//   simdgroup_store                 (like the per lane C stores in CUDA)
//
// Differences from CUDA's int8 mma.sync m16n8k32:
//   - Apple has only one shape: 8 x 8 x 8. So the 16 x 8 C tile is two 8x8
//     matrices (rows 0..7 and rows 8..15) and K=32 takes 4 steps of 8.
//   - No int8 tensor op: the types are half/float (and bfloat). ggml-metal
//     dequantizes q4_K to half in threadgroup memory, then does the matmul in
//     half with float accumulators.
//   - simdgroup_matrix is an opaque type. simdgroup_load takes ONE base pointer
//     and a stride for the whole simdgroup; there is no per lane address
//     like xs in the CUDA example.
//
// Input values encode where they came from (all exact in half):
//   A[r][k] = 100*r + k     e.g.  905 = row 9, k 5
//   B[k][j] =  10*k + j     e.g.  317 = k 31, col 7

constant constexpr int M = 16;  // rows of A and C
constant constexpr int N = 8;   // cols of B and C
constant constexpr int K = 32;  // shared dimension

// Per lane dump: 2 elements each of a0, a1, b (first k step) and c0, c1 (final).
constant constexpr int NREGS = 10;

kernel void simdgroup_mma(
        device const half  * gA    [[buffer(0)]],  // row-major M x K
        device const half  * gB    [[buffer(1)]],  // row-major K x N
        device       float * gC    [[buffer(2)]],  // row-major M x N
        device       float * gFrag [[buffer(3)]],  // 32 x NREGS
        ushort lane [[thread_index_in_simdgroup]]) {

    // Threadgroup memory is what Metal calls shared memory.
    threadgroup half sA[M * K];
    threadgroup half sB[K * N];

    // Cooperative copy device -> threadgroup memory (shared memory)
    for (int i = lane; i < M * K; i += 32) {
        sA[i] = gA[i];
    }

    for (int i = lane; i < K * N; i += 32) {
        sB[i] = gB[i];
    }

    // Like __syncthreads().
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Two 8x8 float accumulators: C rows 0..7 and rows 8..15.
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    device float * f = gFrag + lane * NREGS;

    // K = 32 in 4 steps of 8, like the k01 loop in ggml-cuda's vec_dot (which
    // takes 32 K per mma.sync instead of 8).
    for (int k0 = 0; k0 < K; k0 += 8) {
        simdgroup_half8x8 a0;  // A rows 0..7,  k k0..k0+7
        simdgroup_half8x8 a1;  // A rows 8..15, k k0..k0+7
        simdgroup_half8x8 b;   // B k k0..k0+7, cols 0..7

        // simdgroup_load(matrix, base pointer, elements per row)
        // All 32 lanes pass the same arguments! The hardware decides which lane
        // gets which 2 of the 64 elements.
        simdgroup_load(a0, sA + 0*K + k0, K);
        simdgroup_load(a1, sA + 8*K + k0, K);
        simdgroup_load(b,  sB + k0*N,     N);

        // c = a * b + c, one operation for the whole simdgroup.
        simdgroup_multiply_accumulate(c0, a0, b, c0);
        simdgroup_multiply_accumulate(c1, a1, b, c1);

        if (k0 == 0) {
            // Peek at this lane's 2 elements of each 8x8 matrix.
            f[0] = a0.thread_elements()[0]; f[1] = a0.thread_elements()[1];
            f[2] = a1.thread_elements()[0]; f[3] = a1.thread_elements()[1];
            f[4] =  b.thread_elements()[0]; f[5] =  b.thread_elements()[1];
        }
    }

    f[6] = c0.thread_elements()[0]; f[7] = c0.thread_elements()[1];
    f[8] = c1.thread_elements()[0]; f[9] = c1.thread_elements()[1];

    // Like the load, the store takes one base pointer and a stride.
    simdgroup_store(c0, gC + 0*N, N);
    simdgroup_store(c1, gC + 8*N, N);
}
