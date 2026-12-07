#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>

// Minimal int8 tensor core example that uses the same two inline asm
// instructions as ggml-cuda MMQ path (ggml/src/ggml-cuda/mma.cuh).
//
//   ldmatrix.sync.aligned.m8n8.x4.b16                  (load_ldmatrix, tile<16, 8, int>)
//   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32    (mma, tile<16,8,int> += tile<16,8,int> * tile<8,8,int>)
//
// One warp computes C (16 x 8, int32) = A (16 x 32, int8) * B (32 x 8, int8).
// This is exactly one MMA in ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma: A is 16 rows
// of tile_x for one 32-value sub-block, B is the 8 columns of tile_y for the
// same 32 K values.
//

constexpr int M = 16;  // rows of A and C
constexpr int N = 8;   // cols of B and C
constexpr int K = 32;  // int8 values along K

// Stride in shared memory, in ints. 8 ints = 32 int8 = one row of A (or
// one column of B). ggml uses 76 for tile_x (and 36 for tile_y) which adds
// padding (and the scales) but the basic idea is the same.
constexpr int STRIDE = K / 4;

// The output cell to explain look at (will be printed)
constexpr int i_out = 9;  // row of C, 0..15
constexpr int j_out = 3;  // col of C, 0..7

// Number of Register values to copy to global memory for inspection.
constexpr int NFRAG = 10;

__global__ void ldmatrix_mma_kernel(const int8_t * g_A, const int8_t * g_B, int * g_C, int * g_Frag) {
    __shared__ int s_A[M * STRIDE];  // like tile_x
    __shared__ int s_B[N * STRIDE];  // like tile_y

    const int lane = threadIdx.x;

    // Copy A from from global shared memory
    for (int i = lane; i < M * STRIDE; i += 32) {
        s_A[i] = ((const int *) g_A)[i];
    }

    // Copy B from from global shared memory
    for (int i = lane; i < N * STRIDE; i += 32) {
        s_B[i] = ((const int *) g_B)[i];
    }

    __syncthreads();

    int a[4];         // tile<16, 8, int>::x[4]  (ne = 16*8/32 = 4)
    int b[2];         // tile< 8, 8, int>::x[2]  (ne =  8*8/32 = 2)
    int c[4] = {0};   // tile<16, 8, int>::x[4]  int32 accumulators

    const int * xs = s_A + (lane % 16) * STRIDE + (lane / 16) * 4;
    // The template, which is what is inside the inline assembly format:
    // asm volatile ("template" : outputs : inputs : clobbers);
    // is PTX.
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "l"(xs));
    // = output (writable)
    // r is an .u32 32 bit register.
    // l  is an input 64 bit register which stores the pointer xs.
    // Notice that the above command will set the output in the registers
    // specified a[0], a[1], a[2], a[3]. And keep in mind that ldmatrix.sync is
    // operating on all threads at once, that is the sync part. This is how it
    // can actually "shuffle" and determine correct values for each threads output
    // registers. And we are later passing these registers to mma.sync.

    // same as load_generic for tile<8, 8, int>, vec_dot uses load_generic for
    // B, This is done in ggml and I'm including it to match that code as close
    // as possible. It has the comment: "faster than load_ldmatrix", but I don't
    // know the reason for this. TODO: try to understand the reason for this.
    b[0] = s_B[(lane / 4) * STRIDE + 0*4 + lane % 4];
    b[1] = s_B[(lane / 4) * STRIDE + 1*4 + lane % 4];

    // C += A * B, one instruction for the whole warp. Same asm as ggml's
    // mma(tile<16, 8, int> & D, const tile<16, 8, int> & A, const tile<8, 8, int> & B).
    //  The shape is m16n8k32
    //        K=32               N=8               N=8
    //      +--------+          +----+            +------+
    // M=16 |   A    |  *  K=32 | B  |    =  M=16 | C, D |
    //      +--------+          +----+            +------+
    //       16x32 int8          32x8 int8         16x8 int32
    asm(R"(
        // mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {d} {a} {b} {c} 
	// .row matrix A is row-major.
	// .col matrix B is column-major.
	// .s32 is the type of the result for D.
	// .s8 is the type for A.
	// .s8 is the type for B.
	// .s32 is the type for C.
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
	    {%0, %1, %2, %3}, // D (accumulator output)
	    {%4, %5, %6, %7}, // A (16x32)
	    {%8, %9},         // B (32x8)
	    {%0, %1, %2, %3}; // C (accumulator input)
	)"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    // + means the register is read/writable and notice that we are specifying
    // C as D which allows for C += A * B. We don't have more than one here
    // but this what is used in ggml.

    // C fragment layout, same as tile<16, 8>::get_i/get_j:
    //   c[0] = (g,   2t)   c[1] = (g,   2t+1)
    //   c[2] = (g+8, 2t)   c[3] = (g+8, 2t+1)
    const int g = lane / 4;
    const int t = lane % 4;
    g_C[(g + 0) * N + 2*t + 0] = c[0];
    g_C[(g + 0) * N + 2*t + 1] = c[1];
    g_C[(g + 8) * N + 2*t + 0] = c[2];
    g_C[(g + 8) * N + 2*t + 1] = c[3];

    // Dump this lane's registers so the host can print them in lane order.
    int * f = g_Frag + lane * NFRAG;
    f[0] = a[0];
    f[1] = a[1];
    f[2] = a[2];
    f[3] = a[3];
    f[4] = b[0];
    f[5] = b[1];
    f[6] = c[0];
    f[7] = c[1];
    f[8] = c[2];
    f[9] = c[3];
}

// The 4 int8 values of an int, as stored in memory.
static int dot4(int x, int y) {
    int8_t xb[4];
    int8_t yb[4];
    memcpy(xb, &x, 4);
    memcpy(yb, &y, 4);
    return xb[0]*yb[0] + xb[1]*yb[1] + xb[2]*yb[2] + xb[3]*yb[3];
}

int main() {
    printf("ldmatrix + mma.sync m16n8k32 int8 example...\n");

    // M = 16, N = 8, K = 32
    int8_t h_A[M * K];  // row-major:    A[r][k] = h_A[r*K + k]
    int8_t h_B[N * K];  // column-major: B[k][j] = h_B[j*K + k] (like tile_y, "col" in the mma)
    int    h_C[M * N];
    int    h_frag[32 * NFRAG];

    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K; ++k) {
            h_A[r*K + k] = (int8_t) (((k / 4) << 4) | r);
        }
    }

    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) {
            h_B[j*K + k] = (int8_t) (((k / 4) << 4) | j);
        }
    }

    // Same memory viewed as ints, which is how shared memory and the registers see it.
    const int * A_int = (const int *) h_A;  // A row r, int i = A_int[r*STRIDE + i]
    const int * B_int = (const int *) h_B;  // B col j, int i = B_int[j*STRIDE + i]

    printf("\nA (16 rows x 32 int8), shown as 8 ints per row:\n");
    printf("         ");
    for (int i = 0; i < STRIDE; ++i) {
        printf("   int %d ", i);
    }
    printf("\n");
    for (int r = 0; r < M; ++r) {
        printf("row %2d: ", r);
        for (int i = 0; i < STRIDE; ++i) {
            printf(" %08x", (unsigned) A_int[r*STRIDE + i]);
        }
        printf("\n");
    }

    printf("\nB (32 x 8 int8), stored column by column, shown as 8 ints per column:\n");
    printf("         ");
    for (int i = 0; i < STRIDE; ++i) {
        printf("   int %d ", i);
    }
    printf("\n");
    for (int j = 0; j < N; ++j) {
        printf("col %2d: ", j);
        for (int i = 0; i < STRIDE; ++i) {
            printf(" %08x", (unsigned) B_int[j*STRIDE + i]);
        }
        printf("\n");
    }

    int8_t * d_A;
    int8_t * d_B;
    int    * d_C;
    int    * d_frag;

    cudaMalloc(&d_A, sizeof(h_A));
    cudaMalloc(&d_B, sizeof(h_B));
    cudaMalloc(&d_C, sizeof(h_C));
    cudaMalloc(&d_frag, sizeof(h_frag));

    cudaMemcpy(d_A, h_A, sizeof(h_A), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeof(h_B), cudaMemcpyHostToDevice);

    // One warp.
    ldmatrix_mma_kernel<<<1, 32>>>(d_A, d_B, d_C, d_frag);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(h_C, d_C, sizeof(h_C), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_frag, d_frag, sizeof(h_frag), cudaMemcpyDeviceToHost);

    // What every lane holds after ldmatrix / load_generic / mma.
    printf("\nRegisters per lane (g = lane/4, t = lane%%4):\n");
    printf("lane  g t |     a[0]     a[1]     a[2]     a[3] |     b[0]     b[1] |   c[0]   c[1]   c[2]   c[3]\n");
    for (int lane = 0; lane < 32; ++lane) {
        const int * f = h_frag + lane * NFRAG;
        printf("%4d  %d %d | %08x %08x %08x %08x | %08x %08x | %6d %6d %6d %6d\n",
               lane, lane / 4, lane % 4,
               (unsigned) f[0], (unsigned) f[1], (unsigned) f[2], (unsigned) f[3],
               (unsigned) f[4], (unsigned) f[5],
               f[6], f[7], f[8], f[9]);
    }

    // One output cell C[i_out][j_out] = sum over k of A[i_out][k] * B[k][j_out], split into
    // the 8 ints along K.
    //
    const int lane_c = (i_out % 8) * 4 + j_out / 2;
    const int reg_c  = (i_out / 8) * 2 + j_out % 2;

    printf("\nC[%d][%d] = A row %d . B col %d, held by lane %d in c[%d]:\n", i_out, j_out, i_out, j_out, lane_c, reg_c);
    printf("int  k      | A piece   from        | B piece   from        | 4 products\n");
    int sum = 0;
    for (int i = 0; i < STRIDE; ++i) {
        const int lane_a = (i_out % 8) * 4 + i % 4;
        const int reg_a  = i_out / 8 + 2 * (i / 4);
        const int lane_b = j_out * 4 + i % 4;
        const int reg_b  = i / 4;

        const int a_int = h_frag[lane_a * NFRAG + reg_a];
        const int b_int = h_frag[lane_b * NFRAG + 4 + reg_b];
        const int p     = dot4(a_int, b_int);
        sum += p;

        printf("%3d  %2d..%2d | %08x  lane %2d a[%d] | %08x  lane %2d b[%d] | 4 * %3d * %3d = %6d\n",
               i, 4*i, 4*i + 3,
               (unsigned) a_int, lane_a, reg_a,
               (unsigned) b_int, lane_b, reg_b,
               (int) (int8_t) a_int, (int) (int8_t) b_int, p);
    }
    printf("                                                             sum = %6d\n", sum);
    printf("                                        lane %2d c[%d] after mma = %6d\n",
           lane_c, reg_c, h_frag[lane_c * NFRAG + 6 + reg_c]);

    // i_outeference on the CPU.
    int n_bad = 0;
    printf("\nC (16 x 8):\n");
    for (int r = 0; r < M; ++r) {
        printf("row %2d:", r);
        for (int j = 0; j < N; ++j) {
            int ref = 0;
            for (int k = 0; k < K; ++k) {
                ref += h_A[r*K + k] * h_B[j*K + k];
            }
            if (ref != h_C[r*N + j]) {
                n_bad++;
            }
            printf(" %6d", h_C[r*N + j]);
        }
        printf("\n");
    }
    printf("\n%s (%d mismatches)\n", n_bad == 0 ? "OK" : "FAILED", n_bad);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_frag);

    return n_bad == 0 ? 0 : 1;
}
