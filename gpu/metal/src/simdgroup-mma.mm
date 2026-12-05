#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>

constexpr int M = 16;
constexpr int N = 8;
constexpr int K = 32;
constexpr int NREGS = 10;  // per lane dump: a0[2] a1[2] b[2] c0[2] c1[2]

// The output cell to explain in detail.
constexpr int R = 9;  // row of C, 0..15
constexpr int J = 3;  // col of C, 0..7

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            printf("No Metal device\n");
            return 1;
        }
        printf("simdgroup_load + simdgroup_multiply_accumulate example on %s\n", device.name.UTF8String);

        NSError * error = nil;
        NSString * src = [NSString stringWithContentsOfFile:@"src/simdgroup-mma.metal"
                                                   encoding:NSUTF8StringEncoding
                                                      error:&error];
        if (!src) {
            printf("Failed to read src/simdgroup-mma.metal: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        id<MTLLibrary> library = [device newLibraryWithSource:src options:[MTLCompileOptions new] error:&error];
        if (!library) {
            printf("Failed to compile shader: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        id<MTLFunction> function = [library newFunctionWithName:@"simdgroup_mma"];
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            printf("Failed to create pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        // Inputs, values encode their position (see the .metal file).
        __fp16 h_A[M * K];  // row-major: A[r][k] = h_A[r*K + k]
        __fp16 h_B[K * N];  // row-major: B[k][j] = h_B[k*N + j]

        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < K; ++k) {
                h_A[r*K + k] = (__fp16) (100*r + k);
            }
        }

        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < N; ++j) {
                h_B[k*N + j] = (__fp16) (10*k + j);
            }
        }

        printf("\nA[r][k] = 100*r + k, shown for k 0..7 (the first k step):\n");
        for (int r = 0; r < M; ++r) {
            printf("row %2d:", r);
            for (int k = 0; k < 8; ++k) {
                printf(" %5.0f", (float) h_A[r*K + k]);
            }
            printf("\n");
        }

        printf("\nB[k][j] = 10*k + j, shown for k 0..7 (the first k step):\n");
        for (int k = 0; k < 8; ++k) {
            printf("k %2d:  ", k);
            for (int j = 0; j < N; ++j) {
                printf(" %5.0f", (float) h_B[k*N + j]);
            }
            printf("\n");
        }

        id<MTLBuffer> bufA    = [device newBufferWithBytes:h_A length:sizeof(h_A) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB    = [device newBufferWithBytes:h_B length:sizeof(h_B) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC    = [device newBufferWithLength:M*N*sizeof(float)        options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufFrag = [device newBufferWithLength:32*NREGS*sizeof(float)   options:MTLResourceStorageModeShared];

        id<MTLCommandQueue>         queue   = [device newCommandQueue];

        MTLCaptureManager * captureManager = nil;
        if ([NSProcessInfo.processInfo.environment[@"METAL_CAPTURE_ENABLED"] isEqualToString:@"1"]) {
            captureManager = [MTLCaptureManager sharedCaptureManager];
            MTLCaptureDescriptor * descriptor = [[[MTLCaptureDescriptor alloc] init] autorelease];
            descriptor.captureObject = queue;
            descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
            descriptor.outputURL = [NSURL fileURLWithPath:@"/tmp/kernel.gputrace"];

            NSError * captureError = nil;
            if (![captureManager startCaptureWithDescriptor:descriptor error:&captureError]) {
                fprintf(stderr, "Failed to start GPU capture: %s\n", captureError.localizedDescription.UTF8String);
                return 1;
            }
        }

        id<MTLCommandBuffer>             cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:bufA    offset:0 atIndex:0];
        [encoder setBuffer:bufB    offset:0 atIndex:1];
        [encoder setBuffer:bufC    offset:0 atIndex:2];
        [encoder setBuffer:bufFrag offset:0 atIndex:3];

        // One threadgroup of one simdgroup (32 threads), like <<<1, 32>>>.
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        [captureManager stopCapture];

        const float * C    = (const float *) bufC.contents;
        const float * frag = (const float *) bufFrag.contents;

        int pos_r[32][2];
        int pos_c[32][2];
        int lane_of[8][8];
        for (int lane = 0; lane < 32; ++lane) {
            for (int e = 0; e < 2; ++e) {
                const int v = (int) lrintf(frag[lane*NREGS + 0 + e]);
                pos_r[lane][e] = v / 100;
                pos_c[lane][e] = v % 100;
                lane_of[v / 100][v % 100] = lane;
            }
        }

        printf("\nRegisters per lane (thread_elements(), 2 per 8x8 matrix), first k step:\n");
        printf("lane | a0 (r,k)          | a1 (r,k)          | b (k,j)         | c0 final          | c1 final\n");
        for (int lane = 0; lane < 32; ++lane) {
            const float * f = frag + lane*NREGS;
            printf("%4d | %4.0f %4.0f (%d,%d %d,%d) | %4.0f %4.0f (%2d,%d %2d,%d) | %3.0f %3.0f (%d,%d %d,%d) | %7.0f %7.0f | %7.0f %7.0f\n",
                   lane,
                   f[0], f[1], (int) f[0]/100, (int) f[0]%100, (int) f[1]/100, (int) f[1]%100,
                   f[2], f[3], (int) f[2]/100, (int) f[2]%100, (int) f[3]/100, (int) f[3]%100,
                   f[4], f[5], (int) f[4]/10,  (int) f[4]%10,  (int) f[5]/10,  (int) f[5]%10,
                   f[6], f[7], f[8], f[9]);
        }

        printf("\nWhich lane holds each element of an 8x8 simdgroup matrix (from a0):\n");
        printf("        ");
        for (int c = 0; c < 8; ++c) {
            printf(" col%d", c);
        }
        printf("\n");
        for (int r = 0; r < 8; ++r) {
            printf("row %d:  ", r);
            for (int c = 0; c < 8; ++c) {
                printf(" %4d", lane_of[r][c]);
            }
            printf("\n");
        }

        int n_layout_bad = 0;
        for (int lane = 0; lane < 32; ++lane) {
            const float * f = frag + lane*NREGS;
            for (int e = 0; e < 2; ++e) {
                const int r = pos_r[lane][e];
                const int c = pos_c[lane][e];

                const int va1 = (int) lrintf(f[2 + e]);
                if (va1 / 100 != r + 8 || va1 % 100 != c) n_layout_bad++;

                const int vb = (int) lrintf(f[4 + e]);
                if (vb / 10 != r || vb % 10 != c) n_layout_bad++;

                if (f[6 + e] != C[(r + 0)*N + c]) n_layout_bad++;
                if (f[8 + e] != C[(r + 8)*N + c]) n_layout_bad++;
            }
        }
        printf("a1, b, c0, c1 use the same layout as a0: %s\n", n_layout_bad == 0 ? "yes" : "NO");

        const int tr = R % 8;  // row inside its 8x8 C matrix
        printf("\nC[%d][%d] is in c%d, row %d col %d of that 8x8 matrix, held by lane %d\n",
               R, J, R / 8, tr, J, lane_of[tr][J]);
        printf("  A row %d is in a%d, row %d: lanes", R, R / 8, tr);
        for (int c = 0; c < 8; ++c) {
            printf(" %d", lane_of[tr][c]);
        }
        printf("\n  B col %d is in b,  col %d: lanes", J, J);
        for (int r = 0; r < 8; ++r) {
            printf(" %d", lane_of[r][J]);
        }
        printf("\n\n");

        long sum = 0;
        for (int k0 = 0; k0 < K; k0 += 8) {
            long partial = 0;
            for (int k = k0; k < k0 + 8; ++k) {
                partial += (long) (100*R + k) * (10*k + J);
            }
            sum += partial;
            printf("  k %2d..%2d: sum A[%d][k]*B[k][%d] = %7ld   running C = %8ld\n", k0, k0 + 7, R, J, partial, sum);
        }
        printf("  GPU C[%d][%d] = %.0f\n", R, J, C[R*N + J]);

        int n_bad = 0;
        printf("\nC (16 x 8):\n");
        for (int r = 0; r < M; ++r) {
            printf("row %2d:", r);
            for (int j = 0; j < N; ++j) {
                long ref = 0;
                for (int k = 0; k < K; ++k) {
                    ref += (long) (100*r + k) * (10*k + j);
                }
                if ((float) ref != C[r*N + j]) {
                    n_bad++;
                }
                printf(" %8.0f", C[r*N + j]);
            }
            printf("\n");
        }
        printf("\n%s (%d mismatches)\n", n_bad == 0 ? "OK" : "FAILED", n_bad);

        return n_bad == 0 ? 0 : 1;
    }
}
