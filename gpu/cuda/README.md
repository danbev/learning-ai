### CUDA examples

Install an NVIDIA driver, a CUDA toolkit that supports your GPU, and GNU Make.
If `nvcc` is not already on your PATH, run `source ./cuda-env.sh`. This uses
`/usr/local/cuda`; select another installation with, for example:

```sh
CUDA_HOME=/usr/local/cuda-13.0 source ./cuda-env.sh
```

Build and run an example:

```sh
make info
./info
make wmma
./wmma
make all
```

All targets default to `-arch=native` (requires CUDA 11.5 or newer), so nvcc
selects the GPU architectures on the build machine. To build for a different
machine or without a visible GPU, specify an architecture supported by your
toolkit:

```sh
make -B wmma CUDA_ARCH=sm_89    # RTX 4070 (compute capability 8.9)
make -B wmma CUDA_ARCH=sm_121   # GB10 (compute capability 12.1)
make wmma-ptx CUDA_ARCH=sm_89
```

Use `make -B` or `make clean` when changing architecture or compiler flags:
Make does not track changes to these settings. `NVCC` and `NVCCFLAGS` can also
be overridden, for example `make -B threads NVCC=/usr/local/cuda/bin/nvcc
NVCCFLAGS="-O2 -lineinfo"` (on one line).

Instruction-specific examples still require suitable hardware: `dp4a` needs
compute capability 6.1+, `wmma` 7.0+, `ldmatrix` 7.5+, and `cp_async` 8.0+.
`make all` includes these examples; build individual targets on older GPUs.
The `misalign` example intentionally demonstrates a misaligned memory access.
Profiling and debugging targets additionally require Nsight Systems and
`cuda-gdb`, respectively.


### ptx and sass syntax highlighting
Add the following to .vimrc:
```
au BufNewFile,BufRead *.ptx  set filetype=ptx
au BufNewFile,BufRead *.sass set filetype=sasscuda
```
And then copy the two file in .vim/syntax to `~/.vim/syntax/`.

### ldmatrix 
So we have the following 16x16 matrix in shared memory and in flash attention
these would be the scaled Q values in half precision/fp16.
```console
   0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
2 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
4 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
5 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
6 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
7 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
8 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
9 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
10|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
11|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
12|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
13|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
14|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
15|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+

Total elements: 256 (16x16)
Total size    : 512 bytes (256 elements x 2 bytes/element for FP16)
```
If we look at the ldmatrix instruction:
```
ldmatrix.sync.aligned.m8n8.x2.b16
```
The m8n8 tells us that this instruction is designed to operate on an 8x8 matrix
tile. The x2 tells us that it can load two such tiles in a single instruction.
And the b16 indicates that each element in the matrix is 16 bits (2 bytes).

The warp will load the left half of the 16x16 matrix, which is 16x8=128 elements.
And we have 32 threads in a warp so each thread will load 4 elements (128/32).
```console
   0  1  2  3  4  5  6  7  
  +--+--+--+--+--+--+--+--+
0 |T1|T1|T1|T1|T2|T2|T2|T2|
  +--+--+--+--+--+--+--+--+
1 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
2 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
3 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
4 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
5 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
6 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
7 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
8 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
9 |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
10|  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
11|  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
12|  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
13|  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
14|  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
15|  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
```
And the next ldmatrix will handle the second half.

### Shuffle

```console
(venv) spark $ ./shuffle 
[0] lane  0: sum=160
[1] lane  0: sum=480
[2] lane  0: sum=1120
[3] lane  0: sum=2400
[4] lane  0: sum=4960
lane  0: value=  0 sum=4960
```


### mmvq

The weights are a 4096x4096 matrix
```console
   0 [0                           4095]
   1 [0                           4095]
 ...
 ...
4095 [0                           4095]

Total: 16777216
```
Each block holds 256 weight values (QK_W=256) so each row will hold
```console
   0 [0                           4095]

4096/256 = 16 blocks per row
```
Total blocks needed:
```console
    16777216 
    -------- = 65536
      256
```
And the activation matrix is

```console
(venv) spark $ ./mmvq

ncols = 1, nwarps = 8: 256 threads/block, 16 weight blocks per pass, 1 loop pass(es)
ncols = 8, nwarps = 2:  64 threads/block,  4 weight blocks per pass, 4 loop pass(es)
ncols = 8, nwarps = 8: 256 threads/block, 16 weight blocks per pass, 1 loop pass(es)

token 0: single (8 warps) vs batch (2 warps):
  row    1: 38.2822075 (0x421920fb) vs 38.2822037 (0x421920fa)
  row    2: -9.57318497 (0xc1192bc4) vs -9.57318687 (0xc1192bc6)
  row    3: -10.9611187 (0xc12f60be) vs -10.9611206 (0xc12f60c0)
  2909/4096 rows differ, max diff = 1.14441e-05

token 0: single (8 warps) vs batch (8 warps):
  0/4096 rows differ, max diff = 0

max error vs double reference: single = 8.22882e-06, batch = 8.35398e-06
```

Now a block in CUDA, all its threads together computes one row of weights times
a column of activations:
```console
Block computes:
                W matrix
   0 [0                           4095]
   1 [0                           4095]
 ...
 ...
4095 [0                           4095]

                Activation X
 0 [0                           4095]
 1 [0                           4095]
         ...
 7 [0                           4095]
```
So one block will compute one row of W times a column of x. Each thread computes
only a small piece of this one dot product (a few values out of 4096).
```console
output = one dot product of length 4096
```
That is 4096 multiplications split across the block's threads.

Each `vec_dot` call covers vdr which is 4 ints, that is 16 values as each int
can hold two 4-bit values. If we have 256 threads and 16 values we get 4096,
so each thread does exactly one 16-value slice.

1 token with 8 warps, each thread does exactly 1 `vec_dot`.

```
    float tmp[ncols] = {0.0f};
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK_X);
        const int kqs = vdr * (tid % (qi/vdr));

        for (int j = 0; j < ncols; ++j) {
            tmp[j] += vec_dot(&w_row[kbx], &X[j*blocks_per_col + kby], kqs);
        }
    }
```

8 warps vs 2 warps
When using 8 warps the number of blocks to iterate through will be 16 so the
above loop will only execute once per thread.


Simplified version:
```console
4 terms, thread striding like kbx

We want t0 + t1 + t2 + t3:
t0  = 1.00
t1  = 0.004
t2  = 0.004
t3  = 0.004
Sum = 1.012

4 threads, 1 loop pass. Each thread holds one term and nothing is added in the
loop. The the combining step adds them up:
thread 0: t0 = 1.00
thread 1: t1 = 0.004
thread 2: t2 = 0.004
thread 3: t3 = 0.004

combine: 1.00 + 0.004 = 1.004 -> rounds to 1.00
         1.00 + 0.004 = 1.004 -> rounds to 1.00
         1.00 + 0.004 = 1.004 -> rounds to 1.00
result: 1.00

2 threads, two loop passes:
thread 0 loop: tmp = t0 + t2 = 1.00  + 0.004 = 1.004 -> 1.00
thread 1 loop: tmp = t1 + t3 = 0.004 + 0.004 = 0.008

combine: 1.00 + 0.008 = 1.008 -> 1.01
result: 1.01
```
The difference comes from the += in the loop. Notice that the first loop never
computed 0.004 + 0.004, but instead each number got added to 1.00 individually
and rounded away.


Notice that the bit pattern differ in the last bit:
```console
  row    1: 38.2822075 (0x421920fb) vs 38.2822037 (0x421920fa)
                                 ↑                          ↑
```
This is the unit in last place (ULP) the smalles possible difference between 2
floats.

The integers going in are identical, the only thing that changes is how the float
temps were grouped when they were added.

### ldmatrix-mma
```console
(venv) spark $ cuda-gdb --args ldmatrix-mma 
(cuda-gdb) br ldmatrix_mma_kernel(signed char const*, signed char const*, int*, int*)              
Breakpoint 1 at 0xb6d0: file src/ldmatrix-mma.cu, line 34.
```

```console
A (16 rows x 32 int8), shown as 8 ints per row:
            int 0    int 1    int 2    int 3    int 4    int 5    int 6    int 7
row  0:  00000000 10101010 20202020 30303030 40404040 50505050 60606060 70707070
row  1:  01010101 11111111 21212121 31313131 41414141 51515151 61616161 71717171
row  2:  02020202 12121212 22222222 32323232 42424242 52525252 62626262 72727272
row  3:  03030303 13131313 23232323 33333333 43434343 53535353 63636363 73737373
row  4:  04040404 14141414 24242424 34343434 44444444 54545454 64646464 74747474
row  5:  05050505 15151515 25252525 35353535 45454545 55555555 65656565 75757575
row  6:  06060606 16161616 26262626 36363636 46464646 56565656 66666666 76767676
row  7:  07070707 17171717 27272727 37373737 47474747 57575757 67676767 77777777
row  8:  08080808 18181818 28282828 38383838 48484848 58585858 68686868 78787878
row  9:  09090909 19191919 29292929 39393939 49494949 59595959 69696969 79797979
row 10:  0a0a0a0a 1a1a1a1a 2a2a2a2a 3a3a3a3a 4a4a4a4a 5a5a5a5a 6a6a6a6a 7a7a7a7a
row 11:  0b0b0b0b 1b1b1b1b 2b2b2b2b 3b3b3b3b 4b4b4b4b 5b5b5b5b 6b6b6b6b 7b7b7b7b
row 12:  0c0c0c0c 1c1c1c1c 2c2c2c2c 3c3c3c3c 4c4c4c4c 5c5c5c5c 6c6c6c6c 7c7c7c7c
row 13:  0d0d0d0d 1d1d1d1d 2d2d2d2d 3d3d3d3d 4d4d4d4d 5d5d5d5d 6d6d6d6d 7d7d7d7d
row 14:  0e0e0e0e 1e1e1e1e 2e2e2e2e 3e3e3e3e 4e4e4e4e 5e5e5e5e 6e6e6e6e 7e7e7e7e
row 15:  0f0f0f0f 1f1f1f1f 2f2f2f2f 3f3f3f3f 4f4f4f4f 5f5f5f5f 6f6f6f6f 7f7f7f7f
```

So what I'm trying to do in this section is understand/clarify what each thread
is actually passing `ldmatrix.sync.aligned.m8n8.x4.b16`:
```c++
    const int * xs = s_A + (lane % 16) * STRIDE + (lane / 16) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "l"(xs));
```
The ldmatrix instruction has as `.sync` component which means that it will operate
on all 32 lanes have of this warp have arrived.

The `.aligned` part means that we promise that this instruction is not reached
by some lanes/threads from one branch and other threads from another, like it
must not be in a if/else branch. So this has nothing do to with memory alignement
which was my first thought.

The `.m8n8` is specifying that we are working with 8x8 matrix, and in this case
we say we have `.x4`. So what we are doing is basically tiling the A matrix.
An 8x8 matrix of b16 elements is 8 rows x 16 bytes which in our int view is 8 rows
x 4 ints (each int holding int8 valeus)
```console
            int 0    int 1    int 2    int 3      int 4    int 5    int 6    int 7
row  0:  00000000 10101010 20202020 30303030 | 40404040 50505050 60606060 70707070
row  1:  01010101 11111111 21212121 31313131 | 41414141 51515151 61616161 71717171
row  2:  02020202 12121212 22222222 32323232 | 42424242 52525252 62626262 72727272
row  3:  03030303 13131313 23232323 33333333 | 43434343 53535353 63636363 73737373
row  4:  04040404 14141414 24242424 34343434 | 44444444 54545454 64646464 74747474
row  5:  05050505 15151515 25252525 35353535 | 45454545 55555555 65656565 75757575
row  6:  06060606 16161616 26262626 36363636 | 46464646 56565656 66666666 76767676
row  7:  07070707 17171717 27272727 37373737 | 47474747 57575757 67676767 77777777
         ------------------------------------+------------------------------------
row  8:  08080808 18181818 28282828 38383838 | 48484848 58585858 68686868 78787878
row  9:  09090909 19191919 29292929 39393939 | 49494949 59595959 69696969 79797979
row 10:  0a0a0a0a 1a1a1a1a 2a2a2a2a 3a3a3a3a | 4a4a4a4a 5a5a5a5a 6a6a6a6a 7a7a7a7a
row 11:  0b0b0b0b 1b1b1b1b 2b2b2b2b 3b3b3b3b | 4b4b4b4b 5b5b5b5b 6b6b6b6b 7b7b7b7b
row 12:  0c0c0c0c 1c1c1c1c 2c2c2c2c 3c3c3c3c | 4c4c4c4c 5c5c5c5c 6c6c6c6c 7c7c7c7c
row 13:  0d0d0d0d 1d1d1d1d 2d2d2d2d 3d3d3d3d | 4d4d4d4d 5d5d5d5d 6d6d6d6d 7d7d7d7d
row 14:  0e0e0e0e 1e1e1e1e 2e2e2e2e 3e3e3e3e | 4e4e4e4e 5e5e5e5e 6e6e6e6e 7e7e7e7e
row 15:  0f0f0f0f 1f1f1f1f 2f2f2f2f 3f3f3f3f | 4f4f4f4f 5f5f5f5f 6f6f6f6f 7f7f7f7f

```

So we have 4 output (`=`) registers as this is using the x4 version of this
operation which means load 4 matrices. And we have one input 64 bit register
(`l`) which stores the pointer xs. So each thread will have a different xs
pointer and it was not clear to me what these point to. And `.b16` specifies
that each element is 16 bits (2 bytes).

Lets inspect thread 0 and thread 1 to compare them:
```console
(cuda-gdb) cuda thread
thread (0,0,0)

(cuda-gdb) p xs


$1 = (const @generic int * @register) 0xfffe00000500
(cuda-gdb) p /x xs[0]        

(cuda-gdb) p /x xs[0]@4
$25 = {0x0, 0x10101010, 0x20202020, 0x30303030}
```
Recall that ldmatrix only reads 16 bytes from each xs.

And notice that this matches the first half of row of A above:
```console
row  0:  00000000 10101010 20202020 30303030
```
And this matches the first tile of A (if we imagine it being tiled into 4 tiles)

The other half is from thread/lane 16:
```console
(cuda-gdb) cuda thread(16,0,0)
[Switching focus to CUDA kernel 0, grid 1, block (0,0,0), thread (16,0,0), device 0, sm 0, warp 0, lane 16]
62	        : "l"(xs));
(cuda-gdb) p xs
$29 = (const @generic int * @register) 0xfffe00000510

(cuda-gdb) p /x xs[0]@4
$30 = {0x40404040, 0x50505050, 0x60606060, 0x70707070}
```

And we can then switch to thread 1:
```
(cuda-gdb) cuda thread(1,0,0)
[Switching focus to CUDA kernel 0, grid 1, block (0,0,0), thread (1,0,0), device 0, sm 0, warp 0, lane 1]
62	        : "l"(xs));
(cuda-gdb) p xs              
$2 = (const @generic int * @register) 0xfffe00000520

(cuda-gdb) p /d 0x20
$3 = 32

(cuda-gdb) p /x xs[0]@4
$26 = {0x1010101, 0x11111111, 0x21212121, 0x31313131}
```
And this matches the first half of row 1 of A:
```console
row  1:  01010101 11111111 21212121 31313131
```
```console
(cuda-gdb) cuda thread(17,0,0)
[Switching focus to CUDA kernel 0, grid 1, block (0,0,0), thread (17,0,0), device 0, sm 0, warp 0, lane 17]
62	        : "l"(xs));
(cuda-gdb) p xs
$31 = (const @generic int * @register) 0xfffe00000530
(cuda-gdb) p /x xs[0]@4
$32 = {0x41414141, 0x51515151, 0x61616161, 0x71717171}
```


### inline assembly syntax
* h : .u16 (16 bit).
* r : .u32 (32 bit).
* l : .u64 (64 bit) used for pointers like we did for xs above.
* f : .f32
* d : .f64
* n : an immidiate, a compile time constant.
