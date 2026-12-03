## Speculative Draft decoding issues

###  quantized speculative decoding differs from baseline
Issue: https://github.com/ggml-org/llama.cpp/issues/25618

If we take a quantized target model without using speculative drafting and
have use a temperature of 0 for sampling we should see the target models baseline
greedy output for that prompt (if we specify a seed values this should be
reproducable as well).

Now, if we enable speculative decoding with the same settings as above and use
greedy sampling (not probabalistic draft sampling) the draft model should produce
the same choice as ordinary decoding from above. Even if the drafter has a low
acceptance rate or speed, that should not matter for the actual result.

With a quantized target model, speculative decoding disabled, and temperature 0,
we obtain the target's baseline greedy output for a prompt. Repeated runs should
match under the same deterministic execution conditions.

If we enable speculative decoding while keeping the target model, prompt, and
sampling settings unchanged, the final verified output should match that baseline.
The drafter's proposals may differ, but the target should reject proposals that
disagree with its greedy choices. A low acceptance rate should affect
performance, not the output.

The reported issue is that evaluating the target in a multi-token verification
batch can produce different logits than evaluating it one token at a time. Those
differences can change the greedy choice, causing speculative output to diverge
from the baseline.

* https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q4_K_M.gguf
* https://huggingface.co/ggml-org/Qwen3-8B-GGUF/resolve/main/dspark-Qwen3-8B-Q8_0.gguf 

#### Baseline
```console
#!/bin/bash

set -e

#build_dir="build-cpu-debug"
build_dir="build-cuda-89-release"

model=models/Qwen3-8B-Q4_K_M.gguf

cmd=llama-server

cmake --build ${build_dir} --target $cmd -j 12

$build_dir/bin/llama-server \
    -m $model \
    --spec-type none \
    -ngl 99 -c 4096 -np 1 -fa on \
    -ctk f16 -ctv f16 --jinja --port 8088
```

### Draft
```console
#!/bin/bash

set -e

#build_dir="build-cpu-debug"
build_dir="build-cuda-89-release"

model=models/Qwen3-8B-Q4_K_M.gguf
draft=models/dspark-Qwen3-8B-Q8_0.gguf

cmd=llama-server

cmake --build ${build_dir} --target $cmd -j 12

$build_dir/bin/llama-server \
    -m $model \
    -md $draft \
    --spec-type draft-dspark --spec-draft-n-max 7 -ngld 99 \
    -ngl 99 -c 4096 -np 1 -fa on \
    -ctk f16 -ctv f16 --jinja --port 8088
```

#### Probe
```console
$ cat probe.sh
probe() {
  curl -fsS http://127.0.0.1:8088/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
      "messages": [{
        "role": "user",
        "content": "What happens when a browser requests https://example.com? Five bullet points."
      }],
      "temperature": 0,
      "top_k": 1,
      "seed": 42,
      "max_tokens": 512,
      "cache_prompt": false,
      "chat_template_kwargs": {"enable_thinking": false}
    }'
}
```

Probe baseline server:
```console
$ probe | jq -r '.choices[0].message.content'
- The browser checks if it has a cached copy of the website's SSL/TLS certificate.
- The browser initiates a TLS handshake with the server to establish a secure connection.
- The server responds with its SSL/TLS certificate, which the browser verifies against a trusted root certificate authority.
- If the certificate is valid, the browser and server agree on encryption settings and exchange keys to encrypt data.
- The browser proceeds to request the website's content over the secure connection.
```

Probe draft server:
```console
$ probe | jq -r '.choices[0].message.content'
- The browser checks if it has a cached copy of the website's SSL/TLS certificate.
- The browser initiates a TLS handshake with the server to establish a secure connection.
- The server responds with its SSL/TLS certificate, which the browser verifies against a trusted root certificate authority.
- If the certificate is valid, the browser and server agree on encryption settings and exchange keys to encrypt data.
- The browser proceeds to request the webpage content over the secure connection.
```
Notice the difference:
```console
- The browser proceeds to request the website's content over the secure connection.
                                         ↑
- The browser proceeds to request the webpage content over the secure connection.
```

If we run the CPU backend we get this (baseline):
```console
$ probe | jq -r '.choices[0].message.content' 
- The browser checks if it has a cached copy of the website's SSL/TLS certificate.  
- The browser initiates a TLS handshake with the server to establish a secure connection.  
- The server responds with its SSL/TLS certificate, which the browser verifies against a trusted root certificate authority.  
- If the certificate is valid, the browser and server agree on encryption settings and exchange keys to encrypt the communication.  
- The browser proceeds to request the website's content over the secure connection.
```
And this with speculative drafting:
```console
$ probe | jq -r '.choices[0].message.content'
- The browser checks if it has a cached copy of the website's SSL/TLS certificate.
- The browser initiates a TLS handshake with the server to establish a secure connection.
- The server responds with its SSL/TLS certificate, which the browser verifies against a trusted root certificate authority.
- If the certificate is valid, the browser and server agree on encryption settings and exchange keys to encrypt the communication.
- The browser proceeds to request the website's content over the secure connection.
```
Notice that these are identical which is what we would expect.


So running the speculative draft server and adding some output logging in
sampling.cpp's common_sampler_sample_and_accept_n I was able to print the token
id and the other candidates are for the token that represents `webpage`:
```console
0.10.348.594 I common_sampler_sample_and_accept_n: token id = 44610, str:  webpage
0.10.348.597 I draft = 11223, target = 44610, match = 0, row = 0
```
So the draft proposed token 11233, but this was rejectede (match=0), and the target
logit row used for verification was row 0:
```console
0.10.349.740 I token = 44610, logit = 37.4872627, piece = ' webpage'
0.10.349.742 I token = 3910,  logit = 37.3778076, piece = ' website'
0.10.349.742 I token = 3482,  logit = 35.4710083, piece = ' web'
0.10.349.743 I token = 11223, logit = 33.6743164, piece = ' requested'
0.10.349.743 I token = 3151,  logit = 31.249321,  piece = ' specific'
```
And ' webpage' is above in rank compared to ' website' so the sampling is work
as it should here, the correct token is being selected according to the logits.

Now, we can also see that ' website' has token id 3910. So we can run the baseline
model server and add logging to common_sample_sample when we see that token
and print out information about it:
```console
0.20.521.217 I common_sampler_sample: token id = 3910, str: ' website', row = 0
0.20.522.476 I token = 3910,  logit = 37.2676849, piece = ' website'
0.20.522.477 I token = 25316, logit = 33.4767532, piece = ' SSL'
0.20.522.478 I token = 2747,  logit = 33.0001755, piece = ' site'
0.20.522.479 I token = 15748, logit = 31.2881069, piece = ' certificate'
0.20.522.479 I token = 3538,  logit = 28.3665161, piece = ' server'

0.21.445.915 I common_sampler_sample: token id = 3910, str: ' website', row = 0
0.21.446.872 I token = 3910,  logit = 37.3920135, piece = ' website'
0.21.446.874 I token = 44610, logit = 37.3027039, piece = ' webpage'
0.21.446.874 I token = 3482,  logit = 35.3343048, piece = ' web'
0.21.446.875 I token = 11223, logit = 33.8154259, piece = ' requested'
0.21.446.875 I token = 3151,  logit = 31.3140221, piece = ' specific'
```
So we can see that we have:
```console
 Token           Baseline logit         Speculative logit
website 3910     37.3910135             37.3778076
webpage 44610    37.3027039             37.4872627
```
So there is a difference in the logits values before the sampling is done.

When the target model verifies the drafted tokens it does so in a batch, here
we have 8 tokens:
```console
0.08.345.820 I MMVQ launch:
type = q4_K, ncols_dst = 8, nwarps = 2, rows_per_block = 2, small_k = 0,
halve_iters = 0, fusion = 0, table = 0, cc = 890, grid = [2048,1,1], block = [32,2,1]
```
Notice that this will get 2 warps whereas the 1 token decodes will get 4:
```console
0.28.377.692 I Q projection: MMVQ, tokens = 1, cc = 890
0.28.377.699 I MMVQ launch: type = q4_K, ncols_dst = 1, nwarps = 4, rows_per_block = 1, small_k = 0, halve_iters = 0, fusion = 0, table = 0, cc = 890, grid = [4096,1,1], block = [32,4,1]
```
If we try an force the 8 token decode to use 4 warps:
```console
--- a/ggml/src/ggml-cuda/mmvq.cu
+++ b/ggml/src/ggml-cuda/mmvq.cu
@@ -451,6 +451,9 @@ static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {

 static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
     if (table_id == MMVQ_PARAMETERS_GENERIC) {
+        if (type == GGML_TYPE_Q4_K && ncols_dst == 8) {
+            return 4;
+        }
         switch (ncols_dst) {
             case 1:
             case 2:

```
The output become:
```console
$ probe | jq -r '.choices[0].message.content' 
- The browser checks if it has a cached copy of the website's SSL/TLS certificate.  
- The browser initiates a TLS handshake with the server to establish a secure connection.  
- The server responds with its SSL/TLS certificate, which the browser verifies against a trusted root certificate authority.  
- If the certificate is valid, the browser and server agree on encryption settings and exchange keys to encrypt data.  
- The browser proceeds to request the website's content over the secure connection.
```
Notice that this now matches the baseline output:
```console
- The browser proceeds to request the website's content over the secure connection.
```

So this seems to be an issue with how floating point addition is not associative
and these minor difference are causing issues. This worked on my local machine
which has an external RTX 4070. But this did not work on my DGX-Spark.


### new output
After updating master I was not able to reproduce the exact same output as above
instead the output now looks like this:
```console
spark $ probe | jq -r '.choices[0].message.content'
- The browser checks if the website's certificate is valid and issued by a trusted Certificate Authority (CA).  
- The browser initiates a TLS/SSL handshake with the server to establish an encrypted connection.  
- The server responds with its public key, allowing the browser to encrypt data for secure communication.  
- The browser verifies the server's identity using the certificate and ensures it matches the requested domain.  
- If everything is secure and valid, the browser proceeds to load the website's content over the encrypted connection.
```
So debugging this and logging what the 
```
common_sampler_sample_and_accept_n: draft = 576 (' The'), target = 576 (' The'), match = 1, row = 0
common_sampler_sample_and_accept_n: draft = 2943 (' client'), target = 6929 (' browser'), match = 0, row = 1
common_sampler_sample_and_accept_n: draft = 21308 (' sends'), target = 12341 (' checks'), match = 0, row = 0

common_sampler_sample: token id = 279, str: ' the', row = 0, source = backend candidates, candidates = 10

1.59.524.094 I token = 279,  logit = 24.2081871, piece = ' the'
2.03.078.162 I token = 421,  logit = 20.208252,  piece = ' if'
2.03.813.071 I token = 264,  logit = 17.2770329, piece = ' a'
2.04.532.872 I token = 1181, logit = 16.2600327, piece = ' its'
2.53.221.289 I token = 369,  logit = 15.8144836, piece = ' for'

common_sampler_sample_and_accept_n: draft = 279 (' the'), target = 421 (' if'), match = 0, row = 0

So trying to apply the same "fix" as above to for this to be correct, where we
updated mmvq.cu, we have to take into account that I'm running this on a
dgx-spark which uses a different table_id (MMVQ_PARAMETERS_GB10), and it also
uses more warps, 8 instead of 4 to match the 1-token kernel.

Baseline:
spark $ probe | jq -r '.choices[0].message.content'
- The browser checks if the website's certificate is valid and issued by a trusted Certificate Authority (CA).  
- The browser initiates a TLS/SSL handshake with the server to establish an encrypted connection.  
- The server responds with its public key, allowing the browser to encrypt data for secure communication.  
- The browser verifies the server's identity using the certificate and ensures it matches the requested domain.  
- If everything is secure and valid, the browser proceeds to load the website's content over the encrypted connection.

Speculative draft:
- The browser checks if it has a cached copy of the website's SSL/TLS certificate and the corresponding public key.
- The browser initiates a TLS handshake with the server to establish a secure, encrypted connection.
- The server responds with its SSL/TLS certificate, which includes its public key and is signed by a trusted Certificate Authority (CA).
- The browser verifies the certificate's authenticity and ensures it is valid for the domain `example.com`.
- If everything is valid, the browser and server agree on a shared encryption method and exchange keys to securely encrypt data for the session.

```

At one position the model computes the next token in two ways:
* Single: the token goes through the model alone (normal decoding)
* Batch : the same token goes through as row0 or an 8-token batch (spec decoding)

Just looking at the math the would produce identical logits. But on a GPU they
don't and when two candidate tokens are almost tied a tiny difference changes
which one wins. At pos 31 the logits were ` it` 36.5911 vs ` the` 36.5836 which
is a 0.0075 difference.

Floating point addition is not associative and how many warps share the work
decides the order of the additions. That was the MMVQ issue.

On my Intel NUC using a RTX 4070 the single decode used 4 warps, and batched
used 2 so the order differed. Forcing 4 warps for the batch "fixed" (I mean that
we can force the same output, not that this is a fix) it there.

The Spark uses 8 warps (halve_iters) so the batch needed 8. After that patch,
Qcur-0, Kcur-0, and Vcur-0 matched exactly.


### CUDA mat mul
Lets trace the CUDA matrix multiplication
```c++
static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        ...
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
```
```c++
static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
```
```console
(gdb) p src0->name
$3 = "blk.0.attn_q.weight", '\000' <repeats 44 times>
(gdb) p src1->name
$4 = "attn_norm-0", '\000' <repeats 52 times>
(gdb) p dst->name
$5 = "Qcur-0", '\000' <repeats 57 times>

(gdb) p dst->ne
$6 = {4096, 27, 1, 1}
(gdb) p src0->ne
$7 = {4096, 4096, 1, 1}
(gdb) p src1->ne
$8 = {4096, 27, 1, 1}
```
So this multiplication contains 27 tokens and our prompt looked like this:
```console
        "content": "What happens when a browser requests https://example.com? Five bullet points."
```

```console
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[0]]
$15 = {text = "<|im_start|>", score = 0, attr = LLAMA_TOKEN_ATTR_CONTROL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[1]]
$16 = {text = "user", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[2]]
$17 = {text = "Ċ", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[3]]
$18 = {text = "What", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[4]]
$19 = {text = "Ġhappens", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[5]]
$20 = {text = "Ġwhen", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[6]]
$21 = {text = "Ġa", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[7]]
$22 = {text = "Ġbrowser", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[8]]
$23 = {text = "Ġrequests", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[9]]
$24 = {text = "Ġhttps", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[10]]
$25 = {text = "://", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[11]]
$26 = {text = "example", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[12]]
$27 = {text = ".com", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[13]]
$28 = {text = "?", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[14]]
$29 = {text = "ĠFive", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[15]]
$30 = {text = "Ġbullet", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[16]]
$31 = {text = "Ġpoints", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[17]]
$32 = {text = ".", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[18]]
$33 = {text = "<|im_end|>", score = 0, attr = LLAMA_TOKEN_ATTR_CONTROL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[19]]
$34 = {text = "Ċ", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[20]]
$35 = {text = "<|im_start|>", score = 0, attr = LLAMA_TOKEN_ATTR_CONTROL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[21]]
$36 = {text = "assistant", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[22]]
$37 = {text = "Ċ", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[23]]
$38 = {text = "<think>", score = 0, attr = LLAMA_TOKEN_ATTR_USER_DEFINED}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[24]]
$39 = {text = "ĊĊ", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[25]]
$40 = {text = "</think>", score = 0, attr = LLAMA_TOKEN_ATTR_USER_DEFINED}
(gdb) p model->vocab->pimpl->id_to_token[ubatch.token[26]]
$41 = {text = "ĊĊ", score = 0, attr = LLAMA_TOKEN_ATTR_NORMAL}
```
I've added tracing so that I can see which underlying kernels will be used:
```c++
    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        if (trace_q) {
            GGML_LOG_INFO("mul_mat trace [%s]: FWHT\n", dst->name);
        }
        return;
    }
```
The functions check if the current operation can be executed as a Fast
Walsh-Hadamard Transform (FWHT):
```c++
bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}
```
Quantized buffers allocate a bit more than the tensor needs and this needs to
be cleared in that case.
```c++
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
```
```c++
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
```
```console
(gdb) p cc
$44 = 1210
(gdb) p warp_size
$45 = 32
```
In common.cuh we can see the cc is for GB10 (DGX Spark):
```c++
#define GGML_CUDA_CC_DGX_SPARK       1210
```
And my RTX-4070 would be 890 `ADA_LOVELACE`.

Next we check if unquanitzed floating point (F32, F16, and BF16) matrix-vector
can be performed with the current src0, which is the weight tensor. There is a
also the counter part which is `ggml_cuda_mul_mat_vec_f`.
```c++
    if (ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11)) {
        if (trace_q) {
            GGML_LOG_INFO("mul_mat trace [%s]: MMVF, tokens = %lld, cc = %d\n", dst->name, (long long) ne11, cc);
        }
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
```
In our current case the type of src0 is `GGML_TYPE_Q4_K` so this block will not
be entered.

To clarify the function naming here:
```console
mul_mat_[vec]_[f / q]
```
If vec is specified then this is matrix vector multiplication (Level 2 BLAS/GEMV)
which is optimized for single-token generation or very small token batches (less
than 8) which is the case for draft decoding later.

```console
(gdb) n
60.18.930.178 I mul_mat trace [Qcur-0]: MMQ, tokens = 27, cc = 1210
2025	        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
```

```console
(gdb)  br ggml-cuda.cu:2418 if dst->ne[1] == 8
```
```console
(gdb) n
mul_mat trace [Qcur-0]: dispatch entry, weight = 'blk.0.attn_q.weight' (q4_K), input = 'attn_norm-0' (f32), output = 'Qcur-0', tokens = 8, device = 0

mul_mat trace [Qcur-0]: MMVQ, tokens = 8, cc = 1210

MMVQ launch: type = q4_K, ncols_dst = 8, nwarps = 8, rows_per_block = 2,
small_k = 0, halve_iters = 0, fusion = 0, table = 6, cc = 1210,
grid = [2048,1,1], block = [32,8,1]
```
So this is using a matrix-matrix quantized kernel.

If we force both single-token and 8-token batches through the same kernel we
get the following output.

Baseline:
```console
spark $ probe | jq -r '.choices[0].message.content'
- The browser checks if it has a cached copy of the website's SSL/TLS certificate and the corresponding public key.  
- The browser initiates a TLS handshake with the server to establish a secure, encrypted connection.  
- The server responds with its SSL/TLS certificate, which includes its public key and is signed by a trusted Certificate Authority (CA).  
- The browser verifies the certificate's authenticity and ensures it is valid for the domain `example.com`.  
- If everything is valid, the browser and server agree on a shared encryption method and exchange keys to securely encrypt data for the session.
```
```console
- The browser checks if it has a cached copy of the website's SSL/TLS certificate and the corresponding public key.  
- The browser initiates a TLS handshake with the server to establish a secure, encrypted connection.  
- The server responds with its SSL/TLS certificate, which includes its public key and is signed by a trusted Certificate Authority (CA).  
- The browser verifies the certificate's authenticity and ensures it is valid for the domain `example.com`.  
- If everything is valid, the browser and server agree on a shared encryption method and exchange keys to securely encrypt data for the session.
```

There seems to be 2 difference between single-token and batch evaluation in play:
1) MMVQ (Q4_K/Q6_K weights) 1 token used 8 warps (halve_iters so only on Spark?)
   and for 8-token batch 2 warps will be used. This causes the addition order issue.

2) Flash attention, 1 token uses VEC kernel and Q in F32. 8 token batch uses MMA
   kernel (tensor cores) Q in F16 which causes a precision issue with 



So for flash attention we have the following path:
```c++
#4  0x0000fffff3b3d0e4 in ggml_cuda_compute_forward (ctx=..., dst=0xaaaaac1203a0)
    at /home/danbev/work/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:2529
2529	            ggml_cuda_flash_attn_ext(ctx, dst);
```
Which delegates to fattn.cu:
```c++
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}
```

```c++
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
```
So this is pool of memory allocated using CUDA malloc and this will be used
for quantizing the activation input tensor which is of type F32. The weight in
this case if Q4_K but this will quantize the input tensor to Q8_1:
```c++
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(
            src1_d,          // input f32 activations
            nullptr,         // ids for MoE
            src1_q8_1.get(), // output which is the pool scratch buffer allocated above
            src0->type,      // 
            ne10,
            s11,
            s12,
            s13,
            ne10_padded,
            ne11,
            ne12,
            ne13,
            stream);
    }
```


Base output:
spark $ probe | jq -r '.choices[0].message.content'
- The browser checks if it has a cached copy of the website's SSL/TLS certificate and the corresponding public key.  
- The browser initiates a TLS handshake with the server to establish a secure, encrypted connection.  
- The server responds with its SSL/TLS certificate, which includes its public key and is signed by a trusted Certificate Authority (CA).  
- The browser verifies the certificate's authenticity and ensures it is valid for the domain `example.com`.  
- If the certificate is trusted and valid, the browser proceeds to establish an encrypted connection and requests the website's content.

Speculative output:
spark $ probe | jq -r '.choices[0].message.content'
- The browser checks if it has a cached copy of the website's SSL/TLS certificate and the corresponding public key.  
- The browser initiates a TLS handshake with the server to establish a secure, encrypted connection.  
- The server responds with its SSL/TLS certificate, which includes its public key and is signed by a trusted Certificate Authority (CA).  
- The browser verifies the certificate's authenticity and ensures it is valid for the domain `example.com`.  
- If the certificate is trusted and valid, the browser proceeds to establish an encrypted connection and requests the website's content.


So a single token decode is processed by `mul_mat_vec_q` and it will use
8 warps.
In mmvq.cu we have:
```console
(cuda-gdb) p ncols_x
$1 = 4096
(cuda-gdb) p qk
$2 = 256

(cuda-gdb) p qi
$3 = 32
(cuda-gdb) p vdr
$4 = 2
(cuda-gdb) p nwarps
$5 = 8

```


In mmvq.cu we have:
```console
(cuda-gdb) p blocks_per_row_x
$7 = 16

(cuda-gdb) p vdr
$11 = 2

(cuda-gdb) p nwarps
$9 = 4

(cuda-gdb) p blocks_per_iter       // 2 * nwarps
$8 = 8

(cuda-gdb) p qi
$10 = 32


```
A row of 4096 values is 4096/256 = 16 Q4_K superblocks. Each super block is
handled by 16 threads.
```console
nwarps  threads/block   superblocks per iter      loop iterations
2          64               4                        4
4          128              8                        2
8          256              16                       1
``` 

What is ki? The number of values in one quant block. For example, we have
`GGML_TYPE_Q4_K` the following:
```console
(cuda-gdb) p qk
$6 = 256
```

What is qr? Quant ratio, value packed per byte. 4-bit, 2 bytes, 8-bit one byte)
Q4_K has two values per nibble.

What is qi? number of 32-bit ints holding the blocks quants (the quantized
values). qk / (4 * qr)


What is vdr? Vector dot ratio, how many of those ints one thread handles per
vec_dot call.

