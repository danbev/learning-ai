### ThinkingMachines Inlking models
I'll be using Inkling-2-Mini-NVFP4.gguf in this document.

#### No RoPE
So Inkling2 at least does not use RoPE. Recall that RoPE rotates Q and K before
the attetion dot product is computed. That is done by rotating pairs of values
in the vectors which enables positional information to be incorporated in the
vectors but the distances, the meaning is kept. Here there is not rotation and
instead the positional information is added to the result of the attention dot
product. 

By not using RoPE we no longer have the version information in side the
attention which means tokens close to each other might not be reflected enough.
So we add a convolution to gather this from neighbouring tokens and then add
that into the mix some how.

So imagine we have X which is the input to the current layer. First X is
projected into K, and then we have a short convolution run on K before Q/K
normalization. Q does not get convolved.
```c++
        ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
```
X is projected, and a short causal 1D convolution mixes each token with its
immediate neighbors (t, t-1, ...) so local word order is incorporated directly
into the vector.

X is projected info V and the short convolution is run on V before the attentions
weighted sum.
```c++
        ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
```

The same convolution is also run on the attention output, before the residual
add.
```c++
        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, bias, sinks, 1.0f/sqrtf(n_embd_head), il);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, inputs[0])));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
```
And the attention is a pure semantic match and does not have any rotational
positional information like it does in models that use RoPE.

The again on the MLP/MoE output, before the residual add.
```console
    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);
```

To be able to do this, to look back at tokens we need to maintain some history
as we are generating one token at a time. And we have 4 different convolutions
and the need to have state stored for them, they have their own history and they
are separate for each layer as well. For a convolution kernel of 4 that is the
previous 3 tokens.

