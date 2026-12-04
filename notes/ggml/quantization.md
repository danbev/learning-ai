## GGML Quantization
In broad terms this is about taking a floating point number like a single
precision floating point number (32 bits), or a half precision floating point
number (16 bits), and converting it to a fixed point number with a fixed number
of bits. We do this to save space and memory and also to speed up computations.

The type of quantization to use is not just a matter of the level of precision
that we want to maintain which I thought initially, but the actual data that we
are quantizing also matters and should influence the choice of the quantization
strategy/type. I'm just mentioning this as it was not obivious to me at first,
and I'll include examples that illustrate this.

One thing that was not obvious to me at first is the type of quantization
depends on what the backend can handle efficiently. For example if a backend has
uppport for int 8 operations using 8 bit quantization might seem like the best
choice. This way there is no dequantization required if the data is packed in
int8 format. This felt intuitive to me but it is actually still more efficient
to use 4 bit quantization and then dequantize to int8 because memory transfers
are the bottleneck not the computation. For this to be possible the backend must
be able to dequantize efficiently and also do this on the device itself or there
will still be a memory transfer bottleneck. This is why we often see
dequantization kernels/functions in backends.

### Symmetric quantization
This is where we map zero in the original data range to zero in the quantized
representation.

### Asymmetric quantization
This type of quantization allows for a non-zero offset in the quantized, so the
zero point can be shifted making it asymmetric with respect to zero in the
original data range. This is useful when the data has a non-zero mean or
when the distribution of values is not centered around zero.

### scale
So in the following we have a range of float values represented by by `r_min`
and `r_max`, and a range of quantized values represented by `q_min` and `q_max`.
```
         (r_max - r_min)         floating point range
scale =  ---------------         --------------------
         (q_max - q_min)           quantized range
```
Notice that the scale is just the ratio of the distance/range of the floating
point values and the quantized values. I might help to view these as points in
a coordinate system.
```
Float Values (r)
     ↑
 2.4 |────────────────●  ← Point 2: (q_max, r_max) = (15, 2.4)
     │               ╱
 1.2 │            ╱
     │         ╱
 0.0 │      ╱
     │   ╱
-1.2 ●╱──────────────────→ Quantized Values (q)
     0     5    10    15
     ↑
Point 1: (q_min, r_min) = (0, -1.2)

So we have two points:
(0, -1.2)
(15, 2.4)

        (r_max - r_min) = (2.4 - (-1.2))   3.6
scale = ------------------------------- = ------ = 0.24
        (q_max - q_min) = (15  -  0         15
```
Notice that this is just like caculating the slope (y2 - y1) / (x2 - x1). So
this tells us that for every 1 unit increase in the quantized values we have
0.24 unit increase in the floating point values.
```
quantized 0  → float -1.2
quantized 1  → float -0.96
quantized 2  → float -0.72
quantized 3  → float -0.48
quantized 4  → float -0.24
quantized 5  → float 0.0
quantized 6  → float 0.24
quantized 7  → float 0.48
quantized 8  → float 0.72
quantized 9  → float 0.96
quantized 10 → float 1.2
quantized 11 → float 1.44
quantized 12 → float 1.68
quantized 13 → float 1.92
quantized 14 → float 2.16
quantized 15 → float 2.4
```

To quantize a float, a value on the y axis, we calculate the distance from the
minimum value on the y axis, `r_min`, which is how far up the y axis am I from
the starting point. And then we want to figure out, so if each x-step moves me
0.24 unit up the y axis, how many x-steps do I need to take to travel the
distance calculated. For this we use the scale:
```
quantized_value = round((float_value - r_min) / scale)

Example float -1.2:
quantized_value = round((-1.2 - (-1.2)) / 0.24)
                = round((0) / 0.24)
                = round(0) = 0

Example float -0.96:
quantized_value = round((-0.96 - (-1.2)) / 0.24)
                = round((0.24) / 0.24)
                = round(1) = 1

Example float 0.0:
quantized_value = round((0.0 - (-1.2)) / 0.24)
                = round((1.2) / 0.24)
                = round(5) = 5
```
So we are taking the float value, the y axis value, and subtracting the minium.

To dequantize we do:
```
float_value = scale * quantized_value + offset
offset      = r_min - (scale * q_min)

offset = -1.2 - (0.24 * 0) = -1.2

Example:
Quantized Value: 0
float_value = 0.24 * 0 + (-1.2) = -1.2

Quantized Value: 1
float_value = 0.24 * 1 + (-1.2) = -0.96
```
Notice that this is basically `y = mx + b`:
```
float_value = scale × quantized_value + offset
     ↑           ↑         ↑             ↑
   y-axis     slope      x-axis      y-intercept
```
And this is called linear quantization.

### zero point
```
zero_point = round(q_min - (r_min / scale))
```

### `ggml_half`
This typedef is defined in `ggml/src/ggml-common.h`:
```c
typedef uint16_t ggml_half;
```
So this is an unsigned 16 bit integer, that is 2 bytes. And unsigned meaning
that it can only store positive values.

### `ggml_half2`
This typedef is defined in `ggml/src/ggml-common.h`:
```c
typedef uint32_t ggml_half2;
```
And this is a 32 bit unsigned integer, that is 4 bytes, and like `ggml_half` it
can only store positive values.

### Blocks
In the coming sections we will look at types that are used in ggml and they all
start with `block_`. It was not clear to me what this meant and why blocks are
used. Blocks are simply tensors that are divided into blocks of a certain size
and then quantized individually.

As we will see we have a scaling factor when we quantize which is calculated
based on the maximum value in the block. If just one or a few data points are
extreme outliers (very high or very low compared to the rest of the data), they
can disproportionately influence the scale factor. This is because the scale
factor is often chosen to accommodate the maximum absolute value in the tensor.

So instead, the tensors are flattened into vectors and then divided into blocks
of a certain size like 32, 64, or 128 elements. Each block is then scaled
individually based on its own max absolute value. Outliers affect only the block
they are in, rather than the entire dataset. 

### Per tensor scale
So we discussed blocks in the previous section and I would have though that was
the end of it, that we use blocks and we would be good to go.
What I mean is that if we already take 16 value blocks we have a scale for them,
which means we have scaled down the value of the actual values. And multiple of
these 16 value blocks can make up a tensor. In my mind we don't need the
additional per-tensor scale because we have already scaled down the values per
block?

This issue is that the E4M3 scale factor has a limited range (max around 448).
Now if we have a block of 16 values:
```
  [0.2, 0.01, -0.1, 1.0, 5000.0, 0.5, -1.0, -0.003]
```
To fit this into NVPF4 (max representable code is 6.0) we need a block scale.
To fit 1000.0 into this the scale will need to be:
```console
5000.0 / 6.0 = 833.3
```
This will overflow as the max representable code is 448. So this will be set to
448 and we have lost precision for this value in this block, instead scaled value
representing 5000.0 we have 448.0 * 6.0 = 2688.0 which is a significant loss of
precision.

Now, if we apply a per-tensor scale of 2.0:
```console
  [0.1, 0.005, -0.05, 0.5, 2500.0, 0.25, -0.5, -0.0015]
```
The outlier becomes 2500.0 and the scale becomes:
```console
2500.0 / 6.0 = 416.7
```
And this is less than the max representable code of 448 so we can represent this
value.

If a tensor has larger values then those will not be able to be represented. So
we can use a scale for the tensor as a whole, to shrink the entire tensor so
that it fits into the -3.0 - 3.0 range.

So we would first scale the tensor values down, perform the operations on the
4-bit range and then scale them up again.

Now, the weights of the model would already be in NVFP4 format if the model
supports that. But activation tensors usually are in a higher precision.

1) The weights are stored as 4-bit floats.
2) Every 16 weights for a block that share one 8-bit float (F8) scale.
3) The tensor as a "global" scale which is a 32-bit float (F32).
4) The GPU performs the F4xF8 part in a tensor core.
5) The GPU multiplies the result from above by the F32 tensor scale.

For example:
```
Weight value: 30.0      we can't store this in 4 bits so we use 10 as the scale
Scaled value:  3.0
```
So the hardware sees 3.0

### block_nvfp4
```c++
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16  // sub-block size for per-group scales
typedef struct {
    uint8_t d[QK_NVFP4/QK_NVFP4_SUB]; // UE4M3 scales (4 bytes, one per 16-element sub-block)
    uint8_t qs[QK_NVFP4/2];           // packed 4-bit E2M1 values (32 bytes)
} block_nvfp4;
```
So this can hold 32 bytes. And we are dealing with 4-bit values so we can have
64 quantized values per such a block. That is 4 blocks, and therefor we also
have d of size 4 so that each one has a scale. The scale is an unsigned E4M3
float value.

Notice the lack of a global scale.

For the weights in the model this scale is determined offline when the model
is quantized. This is done by looking at the weights in a tensor/layer, finding
the distribution, and picking a global scale value that prevents local F8
scales from hitting their 448.0 limit. This scale value is stored in a .scale
tensor in the model.

For activations which change for every prompt we calculate the scale value on
the fly.

And we have to apply both to the result of the kernel operation to ensure that
the data is in the correct scale for the next layer.

So this would look something like this:
* Reduction (The Prologue)
Before doing the math, the kernel looks at the incoming hidden states (the
activations) and calculates the AMAX (absolute max).

* Scale Discovery
It uses that AMAX to generate the S_g (scale global) for the activations.

* Performs the GEMM operation

* Epilog
It applies both the Weight S_g (from the file) and the Activation S_g (it is just
calculated) to the final result.


### NVFP4 type
NVIDIA’s proprietary microscaling 4-bit floating-point format introduced with
the Blackwell (B100/B200/GB200) GPU architecture. It is accelerated natively by
Blackwell’s 5th-generation Tensor Cores to deliver 2x the compute throughput and
bandwidth efficiency of FP8.

This has three "layers"
* Element payload (E2M1 FP4)
  Encoding 1 sign bit, 2 exponent bits, and 1 mantissa bit.
```console
Effective Exponent = E_stored - Bias
```
For normal numbers where E_stored > 0 the significand has an implicit leading 1:
```console
1.M
```
For subnormals where E_stored = 0 the significand has an implicit leading 0:
```console
0.M
```

Recall that in binary scientific notation every non-zero number is written with
exactly one non-zero digit before the binary point:
```console
              1.b₀b₁b₂... * 2^k
              ↑
            only options of a single slot is 0 or 1 so 1 is the only
            non-zero digit that exists (in comparision i base 10 we have 1-9)
```
Because a normalized binary number is guaranteed to start with this 1. the
hardware does not spend an actual bit storing it.
So while we only have a single bit for the mantissa the ALU will automatically
prepend a hidden 1. before M0:
```console
significand = (1.M0)₂
```
So with one single bit we actually get two options:
```console
M₀ = 0 -> (1.0)₂ = 1.0
M₁ = 1 -> (1.1)₂ = 1 + 1/2 = 1.5

2^0 
  1. 1/2  1/4   1/8   ...
  1. 0.5  0.25  0.125 ...
```
There is an exceptions to this, when both E1 and E0 bits are 0 (00) then the
hardware will flip the hidden bit from 1 to 0 so that we can represent zero.


Now we have 2 bits for the exponent so that only gives us 00, 01, 10, 11 but
we combine them with the single matissa bit:
```console
E1E0   M0      Interpretation  Calculation  Final Value   bin    dec
--------------------------------------------------------------------
00     0       Zero            ±0.0×2⁰      0.0           000     0
00     1       Subnormal       ±0.5×2⁰      0.5           001     1
01     0       Normal (2⁰)     ±1.0×2⁰      1.0           010     2
01     1       Normal (2⁰)     ±1.5×2⁰      1.5           011     3
10     0       Normal (2¹)     ±1.0×2¹      2.0           100     4
10     1       Normal (2¹)     ±1.5×2¹      3.0           101     5
11     0       Normal (2²)     ±1.0×2²      4.0           110     6
11     1       Normal (2²)     ±1.5×2²      6.0           111     7

And the sign bit can either be 1 or 0:

0000      +0.0
0001      +0.5
0010      +1.0 
0011      +1.5
0100      +2.0
0101      +3.0
0110      +4.0
0111      +6.0

1000      -0.0
1001      -0.5
1010      -1.0 
1011      -1.5
1100      -2.0
1101      -3.0
1110      -4.0
1111      -6.0

Values: -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0, +0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 
```

* Block scale. 8-bits E4M3 shared accross 8 bytes
  So not just powers of two here.

* Global scale/tensor scale. 32-bit float passed via kernel args.

```console
x_i = S_outer * S_inner * V_E2M1_i
```
```console
                              8
Effective bits/element = 4 + --- = 4.5 bits/element
                             16
```

Global scale
```console
           max(|X|)   (amax, absolute max)
S_outer = ----------
           6 * 448    (range)
           ↑    ↑
        E2M1   E4M3

|X|  absolute value of each element in X
max  selects the largest absolue value
```
About the ranges:
E4M3:
```console
1 sign bit      (S) 
4 exponent bits (E)
3 matissa bits  (M

4 bit exponent: Bias = 2^(k-1) -1 = 2⁴⁻¹ - 1 = 8 - 1 = 7

Effective exponent for values where E > 0:
Effective exponent = E_stored - 7
```
In classical IEEE 754 an exponent of all 1s (E=1111) is reserved for +-INF and
NaN. But in an 8-bit float E=15 is available for standard numbers except for
when all the mantissa bits are also 1s (1111111 = NaN). The largest finite
mantissa is therefor when E=15 is 110₂. So if we set all the bits to their max:
```console
Sign bit (S): 0     (+1)
Exponent (E): 1111  (15 in dec)
Mantissa (M): 110

scale = 2^(E-Bias) = 2¹⁵⁻⁷ = 2⁸ = 256
```
And the hardware prepends the implicit leading bit (1.):
```console
Significand = (1.M₂M₁M₀)₂ = (1.110)₂
Significand = 1 + (1 * 2⁻¹) + (1 * 2⁻²) + (0 * 2⁻³)

2^0  2⁻¹  2⁻²   2⁻³
  1. 1/2  1/4   1/8   
  1. 0.5  0.25  0.125

Significand = 1 + 0.5 + 0.25 + 0 = 1.75

Max value = 1.75 * 256 = 448.0
```

One thing to keep in mind is that this causes a physical limit for the hardware
regarding the maximum values we can store:
```console
ceiling = max(V_E2M1) * max(S_block) = 6.0 * 448.0 = 2688.0
```
Any tensor whose absolute max is larger than 2688.0 would physically overflow
the FP8 block scales. And if an entire tensor has numbers clustered around
10⁻⁴ they would completely underflow the smallest representable FP8 number(2⁻⁹
≈  0.000195). By normalizing the entire matrix so that its largest absolute value
lands exactly at the format's ceiling of 2866.0, which is why the do this.

Inner/block scale:
```console
                           max_i_block(|x_i/S_outer)
s_inner = quantize_to_fp8( ------------------------- )
                                   6.0
```
S_outer already centered the the global magnitude so S_inner_b only has to
resolve the local variance between the adjacent tokens. So we are dividing each
block element by the global scale and then taking the max of all of them and
normalizing to 6.0 which is the E2M1 scale. And this is a E4M3 value.

We can then use the global and block scale to create the E2M1 value for each
element in the block:
```console
                              x_i
V_E2M1_i = round_to_fp4( -------------------  )
                          S_outer * S_inner_b
```

So lets say we have the following tenor and we want to store it in NVFP4:
```console
a = [...}
```

So to break this down a bit, one quantized value in NVFP4 consists of 4 bits
in E2M1 of the actual quantized value, plus a 8 bit in E4M3 (inner scale), and
then a global scale in FP32 (4-bytes, 32 bits). But since both the inner scale
and global scale are shared, we are actually always working with 16 elements:
```console
byte 0 [0 1 2 3][4 5 6 7]         byte [0 1 2 3 4 5 6 7]
byte 1 [0 1 2 3][4 5 6 7]                      ↑
byte 2 [0 1 2 3][4 5 6 7]                     E4ME
byte 3 [0 1 2 3][4 5 6 7]
byte 4 [0 1 2 3][4 5 6 7]
byte 5 [0 1 2 3][4 5 6 7]
byte 6 [0 1 2 3][4 5 6 7]
byte 7 [0 1 2 3][4 5 6 7]
           ↑        ↑
          E2M1     E2M1
        
global: [0 1 2 3 ..                                               31]
```

```console
[Global Memory]
  ├── Packed Weights (4-bit E2M1, 2 per byte)
  ├── Block Scales   (8-bit E4M3, 1 per 8 bytes of weight)
  └── Global Scale   (32-bit float, passed via kernel args)
         │
         ▼
[Tensor Core / MMA Stage]
  Tensor Core takes (Packed Weights + Block Scales) directly
  Accumulates dot products into FP32 registers
         │
         ▼
[Epilogue Stage]
  Thread multiplies FP32 accumulator by (Global Scale A * Global Scale B)
         │
         ▼
[Output to Global Memory] (FP16 / BF16 / FP32)
```



### nvfp4 model conversion
I'm not sure where to put this but I need to understand how these tensor are
handled in the model conversion (convert_hf_to_gguf.py).

In the script when prepare_tensors is called (which is called from the write 
method) we have the following code:
```python
    def prepare_tensors(self):
        # detect NVFP4 quantization (ModelOpt format)
        quant_algo =   (self.hparams.get("quantization_config") or {}).get("quant_algo")
        quant_method = (self.hparams.get("quantization_config") or {}).get("quant_method")
        quant_layers = (self.hparams.get("quantization_config") or {}).get("quantized_layers") or {}
        quant_config_file = self.dir_model / "hf_quant_config.json"

        if (not quant_algo or not quant_layers) and quant_config_file.is_file():
            with open(quant_config_file, "r", encoding="utf-8") as f:
                hf_quant_config = json.load(f)
                quant_config = hf_quant_config.get("quantization") or {}
                producer = hf_quant_config.get("producer") or {}
                producer_name = (producer.get("name") or "").lower()
                if quant_method is None:
                    self.hparams.setdefault("quantization_config", {})["quant_method"] = producer_name
                quant_algo = quant_config.get("quant_algo", quant_algo)
                quant_layers = quant_config.get("quantized_layers", quant_layers) or {}

        # Some models use per-tensor quant_algo (e.g. "MIXED_PRECISION" with
        # per-layer NVFP4/FP8) instead of a single global "NVFP4" value.
        if quant_algo != "NVFP4":
            if any(v.get("quant_algo") == "NVFP4" for v in quant_layers.values() if isinstance(v, dict)):
                quant_algo = "NVFP4"

        self._is_nvfp4 = quant_algo == "NVFP4"
```
So this part is about detecting the quantization type from either the config.json
or a separate hf_quant_config.json.

Following that we have:
```python
        # NVFP4 weights are repacked and written directly to gguf_writer.
        # This must run before dequant_model so NVFP4 tensors are removed
        # from model_tensors, leaving only non-NVFP4 (e.g. FP8) for dequant.
        if self._is_nvfp4:
            self._generate_nvfp4_tensors()

        self.dequant_model()
```
Notice that this is done before dequant_model().
In the original model, for every linear layer, like self_attn.q_proj we will
have 3 tensors:
* .weight         int8    Packed 4-bit nibbles, so E2M1 values per byte.
* .weight.scale   e4m3    Local block/inner scales, one for every 16 weights
* .weight.scale2  float32 The global scale, one for the entire tensor.

Lets take a look at a concrete model:
```console
(venv) spark $ python -m pdb ./convert_hf_to_gguf.py /home/danbev/work/models/nvidia/Phi-4-reasoning-plus-NVFP4
(Pdb) b convert_hf_to_gguf.py:742
(Pdb) c
(Pdb) l .
737
738  	        del experts, merged
739
740  	    def prepare_tensors(self):
741  	        # detect NVFP4 quantization (ModelOpt format)
742 B->	        quant_algo = (self.hparams.get("quantization_config") or {}).get("quant_algo")
743  	        quant_method = (self.hparams.get("quantization_config") or {}).get("quant_method")
744  	        quant_layers = (self.hparams.get("quantization_config") or {}).get("quantized_layers") or {}
745  	        quant_config_file = self.dir_model / "hf_quant_config.json"
746
747  	        if (not quant_algo or not quant_layers) and quant_config_file.is_file():

(Pdb) pp self.hparams.get("quantization_config")
{'config_groups': {'group_0': {'input_activations': {'dynamic': False,
                                                     'group_size': 16,
                                                     'num_bits': 4,
                                                     'type': 'float'},
                               'targets': ['Linear'],
                               'weights': {'dynamic': False,
                                           'group_size': 16,
                                           'num_bits': 4,
                                           'type': 'float'}}},
 'ignore': ['lm_head'],
 'kv_cache_scheme': {'dynamic': False, 'num_bits': 8, 'type': 'float'},
 'producer': {'name': 'modelopt',
              'version': '0.37.0.dev5+g76fb12d47.d20250905'},
 'quant_algo': 'NVFP4',
 'quant_method': 'modelopt'}

-> if self._is_nvfp4:
(Pdb) p quant_algo
'NVFP4'
(Pdb) p quant_method
'modelopt'
(Pdb) p self._is_nvfp4
True
```
So in this case we will call:
```python
        # NVFP4 weights are repacked and written directly to gguf_writer.
        # This must run before dequant_model so NVFP4 tensors are removed
        # from model_tensors, leaving only non-NVFP4 (e.g. FP8) for dequant.
        if self._is_nvfp4:
            self._generate_nvfp4_tensors()
```
Which looks like this:
```python
    def _generate_nvfp4_tensors(self):
        # Per-layer expert merging to avoid holding all experts in memory
        expert_blocks: dict[tuple[int, str], list[tuple[int, np.ndarray]]] = {}
        expert_scales: dict[tuple[int, str], list[tuple[int, float]]] = {}
        expert_input_scales: dict[tuple[int, str], list[tuple[int, float]]] = {}
        expert_shapes: dict[tuple[int, str], list[int]] = {}
        n_experts = self.find_hparam(["num_local_experts", "num_experts"], optional=True) or 0
        consumed: list[str] = []

        for name in list(self.model_tensors.keys()):
            if not name.endswith(".weight"):
                continue
            scale_name = name.replace(".weight", ".weight_scale")
            scale2_name = name.replace(".weight", ".weight_scale_2")
            input_scale_name = name.replace(".weight", ".input_scale")
```
So this is going to iterate over all the tensors in this model.
```console
(Pdb) p len(self.model_tensors.keys())
803
```
But only those that have a .weight suffix. And these are the three tensors we
mentioned previously. And we only process if the scale_name is in the model. If
we inspect the original model we can get see these tensors:
```console
(venv) spark $ ./scripts/utils/inspect-org-model.py --list-all -s
...
model.layers.0.mlp.down_proj.input_scale     F32     []             4.00 B
model.layers.0.mlp.down_proj.weight          U8      [5120, 8960]  43.75 MB
model.layers.0.mlp.down_proj.weight_scale    F8_E4M3 [5120, 1120]   5.47 MB
model.layers.0.mlp.down_proj.weight_scale_2  F32     []             4.00 B
```
Now, `input_scale` is the global scale for the incoming hidden states, per tensor
so just a single value. So this is an example of where the scaling is not done
dynamically but instead this has been calibrated and store during the quantization
process.
And the three other are the tensors related to the NVFP8 weights.
```console
(Pdb) c
> /home/danbev/work/llama.cpp/convert_hf_to_gguf.py(651)_generate_nvfp4_tensors()
-> weight = LazyTorchTensor.to_eager(self.model_tensors[name]())
(Pdb) p name
'model.layers.0.mlp.down_proj.weight'
```
```python
            weight = LazyTorchTensor.to_eager(self.model_tensors[name]())
            scale = LazyTorchTensor.to_eager(self.model_tensors[scale_name]())
```
So the arguments here is `self.model_tensors[name]()` which is a "lazy" call, 
```console
(Pdb) p self.model_tensors[name]()
<__main__.LazyTorchTensor object at 0xeea460bc8ec0>
```
So this object just contains metadata information about where this tensor is, like
a pointer to the correct .safetensor file:
```console
(Pdb) pp self.model_tensors[name]().__dict__
{'_args': (LocalTensor(dtype='U8',
                       shape=(5120, 8960),
                       data_range=LocalTensorRange(filename=PosixPath('/home/danbev/work/models/nvidia/Phi-4-reasoning-plus-NVFP4/model-00001-of-00002.safetensors'),
                                                   offset=1458139872,
                                                   size=45875200)),),
 '_data': None,
 '_func': <function LazyTorchTensor.from_local_tensor.<locals>.<lambda> at 0xeea460aa37e0>,
 '_kwargs': {},
 '_meta': tensor(..., device='meta', size=(5120, 8960), dtype=torch.uint8)}
```
The `to_eager` function will take this lazy object information and read the
tensor data into memory.
```console
(Pdb) p weight
tensor([[ 19, 191, 223,  ..., 206,  54, 154],
        [186,  92,  42,  ...,  65, 156, 151],
        [ 50,  71, 214,  ...,  85,  17, 196],
        ...,
        [109,  22, 214,  ..., 105, 185, 139],
        [103,  54, 197,  ..., 157,  10, 199],
        [ 80, 245,  80,  ..., 221, 250, 118]], dtype=torch.uint8)

(Pdb) p scale
tensor([[ 8.0000,  9.0000,  8.0000,  ...,  7.5000,  5.5000,  6.0000],
        [ 6.5000, 11.0000,  5.0000,  ...,  6.5000,  4.0000,  7.5000],
        [ 6.0000,  6.5000,  5.5000,  ...,  7.5000,  6.0000,  7.5000],
        ...,
        [ 7.0000, 10.0000,  5.5000,  ...,  8.0000,  5.5000, 11.0000],
        [ 4.5000,  8.0000,  4.5000,  ...,  6.5000,  7.0000,  9.0000],
        [ 6.0000,  9.0000,  6.0000,  ...,  5.0000,  8.0000,  5.0000]],
       dtype=torch.float8_e4m3fn)
```
Next we have the global scales which are optional for some models:
```python
            scale2 = LazyTorchTensor.to_eager( self.model_tensors.get(scale2_name, lambda: torch.tensor(1.0))() )
            input_scale = LazyTorchTensor.to_eager(self.model_tensors.get(input_scale_name, lambda: torch.tensor(1.0))())
```
Just to clarify this syntax, this trying to get the scale2_name, and if not the
default is just torch.tensor(1.0), and again we have to call the to get the
lazy tensor:
```python
self.model_tensors.get(scale2_name, lambda: torch.tensor(1.0))()
```
```console
(Pdb) p scale2
tensor(0.0009)
(Pdb) p input_scale
tensor(0.0010)
```
The tensors are then added to the consumed list:
```python
            # Mark tensors for removal from model_tensors (already written to gguf)
            consumed.extend([name, scale_name])
            if scale2_name in self.model_tensors:
                consumed.append(scale2_name)
            if input_scale_name in self.model_tensors:
                consumed.append(input_scale_name)
```
```console
(Pdb) pp consumed
['model.layers.0.mlp.down_proj.weight',
 'model.layers.0.mlp.down_proj.weight_scale',
 'model.layers.0.mlp.down_proj.weight_scale_2',
 'model.layers.0.mlp.down_proj.input_scale']
```
Next there is a check if the current tensor is an expert tensor:
```python
            m = re.search(r'\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$', name)
            if m:
                ...

            else:
                self._repack_nvfp4(name, weight, scale, scale2, input_scale)
```
```python
    def _repack_nvfp4(self, name: str, weight: Tensor, scale: Tensor, scale2: Tensor, input_scale: Tensor):
        if "language_model." in name:
            name = name.replace("language_model.", "")

        new_name = self.map_tensor_name(name)
```
And this will look up the original tensor name mapping to the ggml tensor name:
```console
(Pdb) p name
'model.layers.0.mlp.down_proj.weight'
(Pdb) p new_name
'blk.0.ffn_down.weight'
```
```python
        raw, shape = self._nvfp4_pack(weight, scale)
```
```python
    def _nvfp4_pack(weight: Tensor, scale: Tensor) -> tuple[np.ndarray, list[int]]:
        """Repack NVFP4 ModelOpt tensors into ggml super-block layout.
        Preserves original E4M3 scale bits as UE4M3 (strip sign bit).
        The per-tensor scale2 factor is stored as a separate tensor and applied at inference time via ggml_mul().
        Returns (raw_data, logical_shape)."""

        out_features = weight.shape[0]
        n_blocks = scale.shape[1]

        # Unpack ModelOpt nibble-packed weights
        w = weight.reshape(out_features, n_blocks, 8)
        vals = torch.stack([w & 0x0F, w >> 4], dim=-1).reshape(out_features, n_blocks, 16)

        # Preserve original E4M3 scale bits as UE4M3 (strip sign bit)
        d_ue = scale.view(torch.uint8).numpy().reshape(out_features, n_blocks) & 0x7F
        qs = (vals[:, :, :8] | (vals[:, :, 8:] << 4)).to(torch.uint8).numpy()

        # Pack into super-blocks: [4 UE4M3 scales, 32 qs bytes] = 36 bytes per 64 elements
        n_super = n_blocks // 4
        d_grouped = d_ue.reshape(out_features, n_super, 4)
        qs_grouped = qs.reshape(out_features, n_super, 4, 8).reshape(out_features, n_super, 32)
        raw = np.concatenate([d_grouped, qs_grouped], axis=-1).reshape(out_features, n_super * 36)
        return raw, [out_features, n_super * 64]
```

```console
(Pdb) p weight.shape
torch.Size([5120, 8960])
(Pdb) p w.shape
torch.Size([5120, 1120, 8])
```
So the `w & 0x0F` is performing this operation on all values in the w tensor:
```console
(Pdb) p w[0, 0, 0].item()
19
(Pdb) p (w & 0x0F)[0, 0, 0].item()
3
```
And 19 in binary is 10011 and this just keeping the lower bits 11 which is 3.

```console
(Pdb) p vals.shape
torch.Size([5120, 1120, 16])
```
So the last dimension is 16 which represents a block.
```console
(Pdb) p vals[:, :, :8].shape
torch.Size([5120, 1120, 8])
```
This is a tensor of the first 8 value of the block.
```console
(Pdb) p (vals[:, :, :8] << 4).shape
torch.Size([5120, 1120, 8])
```
And that is a tensor of the last.
So `qs` is he 
```console
(Pdb) p qs.shape
(5120, 1120, 8)
```

```console
(Pdb) p vals[0, 0, 0]
tensor(3, dtype=torch.uint8)
(Pdb) p vals[0, 0, 8]
tensor(5, dtype=torch.uint8)
(Pdb) p (vals[0, 0, 8] << 4)
tensor(80, dtype=torch.uint8)
(Pdb) p (vals[0, 0, 0] | (vals[0, 0, 8] << 4))
tensor(83, dtype=torch.uint8)
```
So we have 3 which is 0000 0011, and 5 which is 0000 0101.
When we do `vals[0, 0, 8] << 4` we are doing this:
```console
5  = 0000 0101.
shifted:
0101 0000 = 80
```
And the OR operation then does:
```console
0101 0000
0000 0011
---------
0101 0011  (83) or 0x53 hex.
```
So the 5 and 3 are still there but in diffent positions, we have swapped them.
The reason this is done is because of efficiently being able to load these values
later.
```python
        # Preserve original E4M3 scale bits as UE4M3 (strip sign bit)
        d_ue = scale.view(torch.uint8).numpy().reshape(out_features, n_blocks) & 0x7F
        qs = (vals[:, :, :8] | (vals[:, :, 8:] << 4)).to(torch.uint8).numpy()

        # Pack into super-blocks: [4 UE4M3 scales, 32 qs bytes] = 36 bytes per 64 elements
        n_super = n_blocks // 4
        d_grouped = d_ue.reshape(out_features, n_super, 4)
        qs_grouped = qs.reshape(out_features, n_super, 4, 8).reshape(out_features, n_super, 32)
        raw = np.concatenate([d_grouped, qs_grouped], axis=-1).reshape(out_features, n_super * 36)
        return raw, [out_features, n_super * 64]
```
Back in 
```python
        logger.info(f"Repacked {new_name} with shape {shape} and quantization NVFP4")
        self.gguf_writer.add_tensor(new_name, raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
```
So this will write this tensor named:
```console
(Pdb) p new_name
'blk.0.ffn_down.weight'
(Pdb) p raw.shape
(5120, 10080)
```
And notice the quantization type if NVFP4.

And then we also write the global tensor scale for the weight (per-tensor)
```python

        # Emit per-tensor scale2 as a separate F32 tensor when non-trivial
        if not self._nvfp4_scale2_is_trivial(scale2):
            scale2_f32 = scale2.float().numpy().flatten()
            scale_name = new_name.replace(".weight", ".scale")
            logger.info(f"  + {scale_name} (per-tensor NVFP4 scale2, shape [{scale2_f32.size}])")
            self.gguf_writer.add_tensor(scale_name, scale2_f32)
```
```console
-> scale_name = new_name.replace(".weight", ".scale")
(Pdb) p scale2_f32
array([0.00086612], dtype=float32)
(Pdb) n
> /home/danbev/work/llama.cpp/convert_hf_to_gguf.py(623)_repack_nvfp4()
-> logger.info(f"  + {scale_name} (per-tensor NVFP4 scale2, shape [{scale2_f32.size}])")
(Pdb) p scale_name
'blk.0.ffn_down.scale'
```
So if we go looking for a tensor in llama-arch.cpp we won't find one named
`blk.%d.ffn_down.scale`. There is only
```c++
    { LLM_TENSOR_FFN_DOWN,                               "blk.%d.ffn_down" },
```
This handled in llama-model.cpp:
```c++
        // generic pass: load optional per-tensor/per-expert ".scale" tensors (e.g. NVFP4 scale2)
        // this avoids having to add scale loading to every architecture
        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            ...

            // dense FFN weight scales (per-tensor, shape {1})
            if (!layer.ffn_down_s && layer.ffn_down) {
                layer.ffn_down_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
```
And we also to the same for the input scale global tensor (the input/activation)
tensor global scale:
```python

        # Emit per-tensor input_scale as a separate F32 tensor when non-trivial
        if not self._nvfp4_scale2_is_trivial(input_scale):
            input_scale_f32 = input_scale.float().numpy().flatten()
            input_scale_name = new_name.replace(".weight", ".input_scale")
            logger.info(f"  + {input_scale_name} (per-tensor NVFP4 input_scale, shape [{input_scale_f32.size}])")
            self.gguf_writer.add_tensor(input_scale_name, input_scale_f32)
```


### `block_q4_0`
This struct is defined in `ggml/src/ggml-common.h`:
```c
#define QK4_0 32

typedef struct {
    ggml_half d;           // delta
    uint8_t qs[QK4_0 / 2]; // nibbles (4 bits) / quants
} block_q4_0;
```
The delta (`d`) is used to map the range of float values into the range of
integer values. 
`qs` is where the quantized values are stored. So we have a array of 16 elements
(32/2=16), and notice the type is `uint8_t` which is 1 byte so each entry can
hold 8 bits.

Now each quantized value is 4 bits so we can store two in each entry in this
array:
```
   [ nibble0  ][ nibble1   ]
   +--+--+--+--+--+--+--+--+
0  |0 |1 |2 |3 |4 |5 |6 |7 |     (0 1)
   +--+--+--+--+--+--+--+--+
1  |0 |1 |2 |3 |4 |5 |6 |7 |     (2 3)
   +--+--+--+--+--+--+--+--+
2  |0 |1 |2 |3 |4 |5 |6 |7 |     (4 5)
   +--+--+--+--+--+--+--+--+
3  |0 |1 |2 |3 |4 |5 |6 |7 |     (6 7)
   +--+--+--+--+--+--+--+--+
4  |0 |1 |2 |3 |4 |5 |6 |7 |     (8 9)
   +--+--+--+--+--+--+--+--+
5  |0 |1 |2 |3 |4 |5 |6 |7 |     (10 11)
   +--+--+--+--+--+--+--+--+
6  |0 |1 |2 |3 |4 |5 |6 |7 |     (12 13)
   +--+--+--+--+--+--+--+--+
7  |0 |1 |2 |3 |4 |5 |6 |7 |     (14 15)
   +--+--+--+--+--+--+--+--+
8  |0 |1 |2 |3 |4 |5 |6 |7 |     (16 17)
   +--+--+--+--+--+--+--+--+
9  |0 |1 |2 |3 |4 |5 |6 |7 |     (18 19)
   +--+--+--+--+--+--+--+--+
10 |0 |1 |2 |3 |4 |5 |6 |7 |     (20 21)
   +--+--+--+--+--+--+--+--+
11 |0 |1 |2 |3 |4 |5 |6 |7 |     (22 23)
   +--+--+--+--+--+--+--+--+
12 |0 |1 |2 |3 |4 |5 |6 |7 |     (24 25)
   +--+--+--+--+--+--+--+--+
13 |0 |1 |2 |3 |4 |5 |6 |7 |     (26 27)
   +--+--+--+--+--+--+--+--+
14 |0 |1 |2 |3 |4 |5 |6 |7 |     (28 29)
   +--+--+--+--+--+--+--+--+
15 |0 |1 |2 |3 |4 |5 |6 |7 |     (30 31)
   +--+--+--+--+--+--+--+--+
   [ nibble0  ][ nibble1   ]
```

#### Quantization
To quantize the following function is called:
```c++
void quantize_row_q4_0_ref(const float * GGML_RESTRICT x, block_q4_0 * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK4_0;

    assert(k % qk == 0);

    const int nb = k / qk;

    for (int i = 0; i < nb; i++) {
        float amax = 0.0f; // absolute max
        float max  = 0.0f;

        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (amax < fabsf(v)) {
                amax = fabsf(v);
                max  = v;
            }
        }

        const float d  = max / -8;
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_FP32_TO_FP16(d);

        for (int j = 0; j < qk/2; ++j) {
            // Extract and scale/divide value in x for positions 0,  1,   2, 3, ... , 15
            const float x0 = x[i*qk + 0    + j]*id;
            // Extract and scale/divide value in x for positions 16, 17, 18, 19, .. , 31
            // because qk is 32.
            const float x1 = x[i*qk + qk/2 + j]*id;

            const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
            const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));

            // Store xi0 (not uint8_t) in lower 4 bits
            y[i].qs[j]  = xi0;
            // Store xi1 (not uint8_t) in upper 4 bits
            y[i].qs[j] |= xi1 << 4;
        }
    }
}
```
So this function takes in a pointer to float `x`, a pointer to `block_q4_0` which
is `y`, and `k` which is the size of x. This has to be divisable by 32.

We calculate the number of blocks `nb` and then iterate over them. For each
block we calculate the absolute max and the max value that block (32 value).

After the first loop we use max value to compute the delta/scale value:
```c++
        const float d  = max / -8;
        const float id = d ? 1.0f/d : 0.0f;
```

Each float32 (single precision) value is going to be represented with 4 bits.
The `block_q4_0` stores its members as `uint8_t` which is 1 byte (8 bits) and
unsigned so it can only store positive values.
That gives as a range of `[0-15] (0000b-1111b)` which is 16 values. 

But notice that the code above is using `-8` as the denominator and this is
creating a range of `[-8, 7]`. Why do this? With this range 0 always maps to the
center of our quantization range and using [0-15] range might not, it depends on
the actual values.

Also notice that this is using the _inverse delta_ `id` which is done so that
division can be avoided and instead just a multiplication operation performed.
The "real" delta/scale, `d`, is the only thing that is stored in the block as
that is what is required for dequantization.

And notice that in the following how the scaled values are extracted from the
input array `x`:
```c++
            // Extract and scale/divide value in x for positions 0, 1, 2, 3, ... ,15
            const float x0 = x[i*qk + 0    + j]*id;
            // Extract and scale/divide value in x for positions 16, 17, 18, 19, .. ,31
            const float x1 = x[i*qk + qk/2 + j]*id;
```
So this is accessing values from the input array in pairs, {0, 16}, {1, 17},
{2, 18}, ..., {15, 31}. This will cause the quantized values to be stored
something like this:
```console
x 
  [f0, f1, f2, f3, f4, f5, f6, f7, f8, f0, f10, f11, f12, f13, f14, f15, f16, f17... f31]

    low  high
qa  [f0, f16]
    [f1, f17]
    [f2, f18]
    [f3, f19]
     ...
    [f15, f31]
```
Notice that in the low bits we have the first quantized values, from f0...f15,
and in the high bits we have the second quantized values, from f16...f31.

So a single 16-byte load holds all 32 4-bit codes:
* the first 16 in the low nibbles
* and the second 16 in the high nibbles.

So why would we do this? Well if we are thinking in pure C/C++ programming we
would have to access these values using something like:
```c++
for (int i = 0; i < 16; i++) {
    lo[i] = qs[i] & 0x0F;
}
```
To get the low (lo) values that is.

The advantage of this packing though, is that it allows efficient processing using
SIMD instructions, so we can now do the following:
```console
__m128i v   = _mm_loadu_si128((const __m128i*)qs);      // loads qs[0..15]
__m128i msk = _mm_set1_epi8(0x0F);                      // mask = 0x0F repeated in all bytes
__m128i lo  = _mm_and_si128(v, msk);
```
This does the same things as our c code above but for all 16 bytes in `v` get
masked in parallel — no loop needed, no single-value restriction.

There is nothing stopping us from storing the values in sequence order instead
but this would mean that when we want to extract the low and high values we
would have to do something like:
```console
__m128i packed = _mm_loadu_si128(qs);           // Load first 16 bytes
__m128i low = _mm_and_si128(packed, 0x0F);      // Gets [f0,f2,f4,f6,f8,f10,f12,f14]
__m128i high = _mm_srli_epi64(_mm_and_si128(packed, 0xF0), 4); // Gets [f1,f3,f5,f7,f9,f11,f13,f15]
```
Now you need additional shuffling to get contiguous sequences. The mask `0x0F`
extracts the low 4 nibbles from each byte. This would produce:
```
low  = [f0,f2,f4,f6,f8,f10,f12,f14]
high = [f1,f3,f5,f7,f9,f11,f13,f15]
```
So we would need additional shuffling to get these into a contiguous sequence.

And example of can be found in [packing.cpp](../fundamentals/simd/src/packing.cpp)

And notice that in the quantization stage later we are adding 8.5 to the
quantized value:
```c++
            const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
            const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));
```
This is for rounding and storing the quantized value in the range of [0-15]. And
we will see later that we subtract 8 when we dequantize the value to get it back
into the range of [-8, 7].

```
Input: [2.1, 2.3, 2.5, 2.7, 2.9]

max = 2.9  // extremal value
d = 2.9 / -8 = -0.3625
id = 1.0 / -0.3625 = -2.758   (id = inverse delta)

// Quantize each value:
2.1 * -2.758 = -5.792 → -5.792 + 8.5 = 2.708 → stored as 2
2.3 * -2.758 = -6.343 → -6.343 + 8.5 = 2.157 → stored as 2  
2.5 * -2.758 = -6.895 → -6.895 + 8.5 = 1.605 → stored as 1
2.7 * -2.758 = -7.447 → -7.447 + 8.5 = 1.053 → stored as 1
2.9 * -2.758 = -7.998 → -7.998 + 8.5 = 0.502 → stored as 0
```
Notice that there are multiple values that map to the same quantized value!

```c++
            // Store xi0 (not uint8_t) in lower 4 bits
            y[i].qs[j]  = xi0;
            // Store xi1 (not uint8_t) in upper 4 bits
            y[i].qs[j] |= xi1 << 4;
```

#### Dequantization
```
4-bit signed integers (two's complement):
Binary   Decimal
1000  →    -8
1001  →    -7
1010  →    -6
1011  →    -5
1100  →    -4
1101  →    -3
1110  →    -2
1111  →    -1
0000  →     0
0001  →    +1
0010  →    +2
0011  →    +3
0100  →    +4
0101  →    +5
0110  →    +6
0111  →    +7
```
So we have 16 different values that we can represent with 4 bits.
```
Input: [1.0, -0.5, 3.2, 0.8]
max = 3.2

d = 3.2 / -8 = -0.4
id = 1.0 / d = 1.0 / -0.4 = -2.5

3.2 * id = 3.2 * -2.5 = -8.0   (quantized value)

Add offset of 8.5:
-8.0 + 8.5 = 0.5 → rounds to 0
```
```
Input: [1.0, -0.5, -6.4, 0.8]
max = -6.4 

d = max / -8 = -6.4 / -8 = 0.8
id = 1.0 / d = 1.0 / 0.8 = 1.25

-6.4 * id = -6.4 * 1.25 = -8.0  (quantized value)

Add offset of 8.5:
-8.0 + 8.5 = 0.5 → rounds to 0
```
The addition of 8.5 is to bring the values into the range of [0.5-15.5] so that
we can store them in the `qs` array which is an array of 16 elements of type
uint8_t (notice that this is unsigned). Casting will truncate the decimal part
so the 0.5 ensures rounding.

Then when we dequantize we need to "move" back into the original range, so
from [0-15] to [-8-7], so we have to subtract by 8 (the 0.5 was only for rounding
and not required at this stage). So we have values in the range of [0-15] in
"storage" and then to get the quantized values we have to subtract 8:
```c++
void dequantize_row_q4_0(const block_q4_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK4_0;

    assert(k % qk == 0);

    const int nb = k / qk;

    for (int i = 0; i < nb; i++) {
        // Extract the scale for each block
        const float d = GGML_FP16_TO_FP32(x[i].d);

        // Since qk/2 = 16, as j goes from 0 to 15:
        for (int j = 0; j < qk/2; ++j) {
            // First we extract the lower bits. Recall that in the quantization
            // process we added 8.5 for rounding which mapped the range from [-8,7]
            // to [0,15] for storage. We are now going to subtract 8 to get from
            // the [0, 15] range back to [-8, 7] range.
            const int x0 = (x[i].qs[j] & 0x0F) - 8;
            // And then the upper bits:
            const int x1 = (x[i].qs[j] >>   4) - 8;

            y[i*qk + j + 0   ] = x0*d; // scale back to float32 value. Positions 0, 1, 2, ..., 15
            // And notice that we are here placing the upper bits in the second
            // half of the output array. This is related to how we packed the
            // values for optimizing vector operations (SIMD)
            y[i*qk + j + qk/2] = x1*d; // scale back to float32 value. Positions 16, 17, 18, ..., 31
        }
    }
}
```
So `x` will be our quantized blocks, and `y` the output flaot array, and `k` the
total number of float values to reconstruct.

So notice that when we quantize we store the values in pairs, {0, 16}, {1, 17},
{2, 18}, ..., {15, 31}, and when we dequantize we are putting them back in the
original order, so the first half of the output array gets the low bits and the
second half gets the high bits.


### ggml quantization type traits

Now, if we take a look at how quantization works in ggml this is done using
type traits. For example in `ggml/src/ggml.c` we have:
```c
static const ggml_type_traits_t type_traits[GGML_TYPE_COUNT] = {
    ...
    [GGML_TYPE_Q4_0] = {
        .type_name                = "q4_0",
        .blck_size                = QK4_0,
        .type_size                = sizeof(block_q4_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q4_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q4_0_ref,
    },
    ...
};
```
There is an example in [ggml-quants.c](../fundamentals/ggml/src/ggml-quants.c) which
how this type trait can be accessed.

Lets take a look at `from_float` which is a function pointer to
`quantize_row_q4_K` and is defined in `ggml-quants.c`:
```c
// reference implementation for deterministic creation of model files
void quantize_row_q4_0_ref(const float * GGML_RESTRICT x, block_q4_0 * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK4_0;

    assert(k % qk == 0);

    const int nb = k / qk;

    for (int i = 0; i < nb; i++) {
        float amax = 0.0f; // absolute max
        float max  = 0.0f;

        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (amax < fabsf(v)) {
                amax = fabsf(v);
                max  = v;
            }
        }

        const float d  = max / -8;
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_FP32_TO_FP16(d);
        for (int j = 0; j < qk/2; ++j) {
            // Extract and scale/divide value in x for positions 0, 1, 2, 3, ... , 15
            const float x0 = x[i*qk + 0    + j]*id;
            // Extract and scale/divide value in x for positions 16, 17, 18, 19, .. , 31
            // because qk is 32.
            const float x1 = x[i*qk + qk/2 + j]*id;

            const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
            const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));

            y[i].qs[j]  = xi0;
            y[i].qs[j] |= xi1 << 4;
        }
    }
}
```
The first thing to notice is that the value of `k` which is the number of
elements in the x array of floats, which are the float values we want to
quantize, and y is a pointer to the type trait. x has to be divisable by 32 which
is asserted. Following the number of blocks, `nb`, is calculated and then it
iterates over the first block.

For each block an absoute max (one that ignores the sign) and a max will be
stored. So it goes through the block and extracts the value from the block by
indexing into x using the block (i) and the block size, plus the current element
of the block we are at.


### `block_q4_1`
This is very similar to `block_q4_0` but we have an additional field in the
struct which is a union (so only one of the members can be used a one time):
```c
#define QK4_1 32

typedef struct {
    union {
        struct {
            ggml_half d;
            ggml_half m;
        } GGML_COMMON_AGGR;
        ggml_half2 dm;
    };
    uint8_t qs[QK4_1 / 2];
} block_q4_1;
```
So we can now have either a struct of a `ggml_half2` (the same information only
packed, two `ggml_half`'s, into one `ggml_half2` I think) member. The `m` member is
used to store the smallest value (min) in the block of float values.

So each `block_q4_1` will be storing:
```
d  = uint8_t     = 16 bits (2 bytes) (delta/scale value)
m  = uint8_t     = 16 bits (2 bytes) (minimum value in the block)
qs = uint8_t[16] = 16 * 8 = 128 bits (16 bytes) (quantized values)

Total: 16 + 16 + 128 = 160 bits = 20 bytes
```

So the above is a common patterns where `_0` there is only the one delta value
but with `_1` there is an additional field to store data which in this case is
the minimum. I'm thinking that `_0` is because it needs at least the delta.

#### Quantization
```
min = 2.1, max = 2.9
d = (2.9 - 2.1) / 15 = 0.8 / 15 = 0.0533
id = 1.0 / 0.0533 = 18.75

// Quantize each value:
(2.1 - 2.1) * 18.75 = 0.0   → 0.0 + 0.5 = 0.5     → stored as 0
(2.3 - 2.1) * 18.75 = 3.75  → 3.75 + 0.5 = 4.25   → stored as 4
(2.5 - 2.1) * 18.75 = 7.5   → 7.5 + 0.5 = 8.0     → stored as 8
(2.7 - 2.1) * 18.75 = 11.25 → 11.25 + 0.5 = 11.75 → stored as 11
(2.9 - 2.1) * 18.75 = 15.0  → 15.0 + 0.5 = 15.5   → stored as 15
```

#### Dequantization
To dequantize we use the formula:
```
org_value = (quantized_value * delta) + min_value

quantized values = {0, 5, 10, 15}
0 -> (0 * 0.02) + 0.2 = 0.2
5 -> (5 * 0.02) + 0.2 = 0.3
10 -> (10 * 0.02) + 0.2 = 0.4
15 -> (15 * 0.02) + 0.2 = 0.5

org_values             = {0.2, 0.3, 0.4, 0.5}
quantized->dequantized = {0.2, 0.3, 0.4, 0.5}
```

### `block_q4_K`
So lets start with what this is all about. This is about efficiently storing
multiple blocks.

Lets say we wanted to store 8 separete `block_q4_1` blocks:
```
One block_q4_1:
d  = uint8_t     = 16 bits (2 bytes) (delta/scale value)
m  = uint8_t     = 16 bits (2 bytes) (minimum value in the block)
qs = uint8_t[16] = 16 * 8 = 128 bits (16 bytes) (quantized values)

Total: 16 + 16 + 128 = 160 bits = 20 bytes

8 block_q4_1:
Total: 8 x 20 = 160 bytes
```

Now, a `block_q4_K` looks like this:
```c++
#define QK_K 256
#define K_SCALE_SIZE 12

// 4-bit quantization
// 8 blocks of 32 elements each
// weight is represented as x = a * q + b
// Effectively 4.5 bits per weight
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d;    // super-block scale for quantized scales
            ggml_half dmin; // super-block scale for quantized mins
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];           // 4--bit quants
} block_q4_K;
```
And before we go into the details of this struct lets first look at what the
storage requirements for such a block in comparision with the 8 single
`block_q4_1` blocks:
```
d          = ggml_half = 16 bits (2 bytes) (super-scale for scales)
dmin       = ggml_half = 16 bits (2 bytes) (super-scale for mins)
scales[12] = 96 bits (12 bytes) (8 scales + 8 mins, 6 bits each)
qs[128]    = 1024 bits (128 bytes) (256 values, 4 bits each)

Total: 16 + 16 + 96 + 1024 = 1152 bits = 144 bytes
```
So notice that our 8 individual `block_q4_1` blocks would take 160 bytes, and
this single `block_q4_K` block takes 144 bytes, so we save 16 bytes which is
about 10% of the size. This is a significant saving when we have many blocks.

So how is this saving achieved?  
The "secret" is how instead of using full precision values for the delta/scale
and the minimum value, the K block quantizes these values. So there is like two
levels of quantization being used here.
```console
8 block_q4_1:
8 full precision deltas/scales: 8 x 16 = 128 bits
8 full precision mins         : 8 x 16 = 128 bits
Parameter totals              : 256 bits = 32 bytes

block_q4_K:
2 super-scales/deltas         : 2 × 16 = 32 bits
8 quantized scales/deltas     : 8 × 6 = 48 bits  
8 quantized mins              : 8 × 6 = 48 bits
Parameter overhead            : 128 bits total
```
Notice that only 6 bits are availble for the scale and min values for each of
the 8 blocks. In the case of individual `block_q4_1` blocks we have 16 bits for
the scale and 16 bits for the minimum value which gives us plenty of precision.

So we have these precision constraints for the scales and min values in this
case which is why the code it not as straightforward as the standalone blocks.
So we have to find scale/min values that work well for quantization but also that
themselves can be quantized to 6 bits.

So we have a set of floating point values which we can imagine as points on the
y axis like we did previously, and on the x axis we have the quantized units.

What we want to do is to find a line that fits these points well and we can
use linear regression/least squares to find the best fit line. The slope of this
line is the scale, and the y-intercept is the minimum value. But we also have
additional constraits that the slope/intercept must fit in 6 bits.
```
float values[4]     = {10.0, 11.0, 13.0, 14.0};
2 bits quantization = [ 0 1 2 3 ] ("units" of quantization/level)

  ^
14-            *
  |
13-        *
  |
12-
  |
11-   *
  |
  |
10*
  |
  |
  |
  |
  |----|---|---|---|------->
  0    1   2   3   4

// Data points (level, float_value):
(0, 10.0)
(1, 11.0)
(2, 13.0)
(3, 14.0)
```
Now the line is just a mental model, or something that we could do manually
perhaps is a better way of thinking about it. But to actually perform this
operation we use calculus and derivatives to find the best fit line.

For any line `y = scale * x + min` we can calculate the error using:
```console
error_i = actual_value_i - predicted_value_i
error_i =            y_i - (scale × x_i + min)
```
For example, lets take point 1:
```console
point: (1, 11.0)
scale: 1.4
min: 9.9

predicted_value = (1.4   × 1 + 9.9) = 11.3
                  (scale × x + min)
error           = 11.0 - 11.3 = -0.3
```
So that is for a single value, but we want to calculate the total error for all
the points and also square them, so we can use the following formula:
```console
Total_Error = (f1_error)² + (f2_error)² + (f3_error)² + (f4_error)²

Total_Error = Σ(squared_error_i)
            = Σ(y_i - (scale × x_i + min))²
            =   (y₁ - (scale ×  x₁ + min))² +
                (y₂ - (scale ×  x₂ + min))² +
                (y₃ - (scale ×  x₃ + min))² +
                (y₄ - (scale ×  x₄ + min))²

Total_Error = (10.0 - (scale × 0 + min))² +
              (11.0 - (scale × 1 + min))² +
              (13.0 - (scale × 2 + min))² +
              (14.0 - (scale × 3 + min))²
```
Now, notice that we have two unknowns here, the `scale` and the `min`.
```
total_error = ∑(y_i - (scale * x_i + min))²
```
So we take the derivative with respect to `scale`:
```console
d(Total_Error)/d(scale) = d/d(scale) [Σ(y_i - (scale × x_i + min))²]
```
We move the derivative (d/d(scale)) inside the summation
(linearity of derivatives):
```console
d(Total_Error)/d(scale) = Σ(d/d(scale) [(y_i - (scale × x_i + min))²])
```
So we now have:
```
Σ( d/d(scale) [(y_i - (scale * x_i + min))²])
And just recall that d/d(scale) is a function so we can think of it as:
Σ( d/d(scale)([(y_i - (scale * x_i + min))²]))

So d/d(scale) is the derivative operator/function that takes
(y_i - scale * x_i + min))² as its input.

This can be helpful when we want to apply the chain rule:
Σ( d/d(scale)([(y_i - (scale * x_i + min))²]))
   {         outer function                 }
              { inner function             }
We start by taking the derivative of the outer function:

Let u = y_i - (scale * x_i + min)
So the outer function is u²:
d/du(u²) = 2u = 2(y_i - (scale * x_i + min))

And we also have to take the derivative of the inner function:
du/d(scale) = d/d(scale)(y_i - (scale * x_i + min))
            = - x_i

And then we combine the two:
2(y_i - (scale * x_i + min)) * (-x_i)
-2x_i(y_i - (scale * x_i + min))

And we can then place this back into the summation:

Σ( d/d(scale)([(y_i - (scale × x_i + min))²])) = ∑(-2x_i(y_i - (scale * x_i + min)))
                                               = -2Σ(x_i * (y_i - (scale * x_i + min)))
Set to zero:
-2Σ(x_i × (y_i - (scale × x_i + min))) = 0
Σ(x_i × (y_i - (scale × x_i + min))) = 0
Expand:
Σ(x_i × y_i - x_i × (scale × x_i + min)) = 0
Σ(x_i × y_i - x_i × scale × x_i - x_i × min) = 0
Σ(x_i × y_i - scale × x_i² - min × x_i) = 0

Σ(x_i × y_i) - Σ(scale × x_i²) - Σ(min × x_i) = 0

Σ(x_i × y_i) - scale × Σ(x_i²) - min × Σ(x_i) = 0

Σ(x_i × y_i) = scale × Σ(x_i²) + min × Σ(x_i)
```

And then we do something similar but for the `min`:
```console
d(Total_Error)/d(min) = d/d(min) [Σ(y_i - (scale × x_i + min))²]

Move the derivate inside of the summation:
= Σ [d/d(min) (y_i - (scale × x_i + min))²]

Apply the chain rule:
Let u = y_i - (scale × x_i + min), so we have u²

Chain rule: d(u²)/d(min) = 2u × du/d(min)

Find the derivative of the outer function:
d/du(u²) = 2u = 2(y_i - (scale × x_i + min))

Find the derivative of the inner function:
du/d(min) = d/d(min)[y_i - (scale × x_i + min)]
          = -1

Combine the two:
d/d(min)[(y_i - (scale × x_i + min))²] = 2(y_i - (scale × x_i + min)) × (-1)
                                       = -2(y_i - (scale × x_i + min))

And place this back into the summation:
Σ[d/d(min) (y_i - (scale × x_i + min))²] = Σ[-2(y_i - (scale × x_i + min))]
                                         = -2Σ(y_i - (scale × x_i + min))

Set to zero:
-2Σ(y_i - (scale × x_i + min)) = 0
Σ(y_i - (scale × x_i + min)) = 0
Σ(y_i) - scale×Σ(x_i) - min×n = 0

Rearranging:
Σ(y_i) = scale×Σ(x_i) + min×n
```
So that gives us two equations:
```
Equation 1: Σ(x_i × y_i) = scale × Σ(x_i²) + min × Σ(x_i)
Equation 2: Σ(y_i)       = scale × Σ(x_i)  + min × n
```
So we start by solving for `min`:
```console
Σ(y) = scale × Σ(x) + min × n

Subtract scale × Σ(x) from both sides:
Σ(y) - scale × Σ(x) = min × n

Divide by n:
min = [Σ(y) - scale × Σ(x)] / n
```
And then we can substitute this into the first equation:
```console
Σ(xy) = scale × Σ(x²) + min × Σ(x)

Σ(xy) = scale × Σ(x²) + [Σ(y) - scale × Σ(x)] / n × Σ(x)

n × Σ(xy) = n × scale × Σ(x²) + [Σ(y) - scale × Σ(x)] × Σ(x)
n × Σ(xy) = n × scale × Σ(x²) + Σ(y) × Σ(x) - scale × Σ(x) × Σ(x)
n × Σ(xy) = n × scale × Σ(x²) + Σ(y) × Σ(x) - scale × [Σ(x)]²

n × Σ(xy) - Σ(y) × Σ(x) = n × scale × Σ(x²) - scale × [Σ(x)]²
n × Σ(xy) - Σ(y) × Σ(x) = scale × [n × Σ(x²) - [Σ(x)]²]

scale = [n × Σ(xy) - Σ(y) × Σ(x)] / [n × Σ(x²) - [Σ(x)]²]

We can try this out with our example:
min = [Σ(y) - scale × Σ(x)] / n

n = 4, Σ(x) = 6, Σ(y) = 48, Σ(xy) = 79, Σ(x²) = 14

scale = [4×79 - 48×6] / [4×14 - 6²] = [316 - 288] / [56 - 36] = 28/20 = 1.4

min = [48 - 1.4×6] / 4 = [48 - 8.4] / 4 = 39.6/4 = 9.9
```
Notice that we need a number of values to be able to calculate the scale and
the min which is something we will see in the code later.

Now, with the scale and the min values calculated we have found the optimal
linear mapping from our input floating point values to our quantized units.
We can use this to quantized values:
```console
quantized_value = (float_value - min) / scale

10.0 → (10.0 - 9.9) / 1.4 = 0.1 / 1.4 ≈ 0
11.0 → (11.0 - 9.9) / 1.4 = 1.1 / 1.4 ≈ 1
13.0 → (13.0 - 9.9) / 1.4 = 3.1 / 1.4 ≈ 2
14.0 → (14.0 - 9.9) / 1.4 = 4.1 / 1.4 ≈ 3
```
And we can dequantize the values using the inverse mapping:
```console
reconstructed_value = scale × quantized_value + min

0 → 1.4 × 0 + 9.9 = 9.9  ≈ 10.0
1 → 1.4 × 1 + 9.9 = 11.3 ≈ 11.0
2 → 1.4 × 2 + 9.9 = 12.7 ≈ 13.0
3 → 1.4 × 3 + 9.9 = 14.1 ≈ 14.0
```

```
float values[4]     = {10.0, 11.0, 13.0, 14.0};
2 bits quantization = [ 0 1 2 3 ] ("units" of quantization/level)

    +--------------------+
    | x  | y  | xy | x^2 |
    +--------------------+
    | 0  | 10 |  0 | 0   |
    +----+----+----+-----+
    | 1  | 11 | 11 | 1   |
    +----+----+----+-----+
    | 2  | 13 | 26 | 4   |
    +----+----+----+-----+
    | 3  | 14 | 42 | 9   |
    +----+----+----+-----+

Sums
    +----+----+----+-----+
    | 6  | 48 | 79 | 14  |
    +----+----+----+-----+

y = mx + b

n = number of floating point values = 4

m = slope (scale) = (n * Σxy - Σx * Σy) / (n * Σx^2 - (Σx)^2)
  = (4 * 79 - 6 * 48) / (4 * 14 - 6^2)
  = (316 - 288) / (56 - 36)
  = 28 / 20
  = 1.4

So this gives us a slope of 1.4 which is the scale value.

b = y-intercept (minimum) = (Σy - m * Σx) / n
  = (48 - 1.4 * 6) / 4
  = (48 - 8.4) / 4
  = 39.6 / 4
  = 9.9

So that gives us:
y = 1.4x + 9.9

x = 0:
y = 1.4 * 0 + 9.9 = 9.9     (error: 0.1)

x = 1:
y = 1.4 * 1 + 9.9 = 11.3    (error: 0.3)

x = 2:
y = 1.4 * 2 + 9.9 = 12.7    (error: 0.3)

x = 3:
y = 1.4 * 3 + 9.9 = 14.1    (error: 0.1)

Total squared error: 
(0.1^2 + 0.3^2 + 0.3^2 + 0.1^2) = 0.20
```

So that sound great, and lets take a look at how this works in practice.

So lets say we have 1 block of 256 elements, so we have 8 blocks of 32 elements.
```c++
void quantize_row_q4_K_ref(const float * GGML_RESTRICT x, block_q4_K * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int nb = k / QK_K;
```
```console
(gdb) p k
$7 = 256

(gdb) p nb
$8 = 1
```

```c++
    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float mins[QK_K/32];
    float scales[QK_K/32];
```
Lets take a look at the sizes of these arrays:
```console
(gdb) p sizeof(L)
$13 = 256
(gdb) p sizeof(Laux)
$21 = 32
(gdb) p sizeof(weights)/sizeof(float)
$22 = 32
(gdb) p sizeof(mins)/sizeof(float)
$18 = 8
(gdb) p sizeof(scales)/sizeof(float)
$19 = 8
```

So the following loop will iteratate over the number of blocks, in this case
1 block:
```c++
    for (int i = 0; i < nb; i++) {
        float max_scale = 0;
        float max_min = 0;

        // This will iterate over the 8 blocks of 32 elements each.
        for (int j = 0; j < QK_K/32; ++j) {

            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) {
                sum_x2 += x[32*j + l] * x[32*j + l];
            }
```
So at this we ahve the sum of the `x^2` for the 32 elements in the block for
table above and ∑(x^2) in the equation:
```console
                                                ↓
m = slope (scale) = (n * Σxy - Σx * Σy) / (n * Σx^2 - (Σx)^2)
```

The next part of the loop is something that we did not see in the above
discussion as this is specific to the quantization in ggml. This is dealing with
the contstraint that the scale and min values must fit in 6 bits:
```c++
            float av_x = sqrtf(sum_x2/32);
            for (int l = 0; l < 32; ++l) {
                weights[l] = av_x + fabsf(x[32*j + l]);
            }
```
First we have a root mean square of the 32 values which gives us a "typical"
magnitude which is stored in `av_x` (average x?). The for loop then calculates
a weight for each of the 32 values which is average magnitude plus the absolute
value of the current value. So larger values will have a larger weight and
smaller values will have a smaller weight.

Next we are going to find the optimal scale and min values for quantizing this
block of 32 values, with the contraints that values must fit into limited range.
```c++
            scales[j] = make_qkx2_quants(32, 15, x + 32*j, weights, L + 32*j, &mins[j], Laux, -1.f, 0.1f, 20, false);
```
The first argument is the number of elements of the block which is 32, and after
that we have the number of bits that we want to quantize the values to, which is
15 bits. The third argument is the pointer to the current block. Following
that we have the weights we just calculated. Next we have the pointer to the
output quantized values, and then then a pointer to the output min values. Next
is Laux which is a temporary array that I think is used to store and compare
different quantization results. Then we have a few "search" parameters which
I'll try to address in the code/notes below.

```c++
static float make_qkx2_quants(int n, int nmax, const float * GGML_RESTRICT x, const float * GGML_RESTRICT weights,
        uint8_t * GGML_RESTRICT L, float * GGML_RESTRICT the_min, uint8_t * GGML_RESTRICT Laux,
        float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
```
This is setting the initial min, and max value to the first value in the block
which is:
```console
(gdb) p x[0]
$8 = 10
(gdb) p weights[0]
$9 = 14.2793102
```
And we also set the intial sum of the weights and the sum of the weighted
values to the first value in the block multiplied by the weight of that value:
```console
(gdb) p sum_x
$10 = 142.793106
```

Next we set the rest of the min, max, and sum values:
```c++
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
```
We want 0 to be the minimum value, so we adjust the min to zero if it is g
reater than zero, and if the max is equal to the min we set all the 
quantized values to zero and return 0 as the scale:
```c++
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
```
The following will iterate over all then values in the current block and
quantize the floating point value, and then dequantize it back and subtract
the original value to find the error. The error is then weighted by the
weight of the value. Note that this is using the simple linear mapping that we
would see when creating the block_q4_1, so there is nothing special happeing
yet, like nothing to do with the constraints of the scale and min values that we
mentioned earlier, but this is to have something to compare with:
```c++
    float iscale = nmax/(max - min); // quantized = iscale * (orig - min)
    float scale = 1/iscale;          // reconstructed = scale * quantized_value + min
    float best_mad = 0;              // should perhaps be best_error instead?
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale*(x[i] - min)); // calculate quantized value
        L[i] = MAX(0, MIN(nmax, l)); // clamp to 0..nmax
        float diff = scale * L[i] + min - x[i]; // reconstruct/dequantize the value and calculate the error
                                                   by  subtracting the original value
        diff = use_mad ? fabsf(diff) : diff * diff; // either use MAD or squared error
        float w = weights[i]; // get the weight for the current value
        best_mad += w * diff; // apply the weight to the error
    }
```
The variable name `best_mad` feels a bit misleading as if Mean Absolute Deviation
(MAD) is not used, which is the case for us, the it it is really just the
weighted quared error for a simple linear mapping.
```console
(gdb) p iscale
$21 = 1.07142854

(gdb) p scale
$22 = 0.933333337
```
Next there is a check if the number of steps is less than 1 in which case we
simple return the scale calculated which would be the same as the normal
block_q4_1:
```c++
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
```
Next we will iterate over all the steps specified and see if we can improve
the base line quantization that we calculated above.
Now, some of the values that will be used are:
```console
(gdb) p nstep
$23 = 20
(gdb) p min
$24 = 0
(gdb) p rmin
$25 = -1
(gdb) p rdelta
$26 = 0.100000001
(gdb) p nmax
$27 = 15
(gdb) p rmin
$28 = -1
(gdb) p rdelta
$29 = 0.100000001
(gdb) p nmax
$30 = 15
(gdb) p max
$31 = 14
(gdb) p min
$32 = 0
```
```c++
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta*is + nmax)/(max - min); // calculate the scale for this iteration
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale*(x[i] - min)); // quantize float using the current scale
            l = MAX(0, MIN(nmax, l));  // clamp to 0..nmax
            Laux[i] = l; // store the quantized value in Laux for the current step.
            float w = weights[i]; // get the weight for the current value
            sum_l += w*l; // sum of the quantized value weighted by the weight
            sum_l2 += w*l*l; // sum of the squared quantized value weighted by the weight
            sum_xl += w*l*x[i]; // sum of the quantized values weighted by the weight and the original value
        }
```
The `sum_l`, `sum_l2`, and `sum_xl` are sums that we need for the weighted
least squares calculation.
* sum_l: weighted sum of the quantized values
* sum_l2: weighted sum of the squared quantized values (like Σ(wx^2))
* sum_xl: weighted sum of the quantized values multiplied by the original values (like Σ(wxy))

Notice that Laux is the quantized values for the current step. And as we go
through the steps (will be the next section) if the error is less that the
current best then we will update L to have these quantized values.

```console
is = 0: iscale  = (-1.0 + 0.0 + 15)/14 = 14/14   = 1.000
is = 5: iscale  = (-1.0 + 0.5 + 15)/14 = 14.5/14 = 1.036
is = 10: iscale = (-1.0 + 1.0 + 15)/14 = 15/14   = 1.071 ← Close to baseline!
is = 15: iscale = (-1.0 + 1.5 + 15)/14 = 15.5/14 = 1.107
is = 20: iscale = (-1.0 + 2.0 + 15)/14 = 16/14   = 1.143
```
Notice that we are trying scales around the baseline 1.071, from lower 1.000
to higher 1.143.

Following that we have:
```c++
        float D = sum_w * sum_l2 - sum_l * sum_l;  // D = denominator for least squares
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l)/D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl)/D;
            if (this_min > 0) { // we need the minimum to be zero
                this_min = 0; // force to 0
                this_scale = sum_xl / sum_l2; // recalculate the scale
            }
            float mad = 0; // trail_error
            for (int i = 0; i < n; ++i) {
               float diff = this_scale * Laux[i] + this_min - x[i]; // dequantize the quantized value in Laux
               diff = use_mad ? fabsf(diff) : diff * diff; // compute the error, absolut or squared
               float w = weights[i]; // get the weight
               mad += w * diff; // weight the error
            }
            if (mad < best_mad) {
                for (int i = 0; i < n; ++i) {
                    L[i] = Laux[i]; // Set the quantized value.
                }
                best_mad = mad; // set the best error found so far
                scale = this_scale; // set the best scale found so far
                min = this_min; // set the best minimum found so far
            }
        }
```
And when that loop completes we return:
```
    *the_min = -min;
    return scale;
}
```
And recall that the quantized values are stored in `L`. So this will return
us to:
```c++
        for (int j = 0; j < QK_K/32; ++j) {
            //scales[j] = make_qkx1_quants(32, 15, x + 32*j, L + 32*j, &mins[j], 9, 0.5f);
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32*j + l] * x[32*j + l];
            float av_x = sqrtf(sum_x2/32);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32*j + l]);
->          scales[j] = make_qkx2_quants(32, 15, x + 32*j, weights, L + 32*j, &mins[j], Laux, -1.f, 0.1f, 20, false);
            float scale = scales[j];
            if (scale > max_scale) {
                max_scale = scale;
            }
            float min = mins[j];
            if (min > max_min) {
                max_min = min;
            }
        }
```
So we can see that the scale is saved in the scales array and the max scale is
updated if the new scale is larger than the current max scale. The same goes for
the min value.

Next we will quantize the scale and min values. Notice that 63 is uses as the
maximum value for the scale and min values, so we are going to quantize the
scales and mins to fit in 6 bits, which is the number of bits required to
represent 63.
```c++
        float inv_scale = max_scale > 0 ? 63.f/max_scale : 0.f; // 8 different scales (on per 32-element block)
        float inv_min   = max_min   > 0 ? 63.f/max_min   : 0.f; // 8 different mins (on per 32-element block)
        for (int j = 0; j < QK_K/32; ++j) { // we are going to quantize these to save space (QK_K/32 = 8)
            uint8_t ls = nearest_int(inv_scale*scales[j]); // quantize the current scale. ls = quantized level
            uint8_t lm = nearest_int(inv_min*mins[j]); // quantize the current min.
            ls = MIN(63, ls); // clamp the scale to 0..63
            lm = MIN(63, lm); // clamp the min to 0..63
            // So j can be 0..7, and we have 8 scales and mins and each needs
            // 6 bits, so we have 16*6 = 96 bits, which is 12 bytes. And recall
            // that scales is uint8_t scales[12]
            // 
            //  6-bit value: [5][4][3][2][1][0]
            //                └──┘ └─────────┘
            //               high 2   low 4
            if (j < 4) { // just store the scale and min directly in the scales array after each other
                y[i].scales[j] = ls; // scales[0-3] = full 8 bit values (but only 6 bits used)
                y[i].scales[j+4] = lm; // scales[4-7] = full 8 bit values (but only 6 bits used)
            // After first 4 blocks:
            // scales[0] = ls₀ (scale for block 0)
            // scales[1] = ls₁ (scale for block 1)
            // scales[2] = ls₂ (scale for block 2)
            // scales[3] = ls₃ (scale for block 3)
            // scales[4] = lm₀ (min for block 0)
            // scales[5] = lm₁ (min for block 1)
            // scales[6] = lm₂ (min for block 2)
            // scales[7] = lm₃ (min for block 3)
            } else { // j=4,5,6,7
                // Place the low 4 bits of both the scale and min in th
                y[i].scales[j+4] = (ls & 0xF) | ((lm & 0xF) << 4); // uses all 8 bits
                y[i].scales[j-4] |= ((ls >> 4) << 6); // add to previous top bits
                y[i].scales[j-0] |= ((lm >> 4) << 6); // add to previous top bits
            }
        }
        y[i].d = GGML_FP32_TO_FP16(max_scale/63.f); // store the delta/scale so that the scales can be dequantized
        y[i].dmin = GGML_FP32_TO_FP16(max_min/63.f); // store the min delta/scale so that the mins can be dequantized.
```
Now, notice that we started with 8 32-bit floats scales = 32 bytes.
And we had 8 32-bit float mins = 32 bytes.
And we ended up with 12 bytes for all quantized scales and mins, plus 4 bytes
for the dequantization (d and dmin) giving us a total of 16 bytes!
The nice thing with the bit packing is that the 2 high bits of the later scale
and min values are placed in the unused bits of the first 4 entries (remember
that each entry is 8 bits but we only need 6 for one quantized value).

So we have the quantified the scales and mins and packed them into the scales
array, and we have the dequantize information in d and dmin. What is remaining
not is to store the quantified floating point values in the `q` member of the
block:
```c++
        uint8_t sc, m;
        for (int j = 0; j < QK_K/32; ++j) {
            get_scale_min_k4(j, y[i].scales, &sc, &m);
            const float d = GGML_FP16_TO_FP32(y[i].d) * sc; // dequantize scale delta
            if (!d) continue;
            const float dm = GGML_FP16_TO_FP32(y[i].dmin) * m; // dequantize min delta
            for (int ii = 0; ii < 32; ++ii) {
                int l = nearest_int((x[32*j + ii] + dm)/d); // quantize the float value (level)
                l = MAX(0, MIN(15, l)); // clamp to 0..15
                L[32*j + ii] = l; // store the quantized value in the L array (8 bits per entry)
            }
        }

        uint8_t * q = y[i].qs; // now we store the quantized values in the q member of the block
        for (int j = 0; j < QK_K; j += 64) {
            for (int l = 0; l < 32; ++l) {
                q[l] = L[j + l] | (L[j + l + 32] << 4); // pack the quantized values from L into q
                                                        // each entry in L is 8 bits but only hold
                                                        // 4 bits of the quantized value, so we can
                                                        // pack two quantized values into one byte.
            }
            q += 32;
        }

        x += QK_K;
```
And that is the complete quantization for the `block_q4_K` type.

### Naming Convention
So the above is a common patterns where `_0` there is only the one delta value
but with `_1` there is an additional field to store data which in this case is
the minimum. I'm thinking that `_0` is because it needs at least the delta which
is used to dequantize the quantized value when we scale the quantized value back
to the "original" (there is/maybe some loss).

### `block_q5_0`
We now have 5 bits (11111b, 32 values) to quantize the values:
```c
#define QK5_0 32

typedef struct {
    ggml_half d;           // delta
    uint8_t qh[4];         // 5-th bit of quants
    uint8_t qs[QK5_0 / 2]; // nibbles / quants
} block_q5_0;
```
Notice that `qs` is in fact the same size as for `block_q4_0` but we have an
additional field `qh` which has an array of 4 (0-4). This is used to store the
5th bit of the quantized value.

`qs` is where the quantized values are stored.
So we have a array of 16 elements and notice the type is `uint8_t` which is 1
byte so each entry can hold 8 bits. Now each quantized value is 4 bits so we can
store two in each entry in this array:
```
   [ nibble0  ][ nibble1   ]
   +--+--+--+--+--+--+--+--+
0  |0 |1 |2 |3 |4 |5 |6 |7 |
   +--+--+--+--+--+--+--+--+
   ...
   +--+--+--+--+--+--+--+--+
15 |0 |1 |2 |3 |4 |5 |6 |7 |
   +--+--+--+--+--+--+--+--+
   [ nibble0  ][ nibble1   ]
```
With this we can store 32 quantized values in this array.
`qh` (h for high) is used to store the 5th bit of the quantized value so this is
16 bits in total, one for each entry in `qs` (the quantized values).

Like before we first need to calculate the delta:
```
delta = max_value / 31
```
This time we use 31 because we have 5 bits (11111b, 31d).
Then to get the quantized values we use the formula:
```
quantized_value = round(org_value / delta)
```
For example:
```
org_values = {0.2, 0.3, 0.4, 0.5}
max_value = 0.5
delta = 0.5 / 31 = 0.0161

0.2 -> 0.2 / 0.0161 = 12
0.3 -> 0.3 / 0.0161 = 18
0.4 -> 0.4 / 0.0161 = 25
0.5 -> 0.5 / 0.0161 = 31

12 (01100b) = qs[0] = 1100b  gh[0] = 0
18 (10010b) = qs[1] = 0010b  gh[1] = 1
25 (11001b) = qs[2] = 1001b  gh[2] = 1
31 (11111b) = qs[3] = 1111b  gh[3] = 1
```

And to dequantize we use the formula:
```console
dequantized_value = quantized_value * delta

(where the quantized value is reconstructed from the nibbles and the 5th bit)

delta = 0.0161

12 (01100b): nibble=1100b, 5th_bit=0 → 01100b = 12 → 12 * 0.0161 = 0.193 ≈ 0.2
18 (10010b): nibble=0010b, 5th_bit=1 → 10010b = 18 → 18 * 0.0161 = 0.290 ≈ 0.3
25 (11001b): nibble=1001b, 5th_bit=1 → 11001b = 25 → 25 * 0.0161 = 0.403 ≈ 0.4
31 (11111b): nibble=1111b, 5th_bit=1 → 11111b = 31 → 31 * 0.0161 = 0.499 ≈ 0.5
```

### `block_q5_1`
This struct is defined as follows:
```c
#define QK5_1 32

typedef struct {
    union {
        struct {
            ggml_half d; // delta
            ggml_half m; // min
        } GGML_COMMON_AGGR;
        ggml_half2 dm;
    };
    uint8_t qh[4];         // 5-th bit of quants
    uint8_t qs[QK5_1 / 2]; // nibbles / quants
} block_q5_1;
```
So this is very similar to `block_q5_0` and similar in the same way as
`block_q4_1` is to `block_q4_0`.

### `block_q8_0`
```c
#define QK8_0 32
typedef struct {
    ggml_half d;       // delta
    int8_t  qs[QK8_0]; // quants
} block_q8_0;
```
This is pretty similar to what we have seen before but notice that the quantized
values array are now 32 elements long. And the type is `int8_t` which is 1 byte
and not `uint8_t`. This is because the lower quantization blocks we have seen so
far the values are all positive, like for 4 bits we have 0000b-1111b
(0-15d). But now we have 8 bits so we can represent negative values as well
which as another advantage of having symmetric quantization.
But other than that the quantization is the same as before.

### `block_q8_1`
```c
typedef struct {
    union {
        struct {
            ggml_half d; // delta
            ggml_half s; // d * sum(qs[i])
        } GGML_COMMON_AGGR;
        ggml_half2 ds;
    };
    int8_t qs[QK8_1]; // quants
} block_q8_1;
```
We have `d` which is the delta/scale factor, but not instead of a minimum value
we have `s` which is the sum of the quantized values.

#### Quantization
```
data={0.1,0.2,0.3,…,3.2}

delta = (max(data) - min(data)) / 255
delta = (3.2 - 0.1) / 255 = 0.012549
delta = 0.012549

quantized_value = round((org_value - min_value) / delta)

0.1 -> (0.1 - 0.1) / 0.012549 = 0   -> qs[0] = 0
0.2 -> (0.2 - 0.1) / 0.012549 = 8   -> qs[1] = 8
0.3 -> (0.3 - 0.1) / 0.012549 = 16  -> qs[2] = 16
...
3.2 -> (3.2 - 0.1) / 0.012549 = 255 -> qs[255] = 255

sum_qs = 0 + 8 + 16 + ... + 255
s = d * sum_qs
```

#### Dequantization
```
org_value = quantized_value * d

0 -> 0 * 0.012549 = 0.0
8 -> 8 * 0.012549 = 0.100392
16 -> 16 * 0.012549 = 0.200784
...
255 -> 255 * 0.012549 = 3.199995
```

### `block_q2_K`
This struct is defined as follows:
```c
#define QK_K 256

//
// Super-block quantization structures
//

// 2-bit quantization
// weight is represented as x = a * q + b
// 16 blocks of 16 elements each
// Effectively 2.625 bits per weight
typedef struct {
    uint8_t scales[QK_K/16]; // scales and mins, quantized with 4 bits
    uint8_t qs[QK_K/4];      // quants
    union {
        struct {
            ggml_half d;    // super-block scale for quantized scales
            ggml_half dmin; // super-block scale for quantized mins
        } GGML_COMMON_AGGR;
        ggml_half2 dm;
    };
} block_q2_K;
```
So x is the weight, a is the scale factor, and b is the minimum value or offset.
Since we are only using 2 bits we only have 00, 01, 10, 11 quantization levels.

__wip__

```console
$ gdb --args bin/quants
(gdb) ptype  q4_0
type = struct {
    ggml_half d;
    uint8_t qs[16];
} *
(gdb) p sizeof(uint8_t)
$2 = 1
(gdb) ptype ggml_half
type = unsigned short
(gdb) p sizeof(ggml_half)
$3 = 2
```
And in this case `ggml_half` is 2 bytes so 16 bits.


### restrict
When a pointer is declared with restrict, the compiler can make certain
assumptions and perform optimizations that would otherwise be unsafe due to
potential aliasing. For example:
* The compiler can keep the value pointed to in a register instead of reloading
it from memory on each access, since no other pointer can modify that memory
location.
* The compiler can reorder read/write operations involving the restrict pointer,
as there is no risk of another pointer accessing the same memory concurrently.
* The compiler can perform vectorization and other loop optimizations more
aggressively, as there is no risk of data dependencies between iterations due to
 aliasing.

###  TQ1_0 (Ternary Quantiztion)
The `1` I think stands for the floor of the bits per weight which is floor(1.6875bpw = 1).
And `0` has the same meaning as for the other quantization types, like `q4_0`, `q5_0` and means
that there is only one delta value for the quantization and no minimum value.

For some backgound on this quantization method we have only three states (ternary) which are:
```
-1, 0, 1
Which we map to:
0, 1, 2

State 0: 00
State 1: 01
State 2: 10
         11 (unused bits)
```
So we can see that we need two bits to represent the three states, and we can also see that
we have one additional state which is unused. So storing the values using 2 bits will make us
waste 1/4 of the bits which is not great.
What we can do instead is we can take multiple ternary numbers and pack them into a single byte.
```
[2, 1]
```
Convert to single base-3 number:
```
[2, 1] = 2 * 3^1 + 1 * 3^0 = 6 + 1 = 7
       =       6 + 1       = 7
7 in binary is 00000111
```
And we can get back the original values by converting the base-3 number back to ternary:
```
Packed value  : 7 (binary 00000111)
Original trits: [2, 1]

#include <cstdio>

int main() {
    int packed = 7;
    printf("Packed: %d\n", packed);
    int trit0 = packed % 3;
    packed /= 3;
    int trit1 = packed % 3;

    printf("trits: [%d, %d]\n", trit1, trit0);
    return 0;
}

int packed = 7;
int trit0 = packed % 3;        // 7 % 3 = 1  (rightmost digit)
packed = packed / 3;           // 7 / 3 = 2  (shift right in base-3)
int trit1 = packed % 3;        // 2 % 3 = 2  (next digit)
packed = packed / 3;           // 2 / 3 = 0  (done)
```
But notice that we are still wasting many bits if we only pack two values. In 8 bits we have 256
available values that can be represented:
```
3² = 9
3³ = 27
3⁴ = 81
3⁵ = 243 (just right)
3⁶ = 729 (to big)
```
So we pack 5 ternary values into a single byte, which gives us 3^5 = 243 values.
```
Bits per trit = 8 bits ÷ 5 trits = 1.6 bits per trit
```



Like the other types we can find the definition in `ggml-common.h`:
```c++
#define QK_K 256

// 1.6875 bpw
typedef struct {
    uint8_t qs[(QK_K - 4 * QK_K / 64) / 5]; // 5 elements per byte (3^5 = 243 < 256)
    uint8_t qh[QK_K/64]; // 4 elements per byte
    ggml_half d;
} block_tq1_0;
```
`QK_K` is 256 and the size of `qs` will be (256-4 * 256/64) / 5 = 48 bytes. And notice that
we also have `qh` which is 4 elements per byte, so we have 64/4 = 16 bytes for `qh` which gives
us a total of 48 + 16 + 2 = 66 bytes.

Here we have 3 quantization levels (0, 1, 2) and we can represent 3^5 = 243 values in 5 bits.
So this base 3:
```
-1  -> 0
 0  -> 1
 1  -> 2

3⁰ = 1
3¹ = 3
3² = 9
3³ = 27
3⁴ = 81
3⁵ = 243
```
So like the other quantization methods we've seen before this also takes an array of floating point
values, and a block to store the quantized values in:
```c++
void quantize_row_tq1_0_ref(const float * GGML_RESTRICT x, block_tq1_0 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    for (int64_t i = 0; i < nb; i++) {
        float amax = 0.0f; // absolute max

        for (int j = 0; j < QK_K; j++) {
            const float v = x[j];
            amax = MAX(amax, fabsf(v));
        }

        const float d = amax;
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_FP32_TO_FP16(d);
```
So the above will iterate over all 256 elements all blocks (nb is number of blocks).
And this first for looop will go through all the floating point values to get the
largest absolute max. This value will be used as the delta/scale and stored in d.
The we have the inverse of the delta `id` which allows us to use multiplication
instead of division in the computations. But as before the delta, not the inverse, is
what is stored in the block.
In our case `amax` will be 14.
```console
(lldb) p amax
(float) 14
(lldb) p id
(const float) 0.0714285746
```

Next we have the following loop which will:
```c++
        // 5 elements per byte, along 32 bytes
        for (size_t j = 0; j < sizeof(y->qs) - sizeof(y->qs) % 32; j += 32) {
            for (size_t m = 0; m < 32; ++m) {
                uint8_t q = 0;
                for (size_t n = 0; n < 5; ++n) {
                    int xi = lroundf(x[m + n*32] * id) + 1; // -1, 0, 1 -> 0, 1, 2
                    q *= 3;
                    q += xi;
                }
                // ceiling division (243 == pow(3, 5))
                q = ((uint16_t)q * 256 + (243 - 1)) / 243;
                y[i].qs[j + m] = q;
            }
            x += 5*32;
        }
```
```console
(lldb) p sizeof(y->qs)
(unsigned long) 48
(lldb) p sizeof(y->qs) % 32
(unsigned long) 16
(lldb) p sizeof(y->qs) - sizeof(y->qs) % 32
(unsigned long) 32
```
Lets break this down a bit, first we have the quantiztion using the inverse delta:
```c++
    (x[m + n*32] * id)
```
So this will produce a value between -1 and 1, and then we round it to the nearest
integer and then add 1 to convert it to unsigned (so -1 will become 0, 0 will become 1, and
1 will become 2):
```console
(lldb) p x[m + n*32] * id
(float) 0.714285731
(lldb) p (long) lround(x[m + n*32] * id)
(long) 1
(lldb) p (long) lround(x[m + n*32] * id) + 1
(long) 2
(lldb) p xi
(int) 2
```
One thing to notice is that this is doing `n*32` each time through the loop. So this is processing
with a stride of 32. Now, we need to keep in mind how the weight are used.
```console
input: [i0, i1, i2, i3]  (1×4 vector)

weights matrix (4×4):
Row 0: [w00, w01, w02, w03]
Row 1: [w10, w11, w12, w13]
Row 2: [w20, w21, w22, w23]
Row 3: [w30, w31, w32, w33]
```

Each vector multiplication (I’m thinking of the vector x matrix multiplication as separate individual
operations here) will need to load column of the weights. In my mind I see the operation like this:
the input vector is like a function that takes 4 parameters.
```
    [i0, i1, i2, i3]  [w00]
                      [w10]
                      [w20]
                      [w30]
```
So we call the function with the first column of the matrix to get the first output.
And by storing the weight with a spacing we can perform one load and get the weight's we
need for the function call..

For `TQ1_0` with stride 32:
```
x[m + 0*32] = x[m]     // Weight from "row" 0
x[m + 1*32] = x[m+32]  // Weight from "row" 32
x[m + 2*32] = x[m+64]  // Weight from "row" 64
x[m + 3*32] = x[m+96]  // Weight from "row" 96
x[m + 4*32] = x[m+128] // Weight from "row" 128
```
These 5 weights (originally separated by 32 positions) get packed into the same quantized byte
because they'll be needed together during one SIMD operation.

These 5 weights (originally separated by 32 positions) get packed into the same quantized byte
because they'll be needed together during one SIMD operation.

So we have now calculated the packed quantized value `q`:
```c++
                for (size_t n = 0; n < 5; ++n) {
                    int xi = lroundf(x[m + n*32] * id) + 1; // -1, 0, 1 -> 0, 1, 2
                    q *= 3;
                    q += xi;
                }
                // ceiling division (243 == pow(3, 5))
->              q = ((uint16_t)q * 256 + (243 - 1)) / 243;
                y[i].qs[j + m] = q;
```
So prior to the above marked line q is:
```console
(lldb) p (int) q
(int) 202
```
This is in base 3, so the range is [0, 242] (3^5 - 1).
```c++
new_q = (old_q * 256 + 242) / 243;
```
So first the current q value is scaled to the range [0, 255] by multiplying it with 256.
Then we add 242 to ensure that we round up instead of truncating. This is doing a ceiling
division by dividing by 243 (the +242/243 part).
```console
(lldb) p  ((q * 256) + 242) / 243
(int) 213

(lldb) p  ((242 * 256) + 242) / 243
(int) 255
```
So we have our base-3 value, like 196, which is in the range of [0, 242], when we rescale this are
we like stretching this value (that represents our packed trits) to map into the range [0,255] and
this will allow the >> 8 work correctly. The underlying trits are still representing the original
values but we are "viewing" them in a different way.

One advantage of this is when we want to unpack a digit we can do the following:
```console
(lldb) expr int $packed = 255
(lldb) p $packed
(int) 255
(lldb) p ($packed * 243) / 256
(int) 242
(lldb) p (213 * 243) / 256
(int) 202
```
So the purpose of this is to be able to efficiently pack and unpack the quantized values. Using
division by 256 is a fast bitshift operation so unpacking will be very fast.
The last thing that happens is that x is incremented by `5*32`, so we move to the next set of
floating point values.

Next we have another loop which is very similar to the previous one except that this
time we are using a stride of 16 instead of 32. Now, in our case `y->qs` is 48 bytes, the
previous loop processed 32 element. And there are no more increments of 32 left so this is going
to process the remaining which is 48-32 = 16 elements. So notice that this is setting j = 32,
before the loop starts.
```c++
        // along 16 bytes
        for (size_t j = sizeof(y->qs) - sizeof(y->qs) % 32; j < sizeof(y->qs); j += 16) {
            for (size_t m = 0; m < 16; ++m) {
                uint8_t q = 0;
                for (size_t n = 0; n < 5; ++n) {
                    int xi = lroundf(x[m + n*16] * id) + 1; // -1, 0, 1 -> 0, 1, 2
                    q *= 3; // multiple by the base
                    q += xi;
                }
                // ceiling division (243 == pow(3, 5))
                q = ((uint16_t)q * 256 + (243 - 1)) / 243;
                y[i].qs[j + m] = q;
            }
            x += 5*16;
        }
```
And lastly we increment `x` by `5*16` which is 80 bytes.

Next we are going to populate the `qh` array.
```c++
        // 4 elements per byte
        for (size_t j = 0; j < sizeof(y->qh); ++j) {
            uint8_t q = 0;
            for (size_t m = 0; m < 4; ++m) {
                // -1, 0, 1 -> 0, 1, 2
                int xi = lroundf(x[j + m*sizeof(y->qh)] * id) + 1;
                q *= 3; // multiple by the base
                q += xi;
            }
            // shift the first value to the most significant trit (Ternary digit)
            q *= 3;
            // ceiling division (243 == pow(3, 5))
            q = ((uint16_t)q * 256 + (243 - 1)) / 243;
            y[i].qh[j] = q;
        }
        x += 4*sizeof(y->qh);
```
So this looks pretty much like the previous loop but this time we are using a stride of 4 and
notice that we have an additional multiplication by 3 before the division.

So lets just step back and see where we are:
First loop processed with stride of 32, j = 0, and processed 32 bytes
```
x += 5*32 = 160 elements
```
Second loop processed with stride of 16, j = 32, and processed 16 bytes
```
x += 5*16 = 80 elements
```
Total so far is 160 + 80 = 240 elements processed.
Remaining elements is 256 - 240 = 16 elements.

Third loop processed with stride of 4, and processes 4 bytes.
```
j = 0, x[0], x[4],  x[8], x[12] -> qh[0]
j = 1, x[1], x[5],  x[9], x[13] -> qh[1]
j = 2, x[2], x[6], x[10], x[14] -> qh[2]
j = 3, x[3], x[7], x[11], x[15] -> qh[3]
```
So this is packing the last 16 elements into the `qh` array which is 4 bytes. And this is using
a different packing that than `qs` array. So `qh` is the final 16 elements of the 256-element
weight vector.

Next we have:
```c++
    q *= 3;
```
So what is happening here is that are multiplying the packed base-3 number (ternary digit) by 3. Just think about
what this would do in base 10:
```
number = 42
(4 * 10¹) + (2 * 10⁰)

If we multiply this by 10 (the base) we get:
(4 x 10²) + (2 x 10¹) + (0 x 10⁰)

(4 x 100) + (2 x 10) + (0 x 1) = 420
```
Notice how the digits get shifted to the left and that we got a new digit at the end which is 0.

We are doing the same thing here but in base 3:
```
               2, 0, 1, 2
                   ↓
(2 * 3³) + (0 * 3²) + (1 * 3¹) + (2 * 3⁰) = 
                   ↓
(2 * 27) + (0 * 9) + (1 * 3) + (2 * 1) = 54 + 0 + 3 + 2 = 59
```
So this is a 4 trit number represented as an int 59. And now we shift it by multiplying it by
the base (3):
```
q_new = q * 3
3⁴ (81)	  3³ (27)	3² (9)	 3¹ (3)	   3⁰ (1)
  2         0         1        2        0 

This now becomes a 5 trit number:
q_new = (2 * 81) + (0 * 27) + (1 * 9) + (2 * 3) + (0 * 1)
q_new =   162    +    0     +    9    +    6    +    0    = 177
```
And then the same operation is performed as before:
```c++
    q = ((uint16_t)q * 256 + (243 - 1)) / 243;
```

Now looking at the dequantization:
```c++
         for (size_t n = 0; n < 4; ++n) {
             for (size_t j = 0; j < sizeof(x->qh); ++j) {
                 uint8_t q = x[i].qh[j] * pow3[n];
                 int16_t xi = ((uint16_t) q * 3) >> 8;
                 *y++ = (float) (xi - 1) * d;
             }
         }
```
We have 16 floats left to process, and the gh array which holds quantized data is 4 bytes long. So
n is which trit to extract, and j is the index of the 0-3 bytes of gh.
And for each element we are multiplying by a power of 3:
```c++
    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
```
`qh[j]` will just be an integer like 187 which is represents 5 packed trit values (with the last one just
zero and will be ignored).

The pow3 multiplication is used to move the trit of interest to be the most significant trit (t⁴). So the
first thing we to is isolate the trit of interest:
```c++
2162                 uint8_t q = x[i].qh[j] * pow3[n];
```
Recall from above that this is like multiplying by the base which shifts the trit of interest to the left,
doing this once, multiplying by 3 will move one step, and multiplying by 9 will move two steps, and so on.

And next we extract the most significant trit (t⁴) from the byte q:
```c++
                     int16_t xi = ((uint16_t) q * 3) >> 8;
```
We have q which is a byte which is the quantized values that we packed. The >> 8 is the same
as dividing by 256. So this is equivalent to floor(q * 3 / 256).

So what is happening is something like this:
```
most_sig_trit(v) = (v * 3) >> 8
remainder(v)     = (uint8_t)(v * 3)

Let's trace q = 187:


n = 0 (Extracting t₄):
q_shifted = 187 * pow3[0] = 187 * 1 = 187
xi = most_sig_trit(187)
xi = (187 * 3) >> 8 = 561 >> 8 = 2.

We extracted t₄ = 2. Correct.
The conceptual "remainder" for the next step is remainder(187) = (uint8_t)(187 * 3) = 49.

n = 1 (Extracting t₃):
Here's the trick:
q_shifted = 187 * pow3[1] = 187 * 3
Due to the uint8_t cast, this becomes:
(uint8_t)(561) = 49.
This is the exact same value as the "remainder" from the previous step.
xi = most_sig_trit(49)
xi = (49 * 3) >> 8 = 147 >> 8 = 0.
We extracted t₃ = 0. Correct.

The "remainder" is remainder(49) = (uint8_t)(49 * 3) = 147.

n = 2 (Extracting t₂):
q_shifted = (uint8_t)(187 * pow3[2]) = (uint8_t)(187 * 9) = (uint8_t)(1683) = 147.
Again, this is the remainder from the prior step.
xi = most_sig_trit(147)
xi = (147 * 3) >> 8 = 441 >> 8 = 1. We extracted t₂ = 1. Correct.

n = 3 (Extracting t₁):
q_shifted = (uint8_t)(187 * pow3[3]) = (uint8_t)(187 * 27) = (uint8_t)(5049) = 185.
xi = most_sig_trit(185)
xi = (185 * 3) >> 8 = 555 >> 8 = 2. We extracted t₁ = 2. Correct.
```

And the first iteration will multiply 187 by 1:
```
(lldb) p (187 * 1) * 3 >> 8
(int) 2
      ↓
      2 0 1 2 0
```
Now for the next iteration we will multiply by 3, but notice that we are storing the result in an
unsigned 8 bit integer so we only have 8 bits, that is 0-255, so this will overflow (which is alright
and not undefined behavior like it would be for signed integers):
```console
(lldb) p 187 * 3
(int) 561
(lldb) p/u 561 % 256
(int) 49

(lldb) p/u (uint8_t) (187 * 3)
(uint8_t) 49
(lldb) p/u (uint8_t) (49 * 3) >> 8
(int) 0
      ↓
    2 0 1 2 0
```
```console
(lldb) p/u (uint8_t)(187 * 9)
(uint8_t) 147

(lldb) p (uint16_t)(147 * 3) >> 8
(int) 1
      ↓
  2 0 1 2 0
```
```console
(lldb) p/u (uint8_t)(187 * 27)
(uint8_t) 185
(lldb) p (uint16_t)(185 * 3) >> 8
(int) 2
      ↓
2 0 1 2 0
```
Or a little more compact:
```console
(lldb) p/u (uint8_t) (187 * 1) * 3 >> 8
(int) 2
(lldb) p/u (uint8_t) (187 * 3) * 3 >> 8
(int) 0
(lldb) p/u (uint8_t) (187 * 9) * 3 >> 8
(int) 1
(lldb) p/u (uint8_t) (187 * 27) * 3 >> 8
(int) 2
```
And we only process 4 elements so this will simply skip the last 0 trit.

## IQ (Importance  Quantization?)
This was introduced in https://github.com/ggml-org/llama.cpp/pull/4773.

In this case we don't consider each floating point value individually (even
though he handle them in blocks like we mention earlier) we treat a vector of 8
floating point values as one entity.
```
 [0.3, -0.1, 5.5, 3.2, 1.0, 2.0, 20.0, -15.0]
```
And what is done it that we use lookup tables to find the closest matching vector
and then use those values as the quantized values.
So we are doing vector quantization now instead of one-by-one quantization.
Imaging this as a vector which points to a position in an 8 dimensional vector
space.

Lets start by looking at block_iq2_xxs:
```c++
typedef struct {
    ggml_half d;
    uint16_t qs[QK_K/8];
} block_iq2_xxs;
static_assert(sizeof(block_iq2_xxs) == sizeof(ggml_half) + QK_K/8*sizeof(uint16_t), "wrong iq2_xxs block size/padding");
```
So we have the delta/scale is the global scale for the entire block.
And we have a block of size 32 uint16_t (2 bytes) so recall that this gives us
two 8-bit indices to a pattern of 8 weights. So we can represent a total of 16
weights with this:
```
qs_0                                       lookup table
    [0      7][0      7]                  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] 0
        ↑ idx 3  ↑ idx 128                                 ...
        +---------+--------------------->                  ...
qs_1
    [0      7][0      7]
...
qs_15
    [0      7][0      7]                  [1.0, ...                              ] 255
```
So the values stored in qs are actually indices into the lookup table.

To inspect the tables we can use the following command.
```console
$ g++ -E -DGGML_COMMON_IMPL_CPP src/ggml-common.h -o ggml-common-preprocessed.h
```
```c++
static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    ...
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};
```
So we are storing indices into this table and each entry in this table is a 8
dimensional vector.

```console
(venv) spark $ ./build-dgx-spark-release/bin/llama-imatrix -m models/Kimi-Linear-Q8_0.gguf -f imatrix-input.txt
```
I just created the input file with 1000 row to make sure the file imatrix could
be created. Now, this imatrix.gguf is then used during quantization:
```console
(venv) spark $ gdb --args ./build-dgx-spark-debug/bin/llama-quantize --imatrix imatrix.gguf models/Kimi-Linear.gguf IQ2_XXS
```
And we can set a breakpoint in quantize_row_iq2_xxs_impl:
```console
(gdb) br ggml-quants.c:3169
(gdb) r
```
```console
Thread 103 "llama-quantize" hit Breakpoint 1, quantize_row_iq2_xxs_impl (x=0xffe65fa11010, vy=0xffe5fe0002a0, n=2304, 
    quant_weights=0xaaaab2446fe0) at /home/danbev/work/llama.cpp/ggml/src/ggml-quants.c:3169
3169	    const int gindex = iq2_data_index(GGML_TYPE_IQ2_XXS);
```

```c++
void iq2xs_init_impl(enum ggml_type type) {
    const int gindex = iq2_data_index(type);
    const int grid_size = iq2_grid_size(type);
    if (iq2_data[gindex].grid) {
        return;
    }
    static const uint16_t kgrid_2bit_256[256] = {
            0,     2,     5,     8,    10,    17,    20,    32,    34,    40,    42,    65,    68,    80,    88,    97,
          100,   128,   130,   138,   162,   257,   260,   272,   277,   320,   388,   408,   512,   514,   546,   642,
         1025,  1028,  1040,  1057,  1060,  1088,  1090,  1096,  1120,  1153,  1156,  1168,  1188,  1280,  1282,  1288,
         1312,  1350,  1385,  1408,  1425,  1545,  1552,  1600,  1668,  1700,  2048,  2053,  2056,  2068,  2088,  2113,
         2116,  2128,  2130,  2184,  2308,  2368,  2562,  2580,  4097,  4100,  4112,  4129,  4160,  4192,  4228,  4240,
         4245,  4352,  4360,  4384,  4432,  4442,  4480,  4644,  4677,  5120,  5128,  5152,  5157,  5193,  5248,  5400,
         5474,  5632,  5654,  6145,  6148,  6160,  6208,  6273,  6400,  6405,  6560,  6737,  8192,  8194,  8202,  8260,
         8289,  8320,  8322,  8489,  8520,  8704,  8706,  9217,  9220,  9232,  9280,  9302,  9472,  9537,  9572,  9872,
        10248, 10272, 10388, 10820, 16385, 16388, 16400, 16408, 16417, 16420, 16448, 16456, 16470, 16480, 16513, 16516,
        16528, 16640, 16672, 16737, 16768, 16773, 16897, 16912, 16968, 16982, 17000, 17408, 17416, 17440, 17536, 17561,
        17682, 17700, 17920, 18433, 18436, 18448, 18496, 18501, 18688, 18776, 18785, 18818, 19013, 19088, 20480, 20488,
        20497, 20505, 20512, 20608, 20616, 20740, 20802, 20900, 21137, 21648, 21650, 21770, 22017, 22100, 22528, 22545,
        22553, 22628, 22848, 23048, 24580, 24592, 24640, 24680, 24832, 24917, 25112, 25184, 25600, 25605, 25872, 25874,
        25988, 26690, 32768, 32770, 32778, 32833, 32898, 33028, 33048, 33088, 33297, 33793, 33796, 33808, 33813, 33856,
        33888, 34048, 34118, 34196, 34313, 34368, 34400, 34818, 35076, 35345, 36868, 36880, 36900, 36928, 37025, 37142,
        37248, 37445, 37888, 37922, 37956, 38225, 39041, 39200, 40962, 41040, 41093, 41225, 41472, 42008, 43088, 43268,
    };
    ...
    const int kmap_size = 43692;
    const int nwant = type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ? 3 : type == GGML_TYPE_IQ2_S ? 1 : 2;
    const uint16_t * kgrid = type == GGML_TYPE_IQ2_XXS ? kgrid_2bit_256 :
                             type == GGML_TYPE_IQ2_XS  ? kgrid_2bit_512 :
                             type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ? kgrid_1bit_2048 : kgrid_2bit_1024;
    uint64_t * kgrid_q2xs;
    int      * kmap_q2xs;
    uint16_t * kneighbors_q2xs;
```
In this case we have:
```console
(gdb) p kgrid
$3 = (const uint16_t *) 0xfffff64488c8 <kgrid_2bit_256>
```
So recall that the the goals is to instead of quantizing every single number
indvidually we handling weights in blocks of 8.

Alright, so imagine we have our original model which is not quantized yet, it
has weights in FP32 or FP32. So we have our weights:
```console
 [0.3, -0.1, 5.5, 3.2, 1.0, 2.0, 20.0, -15.0]
```
And these is what llama-quantize will look at (and it will also look at the
imatrix to see which of these 8 are the most important, more on the imatrix
later).
Now, it will search the kgrid above and pick the one that fits our vector the
best, and it will save the index (lets say 18) into the model file. So after
quantization that weight which previously contains floating point values now
contains integer indices.

```console
 [18]
```
So instead of those 8 values in the original model we now only have one value for
those 8, and also a scale (d) stored. And of course this happends to all groups
of 8 float values but I'm only showing one here.

When we use this quantized model the GPU will read the index 18, and looks up
that position in the kgrid and unpacks the values stored there. It then multiplies
those integers by the scale (d).

So the grid is created like this:
```console
(gdb) f
#0  iq2xs_init_impl (type=GGML_TYPE_IQ2_XXS) at /home/danbev/work/llama.cpp/ggml/src/ggml-quants.c:3043
3043	    uint64_t * the_grid = (uint64_t *)malloc(grid_size*sizeof(uint64_t));
(gdb) p grid_size
$4 = 256
```
And this is the code:
```c++
    uint64_t * the_grid = (uint64_t *)malloc(grid_size*sizeof(uint64_t));
    for (int k = 0; k < grid_size; ++k) {
        // get a pointer to an uint64_t slot (which can store 8 bytes)
        int8_t * pos = (int8_t *)(the_grid + k);
        for (int i = 0; i < 8; ++i) {
            int l = (kgrid[k] >> 2*i) & 0x3;
            pos[i] = 2*l + 1;
        }
    }
```
So we allocate a new 256 array for this. And kgrid is the table from above. 
```console
(gdb) p k
$11 = 18
(gdb) p kgrid[k]
$12 = 130

(gdb) ptype kgrid[k]
type = const unsigned short
(gdb) p sizeof(kgrid[k])
$13 = 2
```
```c++
    static const uint16_t kgrid_2bit_256[256] = {
            0,     2,     5,     8,    10,    17,    20,    32,    34,    40,    42,    65,    68,    80,    88,    97,
          100,   128,   130,   138,   162,   257,   260,   272,   277,   320,   388,   408,   512,   514,   546,   642,
                         ↑
```
So we have two 8-bit values:
```console

00000000 10000010
```
```c++
int l = (kgrid[k] >> 2*i) & 0x3;
        (     130 >> 2*0) & 0x3;
```
```console
(gdb) python print(format(130, '032b'))
00000000000000000000000010000010
(gdb) p/t  0x3
$17 = 11
```
So above we are first shifting by 2 position each time, for the first iteration
this becomes:
```console
00000000000000000000000010000010
                              11
                              10            = 2
l = 2
pos[i] = 2*2+1;
pos[i] = 5;
```

_wip_



How this works is that we try to match this
8 value combo with a lookup table that has been trained/produced by a model.
This provides a 

```c++
    [GGML_TYPE_IQ2_XXS] = {
        .type_name                = "iq2_xxs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_xxs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq2_xxs,
        .from_float_ref           = NULL,
    },
```

Instead of storing quantized weights directly, store indices into a shared
lookup table. Lets start with the lookup tables as this is not something I've
looked at before. The structs looks like this:
```c++
typedef struct {
    uint64_t * grid;
    int      * map;
    uint16_t * neighbours;
} iq2_entry_t;

static iq2_entry_t iq2_data[4] = {
    {NULL, NULL, NULL},
    {NULL, NULL, NULL},
    {NULL, NULL, NULL},
    {NULL, NULL, NULL},
};
```
And these are initilized in
```c++
void ggml_quantize_init(enum ggml_type type) {
    ggml_critical_section_start();

    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   iq2xs_init_impl(type); break;
        case GGML_TYPE_IQ3_XXS: iq3xs_init_impl(256); break;
        case GGML_TYPE_IQ3_S:   iq3xs_init_impl(512); break;
        default: // nothing
            break;
    }

    ggml_critical_section_end();
}
```
```c++
void iq2xs_init_impl(enum ggml_type type) {
    const int gindex = iq2_data_index(type);
    const int grid_size = iq2_grid_size(type);
    if (iq2_data[gindex].grid) {
        return;
    }
    static const uint16_t kgrid_2bit_256[256] = {
        ...
    };
    static const uint16_t kgrid_2bit_512[512] = {
        ...
    };
    static const uint16_t kgrid_1bit_2048[NGRID_IQ1S] = {
        ...
    };
    static const uint16_t kgrid_2bit_1024[1024] = {
        ...
    };

    const int kmap_size = 43692;
    //const int nwant = type == GGML_TYPE_IQ1_S ? 3 : 2;
    const int nwant = type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ? 3 : type == GGML_TYPE_IQ2_S ? 1 : 2;
    const uint16_t * kgrid = type == GGML_TYPE_IQ2_XXS ? kgrid_2bit_256 :
                             type == GGML_TYPE_IQ2_XS  ? kgrid_2bit_512 :
                             type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ? kgrid_1bit_2048 : kgrid_2bit_1024;

}
```

Notice that this type requires an important matrix (imatrix):
```c++
bool ggml_quantize_requires_imatrix(enum ggml_type type) {
    return
        type == GGML_TYPE_IQ2_XXS ||
        type == GGML_TYPE_IQ2_XS  ||
        type == GGML_TYPE_IQ1_S;//   ||
        //type == GGML_TYPE_IQ1_M;
}
```

```c++
#define QK_K 256

typedef struct {
    ggml_half d;
    uint16_t qs[QK_K/8];
} block_iq2_xxs;
```
So we have 32 elements in `qs` and each element is 2 bytes so this is 64 bytes.
```c++
void dequantize_row_iq2_xxs(const block_iq2_xxs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    for (int i = 0; i < nb; i++) {

        const float d = GGML_FP16_TO_FP32(x[i].d);

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, x[i].qs + 4*ib32, 2*sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}
```

### Vector quantization
This is different from scalar quantization where each weight is mapped
individually to a quantized value, that is, each weight has its own bits.

With vector quantization a group of weights are mapped together into a single
codebook entry. The idea is: instead of asking "what number represents this
single weight?", we ask "which pre computed vector of 8 numbers best represents
this group of 8 weights". So for scalar quantization the unit of quantization is
just one weight at a time, but for vector quantization the unit is a group of
weights jointly, like a group of 2, 4, 8 for example.

This is what a block for this can look like in ggml:
```c++
typedef struct {
    ggml_half d;         // 2 bytes = 16 bits
    uint16_t qs[QK_K/8]; // QK_K=256, 256/8=32, 32 * 2 bytes = 64 = 512 bits
} block_iq2_xxs;
```
The I stands for importance quantization, the 2 means two bits, and xxs is just
for extra extra small.

So we have a total of 66 bytes which is 528 bits, and we are storing/encoding
256 weights in each block:
```console
528 bits / 256 weights = 2.0635 bits per weight.
```


The quantized uint16_t values (32 of them in this case are packed and contain
the following information:
* grid index, 8 bits: which of the 256 codebook vectors to use for a group of 8 weights
* sign bits,  7 bits: which of the 8 weights are negative.
* local scale 4 bits: fine grained scale per 32 weight sub block.

The code book is a lookup table of 256 uint64_t values. So each entry is 64 bits
, so that means each entry can represent 8 bytes. Each byte is 2 hex digits:
```c++
GGML_TABLE_BEGIN(uint64_t, iq2xxs_grid, 256)
    0x0808080808080808, // [8, 8, 8, 8, 8, 8,  8,  8]
    0x080808080808082b, // [8, 8, 8, 8, 8, 8,  8, 43]
    0x0808080808081919, // [8, 8, 8, 8, 8, 8, 25, 25]
    0x0808080808082b08, // [8, 8, 8, 8, 8, 8, 43,  8]
    ...
GGML_TABLE_END()
```
And the entire table contains only those three hex values. To understand this
we have to understand what they represent.
```console
{8, 25, 43}

25-8=17
43-24=18 ≈ 17

0.5 * 17 = 8.5
1.5 * 17 = 25.5
2.5 * 17 = 42.5

[-2.5, -1.5, -0.5,  0.5, 1.5, 2,5]
[-43 , -25 , -8  ,    8,  25, 43 ]
```
Lets take an example of floating point values to understand this better:
```console
w = [-0.02, 0.07, -0.01, -0.02, 0.11, -0.03, 0.02, -0.02]

Remove the signs
w = [0.02, 0.07, 0.01, 0.02, 0.11, 0.03, 0.02, 0.02]

Orignal signs:
s = [-, +, -, -, +, -, +, -]
Odd number of negative values, so we flip the smallest (magnitude value, the
value closest to zero). Which is -0.01 so we flip that giving:
s = [-, +, +, -, +, -, +, -]
```
This allows us to save one bit for reach uint26_t value stored we have 4*7=28
instead of 4*8=32. Those extra 4 bits can then we used for the sub-block scale.

So lets say our delta is 0.0025 for this block:
```console
w = [0.02/0.0025, 0.07/0.0025, 0.01/0.0025, 0.02/0.0025, 0.11/0.0025, 0.03/0.0025, 0.02/0.0025, 0.02/0.0025]
  = [8.0, 28.0, 4.0, 8.0, 44.0, 12.0, 8.0, 8.0]
```
This brings us to the same scale but notice these are not exact matches for the
values in the loopup table, they are only one of three values {8, 25, 43}. So
what we do is find the closes in the grid using the smallest square distance).
```console
Target:      [  8.0, 28.0,  4.0,  8.0, 44.0, 12.0,  8.0,  8.0 ]

Candidate 0: [  8,    8,    8,    8,    8,    8,    8,    8   ]  -> bad match (misses 28 and 44)
Candidate 1: [  8,    8,    8,    8,    8,    8,    8,   43   ]  -> wrong positions
Candidate k: [  8,   25,    8,    8,   43,    8,    8,    8   ]  -> very close!
```
We don't store floats or quantized integer values, instead we store the following
for these 8 weights:
* Grid index k (8 bits)
* Sign bits 0b100101010 (7 bits)
* Scale db: shared accross 32 weights plus the superblock d.

To dequantize later we can do the following:
```console
1) Look up grid[k]:
    [  8,    25,     8,     8,    43,      8,        8,   8   ]
2) Reapply the signs:
    [ -8,   +25,    +8,    -8,   +43,     -8,       +8,   -8  ]
3) Multiply by db=0.0025:
    [ -0.02, 0.0625, 0.02, -0.02, 0.1075, -0.02,  0.02, -0.02 ]

Original:      [ -0.02,  0.0700, -0.01, -0.02,  0.1100, -0.03,  0.02, -0.02 ]
Reconstructed: [ -0.02,  0.0625, +0.02, -0.02,  0.1075, -0.02,  0.02, -0.02 ]
```
_wip_
