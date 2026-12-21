# rackplan

**Speed-of-light inference planning for frontier open-weight models on rack-scale GPU systems.**

rackplan tells you how today's largest open models fit and perform on the two
current 72-GPU racks:

| Rack | GPUs | HBM per GPU | HBM per rack |
|---|---|---|---|
| NVIDIA Vera Rubin NVL72 (VR200) | 72 Rubin | 288 GB HBM4 | 20.7 TB |
| AMD Helios | 72 Instinct MI455X | 432 GB HBM4 | 31 TB |

For a model, a precision plan and a workload (input and output length, minimum
speed per user), it works out:

- how much memory the weights and each user's KV cache take
- how many GPUs one copy of the model (a *replica*) needs, and how many replicas fit in a rack
- the best-case decode speed per user and total throughput per rack, with and without prefill
- whether each configuration is limited by compute, memory bandwidth, the scale-up network or fixed latency

It runs offline, has no runtime dependencies, and finishes in well under a second.

> This is rackplan 2.0, a complete rewrite. Version 1 (a generic transformer
> memory and FLOPs calculator) is in the git history before
> [PR 1](https://github.com/reunicles/Model_Calculator/pull/1).

## Contents

- [Supported models](#supported-models)
- [Install](#install)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Reading the output](#reading-the-output)
- [How the estimates work](#how-the-estimates-work)
- [Assumptions and limits](#assumptions-and-limits)
- [Hardware profiles](#hardware-profiles)
- [Adding a model or a rack](#adding-a-model-or-a-rack)
- [Validation and tests](#validation-and-tests)
- [Project layout](#project-layout)

## Supported models

| Short name | Hugging Face repo | Total | Active | Checkpoint formats | Attention |
|---|---|---|---|---|---|
| `deepseek-v4-pro` | [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | 1.60T | 49B | FP4 experts, FP8 rest | **Sparse.** 30 CSA layers (4:1 compressed, top-1,024) and 31 HCA layers (128:1 compressed), plus a 128-token sliding window |
| `kimi-k3.1-pro` | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 2.78T | 104B | MXFP4 experts, BF16 rest | **Sparse + linear.** 24 MLA layers with DSA sparse attention (top-2,048) and 69 Kimi Delta Attention layers |
| `qwen3.8-2.4t` | [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) | 2.45T | 93B | BF16 | **Linear hybrid.** 23 gated GQA layers and 69 Gated DeltaNet layers |
| `glm-5.3` | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) | 753B | 40B | FP8 | **Sparse.** MLA with DSA sparse attention on all 78 layers (top-2,048) |

All four are mixture-of-experts models with 1M-token (or 256K for Qwen)
context. Older models and older racks are intentionally not supported.

## Install

Requires Python 3.11 or newer.

```bash
git clone https://github.com/reunicles/Model_Calculator.git
cd Model_Calculator
pip install -e .          # installs the `rackplan` command
```

You can also run it without installing: `python -m rackplan ...` from the repository root.

## Quick start

```bash
rackplan models                                      # list models and racks
rackplan show deepseek-v4-pro                        # size of weights and KV cache
rackplan compare glm-5.3                             # both racks, default 8K in / 1K out
rackplan compare deepseek-v4-pro --input 128k --output 4k
```

```
$ rackplan compare deepseek-v4-pro --input 128k --output 4k
DeepSeek-V4-Pro  |  experts=mxfp4 weights=fp8 embeddings=bf16 kv=fp8  |  131,072 in / 4,096 out  |  floor 50 tok/s per user
weights 863 GB, cache 0.67 GB per sequence

rack                     GPUs/replica replicas  batch tok/s/user  tok/s/rack   +prefill   HBM    bound  TTFT ms
---------------------------------------------------------------------------------------------------------------
AMD Helios (MI455X)                72        1  40587        119   4,834,691    412,020   90%   memory       10
NVIDIA Vera Rubin NVL72            72        1  26342        150   3,952,964    358,374   89%   memory       11
```

## Commands

### `rackplan models`

Lists the bundled models with their total and active parameters and attention
layer mix, followed by the available racks.

### `rackplan show MODEL`

Parameters, weight size at the chosen precision, and KV cache per token, plus
the cache per sequence at 8K, 128K and 1M context.

```
$ rackplan show deepseek-v4-pro
deepseek-ai/DeepSeek-V4-Pro
  parameters      1.60T total, 48.9B active per token
  layers          61: 31 hca, 30 csa
  precision       experts=mxfp4 weights=fp8 embeddings=bf16 kv=fp8
  weights         863 GB
  KV cache        4.81 KiB per token + 4.0 MB fixed per sequence
                      8K context: 0.04 GB per sequence
                    128K context: 0.65 GB per sequence
                   1024K context: 5.17 GB per sequence
```

### `rackplan plan MODEL --rack RACK`

Plans one rack (default `vr200_nvl72`). Add `-v` for the step-time breakdown.

```
$ rackplan plan kimi-k3.1-pro --rack mi455x_helios --input 128k --min-tps 100 -v
AMD Helios (MI455X)                72        1   6159        108     663,154     55,040   58%   memory       18
                         step 9.3 ms = max(compute 0.9, memory 7.1) + network 1.4 + latency 0.7; min 5 GPUs to fit; prefill 106,705 tok/s/GPU
                         unconfirmed specs: hbm_tb_s, scale_up_tb_s, fp4, bf16
```

### `rackplan compare MODEL`

The same as `plan`, for every rack, one row each.

### Options

`MODEL` is a short name from the table above or the full Hugging Face repo id.

| Option | Default | Meaning |
|---|---|---|
| `--input` | `8k` | Input (prompt) tokens per request. Accepts `8k`, `128k`, `1m` or a plain number |
| `--output` | `1k` | Output tokens per request |
| `--min-tps` | `50` | Minimum decode speed per user, tokens/s. The planner maximises rack throughput subject to this |
| `--gpus` | search | Fix GPUs per replica instead of searching |
| `--rack` | `vr200_nvl72` | `plan` only: `vr200_nvl72` or `mi455x_helios` |
| `--experts` | checkpoint | Format of routed-expert weights |
| `--weights` | checkpoint | Format of every other linear layer |
| `--embeddings` | `bf16` | Format of token embeddings and LM head |
| `--kv-cache` | `fp8` | Format of the KV cache |
| `--compute` | from experts | Tensor-core rate to use: `fp4`, `fp8` or `bf16` |
| `--compute-eff` | `0.6` | Fraction of dense peak FLOPs reached |
| `--memory-eff` | `0.8` | Fraction of peak HBM bandwidth reached |
| `--network-eff` | `0.7` | Fraction of scale-up bandwidth reached by the all-to-all |
| `--layer-latency-us` | `8` | Fixed cost per layer per decode step, microseconds |
| `--max-batch-per-gpu` | `1024` | Cap on sequences in flight per GPU |
| `-v` | off | Show the step-time breakdown and unconfirmed specs |

Formats: `bf16`, `fp16`, `fp8`, `mxfp8`, `nvfp4`, `mxfp4`, `fp32`.

Changing formats is a quick what-if. For example, to see Qwen3.8 requantized to
NVFP4 experts and FP8 elsewhere:

```bash
rackplan compare qwen3.8-2.4t --experts nvfp4 --weights fp8
```

This cuts its weights from 4,892 GB to 1,402 GB.

## Reading the output

| Column | Meaning |
|---|---|
| `GPUs/replica` | GPUs holding one copy of the model |
| `replicas` | Copies that fit in the rack (72 / GPUs per replica) |
| `batch` | Sequences decoded together on one replica |
| `tok/s/user` | Decode speed each user sees |
| `tok/s/rack` | Output tokens per second for the whole rack, decode only |
| `+prefill` | Output tokens per second when the rack also runs every request's prefill. This is the fairer number for long prompts |
| `HBM` | Share of the replica's HBM used by weights and KV cache |
| `bound` | What limits the step: `compute`, `memory` (HBM bandwidth), `network` (scale-up all-to-all) or `latency` (fixed per-layer cost) |
| `TTFT ms` | Time to first token for one request on an idle replica |

The header line shows the precision plan, workload and per-user floor, then the
total weight size and the KV cache for one sequence at full length.

## How the estimates work

### Models are built layer by layer

Each model is read from its `config.json` (bundled in `rackplan/models/`) into a
list of layers. Every layer has an attention block and a feed-forward block, and
each block type supplies its own weights, FLOPs (counted as 2 per
multiply-accumulate) and cache:

| Attention type | Used by | Cache per sequence | Work per decoded token |
|---|---|---|---|
| GQA, sliding window | Qwen full layers | 2 × KV heads × head dim per token (a window is a fixed size) | all cached tokens, or the window |
| MLA | Kimi | (latent rank + RoPE dim) per token | all cached tokens, weight-absorbed |
| MLA + DSA | GLM, Kimi | as MLA, plus indexer keys | the indexer scores every token; attention reads only the top-k |
| CSA / HCA | DeepSeek V4 | head dim ÷ compression ratio per token, plus a fixed window | the window plus the top-k compressed entries (CSA) or all compressed entries (HCA) |
| Linear (Gated DeltaNet, KDA) | Qwen, Kimi | a fixed recurrent state; nothing grows with context | read and update the state |

Feed-forward blocks are dense (gated MLP) or mixture-of-experts. MoE blocks know
their expert count, top-k, shared experts and router, so the planner can tell
how many experts a batch touches.

### Precision is set per component

Routed experts, other weights, embeddings and the KV cache each have their own
format. Block-scaled formats include their scale overhead:

| Format | Bits per value | Why |
|---|---|---|
| NVFP4 | 4.5 | 4-bit values plus one FP8 scale per 16 |
| MXFP4 | 4.25 | 4-bit values plus one E8M0 scale per 32 |
| FP8 | 8 | per-block FP32 scales are negligible |
| BF16 | 16 | |

### One decode step

A replica of `n` GPUs splits routed experts across GPUs (expert parallelism) and
shards every other weight evenly. One decode step for a batch of `B` sequences
costs:

- **Compute:** B × (2 × active parameters + attention FLOPs at the mean context)
- **Memory:** every non-expert weight, every expert that at least one token in
  the batch was routed to, and B × the KV cache read at the mean context
- **Network:** each token's hidden state sent to its top-k experts and back, at
  every MoE layer, across the scale-up fabric
- **Latency:** a fixed cost per layer

```
step time = max(compute / FLOPs, memory / HBM bandwidth) + network / scale-up bandwidth + latency
```

Each resource is derated by its efficiency factor. The planner tries GPU counts
from the smallest that fits up to the full rack and batch sizes up to the memory
and per-GPU caps, then keeps the combination with the highest rack throughput
that still meets `--min-tps`.

### Prefill

Prefill cost is the linear-layer FLOPs for every input token plus the causal
attention cost for that attention type, treated as compute-bound. `+prefill`
charges that GPU time to each request alongside its decode time.

## Assumptions and limits

- **These are upper bounds.** Published comparisons of roofline estimators put
  them roughly 40 to 60% above measured end-to-end latency. Use rackplan to
  compare racks, models and precisions. Before using it to size a purchase,
  calibrate the `--*-eff` flags against measurements.
- **Dense FLOPs only.** NVIDIA's 50 PF NVFP4 "inference" figure for Rubin is the
  sparse/adaptive-compression number; rackplan uses the 35 PF dense figure. AMD
  does not say whether MI455X's 40 PF FP4 is dense. It is treated as dense and
  flagged. If it turns out to be sparse, compute-bound results will favour VR200.
- **FP4 experts run at the FP4 rate,** which assumes 4-bit activations too. For
  weight-only FP4 with FP8 activations, pass `--compute fp8`.
- **Not modelled yet:** speculative decoding (MTP weights are stored but idle),
  prefill/decode disaggregation across racks, expert load imbalance, multi-rack
  scale-out, and activation memory beyond the fixed per-GPU reserve.
- **Uniform routing** is assumed when counting experts touched per batch.

## Hardware profiles

Each rack is a TOML file in `rackplan/hardware/`, with per-GPU figures, a source
URL, and a `[confirmed]` table marking any figure where vendor sources disagree
or that hasn't been published.

| Per GPU | VR200 | MI455X |
|---|---|---|
| HBM4 | 288 GB | 432 GB |
| HBM bandwidth | 19.2 TB/s ¹ | 23.3 TB/s ¹ |
| Dense FP4 | 35 PF | 40 PF ¹ |
| Dense FP8 | 17.5 PF | 20 PF |
| Dense BF16 | 4 PF | 5 PF ¹ |
| Scale-up, per direction | 1.8 TB/s ¹ | 1.8 TB/s ¹ |

¹ Unconfirmed as of 2026-12-20. NVIDIA's product page says 19.2 TB/s and its
developer blog says 22 TB/s. Scale-up figures don't say which direction they
count. MI455X FP4 isn't labelled dense or sparse, and its BF16 figure comes from a chart.

Sources: [NVIDIA Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/),
[NVIDIA Rubin platform blog](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/),
[AMD Instinct MI400 series](https://www.amd.com/en/products/accelerators/instinct/mi400.html).

When vendors publish final numbers, edit the TOML file and flip its `confirmed` flag.

## Adding a model or a rack

**A rack:** copy one of the TOML files in `rackplan/hardware/`, change `key`,
`name` and the figures, and it appears in `rackplan models` and `compare`
automatically.

**A model with a supported architecture:** run `rackplan show <org>/<repo>`. The
config is fetched from huggingface.co and cached in `rackplan/models/`. Add a
short name to `CATALOG` in `rackplan/hf.py` and a reference row to
`tests/test_models.py`.

**A new architecture:** write a builder in `rackplan/hf.py` that turns the
config into layers (`FullAttention`, `LatentAttention`, `CompressedAttention`
or `LinearAttention`, with `DenseFFN` or `MoEFFN`), and register it in
`BUILDERS` under the config's `model_type`. Then add a test that checks the
total against the parameter count Hugging Face reports for the checkpoint
(`https://huggingface.co/api/models/<repo>?expand[]=safetensors`).

To refresh a bundled config: `python -c "from rackplan import hf; hf.fetch_config('zai-org/GLM-5.3', refresh=True)"`.

## Validation and tests

```bash
pip install -e '.[test]'
pytest
```

The tests pin each model to figures published with its checkpoint:

| Check | Result |
|---|---|
| Total parameters vs Hugging Face's count | within 0.01% for all four models |
| Weight bytes at native precision vs checkpoint size | within 1% |
| DeepSeek V4-Pro KV cache per token (BF16) | exactly 9,848 B, the published 9.617 KiB |
| GLM-5.3 KV cache per token | 78 latent layers plus 21 indexer layers, as configured |

Other tests cover precision formats, both hardware profiles, and planner
behaviour (memory fit, batch trade-offs, the per-user floor, prefill cost).

## Project layout

```
rackplan/
  cli.py            command line (models, show, plan, compare)
  hf.py             config loading and one builder per architecture
  model.py          layer, attention and feed-forward types
  planner.py        memory fit, decode roofline, prefill
  precision.py      number formats and the per-component precision plan
  hardware.py       loads rack profiles
  hardware/*.toml   VR200 NVL72 and MI455X Helios specs, with sources
  models/*.json     bundled config.json for each supported model
tests/              pytest suite
```
