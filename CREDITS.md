# Credits

This recipe puts other people's work on another machine. Without the projects below there would be nothing to port.

## Model and weights

- **[DeepSeek](https://huggingface.co/deepseek-ai)** (MIT): DeepSeek-V4.1-Flash-1214, its DSpark draft blocks, its Engram tables (shards 47 and 48,
  downloaded from them) and the reference inference code this port was checked against.
- **[Mia's AI Lab](https://huggingface.co/Mia-AiLab)**: the
  [DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) quant (1.55 bpw EXL3). It is served
  unmodified: the same bytes, regrouped per layer. This quant is the reason the model fits in 128 GB at all.
- **[turboderp](https://github.com/turboderp-org)** (MIT): [ExLlamaV3](https://github.com/turboderp-org/exllamav3), the EXL3 format and the `mul1` codebook. Our
  decoders were validated against it.

## The recipe this one follows

- **[MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark)** (Apache-2.0): the original.
  Expert top-p 0.85, the decoder tail on the last 128 tokens, Engram read-ahead, copy drafting, DSpark depth pricing, the packed KV, four slots, the
  memory guard and the layout of this README come from it. `docs/TRICKS.md` lists each idea with its source.
- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0): the engine and the CUDA kernels behind it, which we
  read closely and wrote again for another GPU and compiler.

## Loom

- **[ROCm/hrx-system](https://github.com/ROCm/hrx-system)** by AMD: the HRX runtime and the Loom compiler and server (`hrx-loom` 0.3.0).
- **[loom-fun](https://huggingface.co/loom-fun)** (MIT): [loom-skills](https://github.com/loom-fun/loom-skills), whose model kit `kit/` is a modified copy of, and
  [DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-loom](https://huggingface.co/loom-fun/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-loom), the same model in Loom with another
  quant: 4,096-token chunks, strips that fit the cache, bucketed expert tiles, fused hyper-connections and WMMA attention follow their design.
- **[Gufo](https://github.com/gufo-org/gufo)** and **Lucebox** (MIT): grouping the experts of several tokens in one decode step, and other techniques loom-fun builds on.

## Containers

- **[kyuz0/amd-strix-halo-toolboxes](https://github.com/kyuz0/amd-strix-halo-toolboxes)**: the container flags for Strix Halo GPUs (`/dev/kfd`, `/dev/dri`,
  the kept groups, `seccomp=unconfined`) follow their toolboxes.

## Measurements

- **[MiaAI-Lab/sparkDash](https://github.com/MiaAI-Lab/sparkDash)** (Apache-2.0): the benchmark behind every speed table. `tools/sparkdash/run.mjs` only calls its functions.

Mistakes in this port are ours, not theirs.
