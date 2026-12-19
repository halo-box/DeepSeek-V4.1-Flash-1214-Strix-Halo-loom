# Kit arch-module contract (gen_llm.py trunk + build.py), for kit/gen_ds4.py

Paths relative to `kit/`; line numbers from the current copy. NemoChonk (`gen_nemochonk.py`, `NC`) is the worked example.

## Key constraints (summary)
1. Hooks in gen_llm.py: import 178-180; `%x` resize + `program_parts()` 8098-8104; embed 8117; layer_text 8299/8307;
   draft flags 8341/8441; BF16 8557; `kernels()` 8641 (**inside `if MOE:`**: cfg needs a "moe" block); `head_rewrite` 8916-8919.
2. `program_parts` returns a 3-tuple (prologue, embed, layer_text); the head read is fused into the last block's `after()`.
3. The trunk always emits the head: `%head = command.parameter %weights, "output.weight"` + g_head_mv(_t4) + g_head_select.
   TENS must contain `token_embd.weight` (sized at 7971, format 1727) and `output.weight` of types `tensor_bytes()`/`formats.SB`
   know. NemoChonk regex-replaces the head launch afterwards (head_rewrite 1871).
4. Head output layout: `%logits` [spans][CHUNKS*128] f32, `%partials` [spans][CHUNKS][2] i32 (max bits, first argmax row),
   CHUNKS = (V+127)/128, for spans with flags bit0; select/penalties/topk/logits export read these.
5. `%h` must hold the final normalized hidden [t][H] f32. Keep the `%h`/`%x_size` alloca line (drafting asserts it).
6. Paged planes share `POS_BYTES = 2*kv_heads*head_dim` (hard-coded in g_kv_offset via COMMON replace, build.py pos_bytes,
   storage.loom @@POS_BYTES@@); trunk asserts head_dim in {64,128,256}: DS4 needs fake heads/kv_heads/head_dim/kv_layers to
   get its plane geometry.
7. Planes = 2*kv_layers + qsa_planes; more need build.py kv_per_position + @@PLANES@@ edits; other per-position sizes need a
   storage geometry "region" record (qsa_storage.py precedent).
8. Per-row private state = recurrent slot: origins records [0] reader slot base, [1] writer slot base, [3] fork position;
   `@g_gdn_slots`. Size = build.py `recurrent_bytes` (today from gdn/shortconv only): add DS4 ring bytes there AND in
   gen_llm `ring_offset()` (penalty token ring follows; build passes LLM_RING_OFFSET).
9. Forks copy nothing: a span starting at the fork position reads the reader slot and writes the writer slot (copy what it
   doesn't overwrite, like g_gdn_conv / g_hist 5240-5270); verify spans (flags & 4) must not publish state.
10. Safetensors mode: `hf_rename` (7921-7957) asserts every `command.parameter %weights` name is in TENS with an "hf" key.
11. build.py ignores `extra_parameter_files` in safetensors mode (only GGUF branch, line 204): list all files in weights.files.
12. Parameter files are symlinked into the package by basename (1118-1123): basenames must be unique (quant `model-*`
    vs engram `model-0004x-of-00048`!).
13. `live_row_skip` (2314) rewrites `[%t]` launches with the one-WG-per-token pattern into `_lv` copies skipping padding;
    exempt names match `attention|qsa_attend|token_info|embed|g_hc_pp|g_hc_pt` or take `%features|%outputs|%tokens|%metadata`.
14. A cfg "mtp" block auto-enables MTP drafting (asserts trunk attention text): build with `--draft none` / `SPEC=off`
    until DSpark exists.
15. build.py needs loom-kb (KIT_SOURCE kb_root or LOOM_KB_ROOT) and a full chat block. Memory = weights + pool*kv_per_position
    + workspace (largest program's allocas at tokens=prefill + 3 GiB) + 2*rows*recurrent_bytes. Context > 262144 needs
    KERNEL_CONTEXT + bounds written `range(%x, 0, 262143)` so `lift_context_cap` rewrites them.

## Program resources (`@llm_advance`, gen_llm.py:7972-8120)
`command.def public @llm_advance() launch(%weights, %residual, %metadata, %origins, %arena, %tokens, %outputs)`.
Config: `%t` (1..8192), `%spans`, `%context`, `%pool`. Shapes: `%gemm` (t>=64), `%single`, `%big`, `%huge`, `%prefill_shape`.
Buffers ([t]-sized f32): `%x %h %y`(H), `%q %o`, `%k %v`, `%f`, `%info` (16 B/token), `%partials`, `%logits`, `%pacc %pml`,
`%s_h %s_o %s_f`, `%h16 %o16 %f16`; moe_alloc buffers if cfg moe. Before embed: g_token_info, flash/fallback lists.
`%info` record: [row (-1 padding), absolute position, live 0/1, span index] i32.
`%metadata`: header [span count, eos id, ., .]; at +16 per span 9 i32: [length, start pos, temperature bits, row, first input
token index, top_p bits, flags, top_k, seed]; flags bit0 = produce a token, 4 = speculative verify (no state publish), 32 penalized.
`%origins`: per-row view<5xi64> [reader slot base, writer slot base, 0, fork position, byte offset of row page map (i32 per
16-position block)]. `%arena`: planes then per-row private regions.
g_kv_offset (267-292): page = map[pos/16]; slot = page*16 + pos%16; bytes = (plane*pool + slot)*POS_BYTES.
Scratch: `buffer.alloca<global> align(256)` sized by `index.scale %t|%spans, %bytes`; build.py workspace estimate folds only
config.get/constants/index arith/scf.select.

## Parameters / cfg
`cfg["tensors"]`: {name: {"type", "shape" (K fastest), "hf"?, "prep"?}}; tensor_bytes: f32 4, f16/bf16 2, else n//SB*FMT.
Safetensors mode: cfg `weights = {"format": "safetensors", "files": [...]}` and `source.kind = "safetensors"` (gen_llm keys
BF16_VALUES / prep on source.kind 8475, 8834). Minimum gen_llm keys: hidden (%32, <=8192), heads, kv_heads, head_dim
{64,128,256}, vocab, layers, ffn, rms_eps, rope_theta, tensors; optional rope_dims, kv_layers, moe, mtp, eos ids, source.
build.py: chat (required: generation_prompt_plain, call_format, tool_item_prefix, history_think_scope, terminal, system_prefix,
user_prefix, assistant_prefix, suffix, generation_prompt, tools_prefix/suffix, tools_system_separator, tool_turn_prefix,
tool_item_suffix, tool_turn_suffix, content_call_separator, call_separator, tools_after_system, tools_function_only,
trim_content, history_think), name, arch, context_length, prefill_capacity.

## build.py flow
early exits (71-86) -> chat check -> draft select -> kb_choices -> KV/weight sizing (138-217) -> run gen_llm.py with
LLM_CONFIG/LLM_OUT/LLM_TOKENIZER/LLM_DRAFT/LLM_RING_OFFSET (272-281) -> workspace -> context/pool budget (302-340) ->
templates (924-1050) -> tokenizer rewrite -> parameter symlinks (1118-1128) -> model.json (1150-1217) -> dual_target,
split_library, llm_config.json -> prints --memory_bytes.

## Precedents for DS4
Multi-stream residual: NC `%x` resize + `k_mix`; hc_llm.py (qwen4exp mHC). Per-row state with forks: gen_gdn.py SLOT
(94-158), g_hist. Extra planes: gen_qsa.py (40-42), qsa_storage.py regions. NVMe-streamed tables: gen_ple.py / ple_stream.py
(build.py 1191-1199). Custom head: NC head_rewrite. Custom weight names: NC `pw()` (1356-1361).
