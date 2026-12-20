# The optimizations, where they come from, and what they gained here

Working notes for DeepSeek-V4.1-Flash-1214 (DS4) on Strix Halo with Mia's EXL3 quant, in the order we learned things: later sections correct earlier
ones, and the README has the current numbers. Paths under `ref/` and `.local/` are local copies of the sources named here.

Sources
- **Mia / TensorFold**: `ref/tensorfold` (zig `zig/src/families/deepseek_v41`, CUDA `zig/kernels/cuda`).
- **loom-fun**: `huggingface.co/loom-fun/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-loom`, sources in `.local/lf_ds4/program` (git-ignored; fetch
  again if missing). Same model in Loom on gfx1151 ("Gorgon Halo", 192 GB), other quant (GGUF IQ). Credits Gufo and Lucebox (MIT).
- **Official**: `ref/ds-inference/model.py`.

## Decode

| Trick | Who | Us | Source / notes |
|---|---|---|---|
| Unpack an expert once for all rows that use it | both | **done** `x3k/gen_moes.py` | `exl3_grouped.cuh`; loom-fun `dspark/kernel/ds41_dspark_moe_vbucket.loom` |
| Number of drafts chosen each round from the confidence head and a cost table | both | **done** `ds4_dsp_conf`, `ds4_dsp_plan`; costs in `ROUND_MS` | `draft/depth.zig` bestK; loom-fun `ds41_dspark_evict_select_epoch`. By live rows over all streams; 1 .. 4 measured, 5 and up estimated. Re-measure `ROUND_MS` (`DSP_COST`) after every step-cost change |
| Per-position correction of the confidence (kept / predicted) | Mia | **done** `ds4_dsp_learn` | `draft/calib.zig` (decay .97, prior 2, factor 0.2 .. 3); kept on the device behind the draft cache, one table for all streams. Off: `DSP_CALIB=0` |
| Markov step over a shortlist | both | **done** (margin 20) | |
| Dense kernels take 8 rows a weight read, only live rows | loom-fun | **done** `_b8`, `_lv`; row loops of 1, 2, 4, 6, 8; verify and drafter heads too | dense reads already run at ~206 of 240 GB/s up to 4 rows. Dense reads of a step, standalone (`x3k/bench_step.py`): 38 ms at 1 row, 43 at 4, 50 at 6 (61 before the 6-row loop), 61 at 8. An 8-row step with <= 4 live rows still costs 2-4 ms more than a 4-row step |
| **Copy drafting** (longest suffix match in the history) | both | **done** `x3k/gen_dspcopy.py` | match 4 .. 63 over the row's whole history, ties to the newest; her bands, priors and decays; up to 7 drafts (the server's packet holds 8 rows; hers go to 16). Needs `--draft-depth 7` to pay: depth 3 also caps copies at 3. Off: `DSP_COPY_MIN=64` |
| **Wide steps**: 5 to 16 rows cheap, so depth 5 and long copies pay | Mia | **done** for the dense layers `x3k/gen_x3mm16.py`, open for the experts | estimated round: 72 ms at 4 rows, 94 at 6, 119 at 8: our 8-row loops are compute-bound. DSpark stays at 3 drafts (`DSP_DEPTH`) |
| **Drafting with several streams**, depths chosen together | Mia | **built, still gated off** `ds4_dsp_plan` | `draft/joint.zig`: best marginal gains first, scanned against the cost of all live rows. Build with `SPEC_OCC_MIN=3` (2 streams draft) or `5` (up to 4) and measure; the cost model expects a small gain at 2 streams and about none at 4 |
| Compact the verify step (drop cut rows, do not just mask them) | loom-fun | **done**, in `ds4_dsp_plan` | `ds41_igpu_dspark_compact_target`; packets of at most 64 live rows are packed, so live rows are a prefix and the `_lv` matvecs follow them. Off: `DSP_COMPACT=0` |
| No draft pass in a round of sure copies | both | built, off | `DSP_SKIP=0.8`: every drafter launch gets an indirect grid (0 when all streams copy); its cost is not measured |
| Next round queued before this one is read back | both | check | `round_graph.zig`; Loom `continuation_epochs: 2` |
| Drafter catch-up beside the target's tail | Mia | todo | `TF_DSV41_DRAFT_OVERLAP` |
| Short contexts skip the indexer | Mia | check | `TF_DSV41_SHORT_IDX_SKIP`: everything is visible below ratio x 512 |

## Prefill

| Trick | Who | Us | Source / notes |
|---|---|---|---|
| Layers 20-39 run only the last 128 tokens | both | **done** `x3k/gen_ds4tail.py` | `ced.zig` (127 rows + the last token). Bounded, not bit-exact |
| That tail only once a prompt, not once a chunk | both | **done** `x3k/gen_ds4tail.py` | Inner chunks of 128+ tokens leave layers 20-39 out; layer 20's input of their last 128 tokens goes to the row slot (+10 MiB a slot), so forks and the prefix cache carry it. A later span of < 128 tokens starts from it: the host marks the positions and runs that epoch in a shape with room for 128 rows a span (`gate_tail` in `kit/ds4_engram.py`). The drafter's catch-up runs on the packed tails only. `DS4_TAIL_ONCE=0` at build time: off. Kernels, host function and catch-up tested alone. Expected ~0.2 s an extra chunk |
| **4,096-token chunks** | loom-fun | **done**: `--prefill 4096` | Scratch 1.50 -> 0.72 GB at 1,536 tokens, 4.00 -> 0.88 GB at 4,096 (4K context), plus the residual stream now in the residual allocation (82 KB a token: 0.13 / 0.34 GB). Attention, Engram and all dense linears run in strips of 1,024 rows, experts in strips of 15,168, and buffers of phases that never overlap share one allocation (`PHASES` in `kit/gen_ds4.py`). One encoder layer replayed on random input (near-uniform routing, the worst case): 93 ms at 1,536 before, 82 ms now, 200-210 ms at 4,096 |
| GEMM activations must fit the 32 MB cache | loom-fun (strips of 2,176) | **done** `Ctx.strips` in `x3k/ds4_block.py` | every column tile rereads all rows: wo_b costs 2.07 us a row at 1,536 rows, 5.0 at 4,096. Running the columns first instead (other workgroup order) is slower |
| Engram reads overlap the GPU: layer 1's rows during layer 0, layer 14's during 0-13 | both | **done** `kit/ds4_engram.py` | the target is three command programs (`llm_ds4_part0`, `llm_ds4_part1`, `llm_advance` / `llm_verify`), layer 14's read is chained after layer 1's. `DS4_ENGRAM_OVERLAP=0` at build time: both reads before layer 0 |
| **The next chunk's Engram rows are read while this chunk runs** | Mia (`TF_DSV41_PREFETCH_AHEAD`) | **done** `kit/ds4_engram.py` | `continuation_epochs: 2` makes the host hand over the next chunk's plan and tokens; we use them only as a hint and read 8 bytes of every row into a sink, so the next chunk finds the pages in the cache (replay of 4,352 tokens: 1.1-1.5 s cold, 22 ms after the hint, nothing left on disk). Chunk 1 gains nothing. 30 MB. Cost: with 3 or more chunks the automatic prefix checkpoint can sit one chunk earlier, and the server's epoch counters count the hints. `DS4_ENGRAM_AHEAD=0` at build time: off. Draft depth 0 needs it off |
| Next chunk's rows read ahead | Mia | **done** `kit/ds4_engram.py` | `TF_DSV41_PREFETCH_AHEAD`. The package does not see the next chunk's tokens: `encode_epoch` gets them only with continuation epochs |
| Duplicate rows read once, rows < 4 KB apart merged, row cache | both | todo | `engram_io.zig`, loom-fun `ds41_engram_cache.loom`. Our columns are 2-, 3- and 4-grams, so a chunk holds few duplicates; measure the hit rate first |
| Row data and scales stored together (264 B, one read) | Mia | todo | needs her packed files (189 GB) or a repack |
| Expert GEMM tiles of 128 rows, buckets by row count | loom-fun | **done** `x3k/gen_moeq.py` (16 / 32 / 64 / 128) | skewed routing, synthetic weights, GEMMs of one layer: 65 -> ~49 ms at 1,536 tokens, 105 -> ~81 ms at 4,096. Tiles of 16 rows are bound by weight reads, tiles of 128 run at ~30 TFLOPS |
| Fused hyper-connection boundaries, WMMA router, WMMA indexer, f16 attention | loom-fun | **done** | `x3k/gen_ds4pf.py`, `gen_ds4idx.py`, `gen_ds4attn_pf2.py` |

Cost model of one chunk before these changes (real text, GPU): ~0.6-0.7 s fixed + 844 us a token; experts 436 ms + 359 us a token.
Largest kernels of one encoder layer at 4,096 tokens now (ms of ~205): expert GEMMs 73, dense GEMMs 55, hyper-connection boundaries 2 x 8
(bound by memory bandwidth: the residual is 4 streams of f32), attention 17, expert rotations 19.
Benchmarks: the GPU is shared and its clock follows the load, so compare under sustained load (`ITER=15 BENCH=1 x3k/test_layer.py`).

## Memory and 1M context

| Trick | Who | Us | Source / notes |
|---|---|---|---|
| KV in the model's own packed formats | official, loom-fun, Mia | **done** `x3k/gen_ds4kv.py` | **890 B a token** (was 6,144): the official model does quantize its cache, after norm and RoPE: compressed rows E2M1 x E4M3 scale per 16 (288 B), indexer keys E2M1 x E8M0 per 32 (68 B), window K E4M3 x E8M0 per 32 (528 B, also what the epoch itself attends to), indexer queries E2M1 x E8M0. Ratio-2 sources store 8 rows a page of 16 positions. One plane of 14,240 B pages. `DS4_KV=f16` at build time: the former program, byte for byte |
| Drafter cache as a 128-token window | Mia | **done** | 406 KB in each row slot (256 positions, so rejected drafts never reach the window) in place of 3,084 B a token; the paged token history (4 B) stays. A proposal at a fork position reads the reader slot: it runs before the target's fork copy |
| Indexer scratch bounded, scored in strips | Mia | **done** `x3k/gen_ds4idx.py` | was context x 4 B x chunk rows (17 GB at 1M with 4,096-token chunks, 268 MB at 16K). Now 151 MB over `%xr` / `%part` in prefill, at most 64 MiB in decode, both in the step's scratch |
| Scores of a row split over workgroups, WMMA in decode too | | **done** | one row, one index layer: 449 -> 36 us at 4K (ratio 2), 12.5 -> 0.32 ms (ratio 2) and 24.9 -> 0.70 ms (ratio 1) at 131K. There are 8 index layers a token. At 1M: 7.7 ms for layer 20 and 2.6 ms for each ratio-2 source, mostly the single-workgroup top-512 pick |
| Layers 24-36 rank only layer 20's 16K candidates | official, loom-fun | **done** `ds4_idx_cand` | we did not do it. 2,048 blocks of 8, the newest always in; no effect up to 16,384 tokens. 0.1 ms a layer at any context |
| Short contexts skip the ranking | Mia | partly | rows with at most 512 visible entries select all without scores; the query projection still runs |
| Positions past 262K | | **done** | `--context 1048576` lifts the kernels' bound (`KERNEL_CONTEXT`, set by `kit/build.py`); stores, pages and rotation tables checked at position 1,048,575 |
| Display memory for KV (spark-attic, 2 GB) | Mia | option | our 2 GiB VRAM carve-out is almost unused; `loom-serve --devices` takes named pools |
| Scratch shared between stages, 64 MiB weight slabs | | **done** | keep `--memory_bytes=121000000000`; a higher cap killed the desktop session |

## Tried, no gain (do not repeat)

- Prefill's grouped expert GEMM for small decode steps: 36 against 54 tok/s on four streams.
- HIP versions of the expert decode: u24 multiply, fewer instructions, other tile orders. Only wave64 helped, and it is in Loom now.
- Skipping unused dense rows at 4 rows or fewer: no change.
- Read-ahead depth (0, 3, 4, 6) and K splits (half, double) of the small-step expert kernel `gen_moes`: all slower or equal. It is balanced:
  layer 20, 16 tokens, 470 MiB of distinct experts, w1 / w3: 2,062 us; reads without unpacking 1,830, unpacking without reads 1,830, neither 924.
  It reads ~157 GB/s over all three matrices (dense kernels ~206), so at most ~20% of the expert time is left, and only if both sides get faster.

## Rules of work

- Read how both do it first, then change ours. Compare on the same prompts on both servers.
  The prefill rewrites since `93777d3` are not yet checked against the reference.

## Image input

`kit/vision/deepseek.py`, `x3k/gen_ds4vl.py`; on when the quant has `vision.safetensors` (`DS4_VISION=0` / `VISION=0`: the text programs, byte for byte).
Tested by kernel, by layer and by tower, not yet served.

- The official `bias_vl` of the drafter is never used: `DSparkBlock` routes drafts as text, and its prefill runs no experts. So the drafter has no image path.
- An image row of an epoch is a negative id, -(feature offset / 16): every program keeps its i32 [t] ids, and kind and feature place are in one word.
  Engram's history needs no mark either: a position behind an image row is stored as the pad, which is what any later n-gram would read there.
- The tail's stash also carries the rows' kinds (128 bytes in its header), because layers 20 .. 39 may route them an epoch later.
- A resize that equals Pillow to the bit needs F64 coefficients: the batch callback computes them in the VM, the device only adds integers.
- The tower amplifies rounding: one picture's error over the whole tower says little (0.008 .. 0.032 over 24 runs of one picture with 3e-4 noise on its input).
  `test_deepseek.py blocks` compares every block from its own input and tells rounding from a wrong kernel.
- Memory (computed): weights 0.97 GB, scratch at most 0.29 GB, 21 MB of rows per 1,024-row image; loaded by the first image, evicted under pressure.
  An unpinned language model can be evicted for it as well, so `start.sh` pins it.

## Memory lessons

- The server keeps one scratch block per queued program and per shape. Scratch that every program of a step needs lives in the residual
  allocation (`gen_ds4.scratch_place`), used again by the head and the drafter's catch-up.
- `/v1/status` -> server.resources.pools[0].memory splits weights, storage and workspace. A `--workspace_idle_ms` limit unloads the weights.
- `kit/build.py` no longer counts the Engram tables as weights for DS4, and an explicit `--context` stands (`--memory-gib` still sizes the pool).
- Computed for 4,096-token chunks, 4 rows (GB beside 116.5 of weights): packed KV 1.7 at 4K, 1.9 at 256K, 2.6 at 1M (KV 0.93); f16 1.8, 8.4, 28.6.
- Loom 0.3.0 compiled a scalar f16 multiply by a constant wrongly in `ds4_attn_pf_r*` (the scale came out near zero): the packed readers scale in f32.
- The server writes a row's reader / writer slot only into the target's page table, not into the draft table: state in the row slot needs the target's `%origins`.
- Temporary files go to `.local`: the system's temporary directory is in RAM on this machine, and 37 GB there froze it (2026-12-19, 05:20).

## A false index.assume is undefined behaviour

`NBW` promised expert word offsets below 2^29; the blobs of all 40 target layers hold 664 M words. One fresh start in five died with a GPU read in
front of a weight slab. `tools/check_assumes.py IN OUT` turns assumes on loaded values into `sanitizer.assert.value`; serve OUT with
`--device=amdgpu:?feedback` and the log names the line. 70,814 failed checks before, 0 after; 24 of 24 fresh starts clean.

Greedy replies with and without drafting can differ: at the word where one such pair split, noise of 1.5e-4 (the size of our kernels' error) in the
reference model itself changed its choice between seeds. `ds4/judge_replies.py` compares servers over whole replies instead.

## Repeatable prefill; next chunk's rows read ahead (2026-12-19)

- `x3mq_sort` hands an expert's rows out in a race. An expert split over two strips changed the order a token's slots were summed in, so
  prompts past ~2,500 tokens gave another greedy reply after every restart. An expert now stays in one strip; the test compares three runs.
- `continuation_epochs: 2` gives the host program the next chunk's tokens: its rows are read into the page cache early
  (`DS4_ENGRAM_AHEAD=0`: off). Cold real text: 7.4K +1-4%, 11.8K +1-3%, 13.8K +4%, 3.7K none. sparkDash: none, its filler repeats its n-grams.
- sparkDash now: prefill 1,332 / 1,345 / 1,321 / 1,282 at 4K / 8K / 16K / 32K; decode 29.9 (median of 8) / 41.4 / 51.0 / 61.8.
- No gain: 4,352-token chunks (1.6 GB more memory). 6,144 and 8,192 do not fit under 121 GB.
- Expert tiles skip a wave's second 16-row block when it is empty: 72.6 -> 69.7 ms a layer alone (4,096 tokens, twice); served, the gain is
  inside the noise. Four alternating fresh servers: 1,366-1,417 at 4K, 1,336-1,363 at 8K, 1,305-1,348 at 16K. Compare builds alternately.
- Real routing (4,096 tokens of code, of prose): ~160 of a layer's ~390 expert tiles hold 5 rows on average, 4% of the rows and 20% of the expert
  GEMM time. Experts with up to 4 tokens now use the decode loops (`gen_moeq.small`, 41-57 us an expert against 77), never the last tile of a
  split expert (its rows are a race, and the two kernels round differently). Partials are f16 (largest value on real text: 58). 66.6 -> 63.0 ms a
  layer; served +3.2% on real text (1.3 to 4.7), +1% on sparkDash's filler.
- No gain: reading a row's input once for w1 and w3; 128-column tiles for the 16-row class.
- No gain: 256-row expert tiles (74.8 against 72.5 ms); DSpark drafting with several streams, also with new step costs (x3 46 against 51).

## Loom 0.3.1.dev0 (main at 5989ff9ae, 2026-12-19) against 0.3.0

Same package, two fresh servers each, alternating. Not adopted.
- Better: with a full prefix cache a new shared system prompt of 12K tokens is reused up to 8,192 tokens, 0.3.0 stops at 4,096 (issues #3561, #3590).
  Decode +0.5 to 2%.
- Worse: prefill 1,274 against 1,390 tok/s at 4K, 1,326 against 1,372 at 8K, 1,335 against 1,353 at 16K, equal at 32K: about 0.25 s more a request.
- Wrong: the first picture question after a fresh start got a reply cut off after five words. Cause not known.
- Greedy replies differ from 0.3.0's on all five test prompts (each version repeats its own); not judged.

## Where a drafted round's time goes (two streams, served, 2026-12-20)

Forced widths (`DSP_COST`), tokens counted from the stream (the server's epoch counter also counts read-ahead hints):
| | ms a round | tok/s |
|---|---|---|
| no drafter (the default at two streams) | 48 | 41.6 |
| drafter on, no draft used | 70.6 | 28.3 |
| 5.3 rows, 43% of the drafts kept | 92 | 37.2 |
| 7.9 rows, 31% kept | 104 | 36.8 |

- Two streams lose on the fixed 22 ms, not on the width. About 6 ms of it are the dense reads: `Ctx.matvec` takes the 16-row kernel from 5 packet rows
  on, however few are live (per layer, 2 live: 4-row loops 528 us, 16-row kernel 673; 4 live: 587 against 673). The rest was not split up.
- One stream pays this too (packets of 8 rows, mostly 1 to 4 live): ~58-75 us a layer, 2.5 to 3 ms of a 48 to 72 ms round. A choice by live rows needs
  indirect grids for both kernels; an empty launch costs up to ~5 us, so the two should share one epilogue.
- **Done for the second point**: `%gnl` / `%gwl` give a step's weight reads to the 4-row loops or the 16-row kernel by its live rows, both with one epilogue.
  Same text, greedy, one stream: 26.4 -> 28.4, 31.0 -> 32.2, 44.6 -> 45.8 tok/s; 36 sampled texts: median 28.9 -> 30.1.
- Two streams after that: 68.9 ms at 2 rows, 87 at 4.3, 96 at 6.1, 104 at 7.9; with packets of 4 rows a stream (`--draft-depth 3`) 64.6, 83, 100.
  At best 39.5 tok/s against 41.5 without drafts. About 16 ms a round are left for the drafter; at zero it would be ~48 tok/s. Dropped.
- A mean over sampled texts misleads: one reply that repeated itself ran at 78 tok/s. Use medians, or the same greedy text.
- `ROUND_MS` from 5 rows on is older than the 16-row kernel.

## Narrower tiles for the largest and the 16-row expert class (2026-12-20)

128 columns a tile instead of 256, one layer, real routing: 65-128 rows 34.0 -> 31.9 ms, 5-16 rows 6.9 -> 6.7; 17-64 rows are fastest at 256.
128 x 64 and waves of 16 x 128: slower. Served: +1.0% on real text (0.5 to 1.3), replies identical to the wide tiles'. The largest class is bound by its
WMMAs: 34.1 ms, 14.2 without them, 32.2 without the hash multiply, 33.1 without the weight reads.

## Dense prefill partials in f16 (2026-12-20)

The big-tile GEMMs wrote f32 partials that the epilogue (or `ds4_q_fin`) read back: ~57,000 values a token and layer, 1.9 GB a layer at 4,096 tokens,
past the 32 MB cache. Now f16 (largest value on real text: 174, `compressor.wgate` of layer 14). Served, two fresh servers each, three passes after a warm-up:
1,369 -> 1,403 / 1,375 -> 1,397 / 1,356 -> 1,384 / 1,348 -> 1,373 tok/s at 4K / 8K / 16K / 32K; real text +1.4%. Compare builds after a warm-up pass: the
filler's Engram rows are cold after other prompts.

## Picture replies broke off: expert weights 0 / 0 (found and fixed 2026-12-20)

7 of 40 greedy replies to drawn pictures stopped right after "there", "There" or "here" and ran invisibly to max_tokens, since the first image build. At such
a word all 384 gate scores of layer 39 are far below 0 (largest -8; usually 2 to 13). The router kernels computed softplus as log(1 + exp(x)), which is 0 in f32 from about
-17 down; with all six picks there the top-p step divided 0 by 0, the last layer's output was NaN and the head chose an id outside the vocabulary.
- Fix: `gen_exl3.softplus` uses the series in exp(x) below -4 and never returns 0. Test: `router_low` in `x3k/test_ds4pf.py` (fails on the old code). After: 0 of 40.
- Text can meet it too: the checks found such a row in the middle of a text prompt, where it does no harm. No broken text reply seen.
- How it was found: `tools/check_assumes.py` (first false assume: a token id in the embedding), then a `sanitizer.assert.value` on |x| in `ds4_hc_pre` (only the
  last launch of a step failed: layer 39), then the reference model with image rows (`ds4/ref_model.py`, `image=`).
- The cut-off reply on Loom 0.3.1.dev0 was this bug, not Loom's.
- A picture check needs many free descriptions: 14 questions with known answers had missed it. `tools/image_check.py` now adds 40 random drawings.

## Hidden function calls in the trellis loops (2026-12-20)

`low.func.def` without `inline` stays a real function: the decode loops made 8 `s_swappc` calls a step for `x3_hash64` (107 instructions, 74 with `inline`). The
earlier finding "full-rate multiply in the prefill GEMMs: 20% slower" measured these calls. Look at the machine code of a hot loop before believing a timing:
`loom-compile k.loom --target=amdgpu:gfx1151 --output=k.elf`, `llvm-objdump-21 -d --mcpu=gfx1151` (it misreads `v_mul_lo_u32` with a literal).
- Decode experts (`gen_moes`, one layer): 815 -> 792 us at 4 tokens, 1,652 -> 1,630 at 8. Now the reads bind: 16 tokens w1 / w3 2,014 us, reads alone 1,833,
  unpacking alone 1,584 (was 1,830), neither 921.
- Prefill GEMMs with the full-rate multiply: experts of a layer 60.3 -> 58.4 ms, wq_b 2,491 -> 2,404 us, wo_b 2,101 -> 2,062, w1 675 -> 659.
- Raw read speed of the chip (512 MB, nothing else): 4 bytes a lane and load 209 GB/s, 8 bytes 215, 16 bytes 234 to 239.
- Served, both changes, two fresh servers each, replies identical: sparkDash prefill +1.2 to 1.4% (1,422 / 1,413 / 1,407 / 1,384 at 4K to 32K), real text +1.7 to 4.7%;
  decode x1 +1 to 2%, x2 unchanged, x3 51.1 -> 52.2, x4 61.9 -> 63.6.

## What a small step spends its time on (2026-12-20)

Profile of the served model, two streams (`--device_profiling_mode=dispatch-events`): dense reads 23.2 ms (347 launches), routed experts 17.5 (80), all other kernels
8.6 (1,795: hyper-connections 2.3, attention 1.5, router 1.4). An empty launch costs 0.66 us in line, 0.16 in `command.concurrent`: ~1 ms a step.
- **Done**: the shared expert beside the routed ones (`command.concurrent`, %ysh added after both): x2 41.5 -> 42.5, x3 52.3 -> 53.4, x4 63.4 -> 64.9 tok/s
  (with the experts' third read-ahead step), replies identical. Kernels of small steps that do not depend on each other are still in line elsewhere.
- **The trellis loops are compute-bound from about 4 rows on.** wq_b, weights from memory against weights in the 32 MB cache: 1 row 136 / 82 us, 2 rows 136 / 103,
  4 rows 147 / 148. So the memory limit (239 GB/s) is not the limit of a 4-row step: fewer instructions a weight are (36 for 8 weights and 4 a row).
- No gain: reading the next weights into the cache beside kernels that leave the memory idle (halo-box/strix-llama.cpp's idea; branch fetch-ahead): 1 to 3% slower in each of
  three places. The cache itself is fast (8 to 32 MB again and again: ~950 GB/s, 40 MB: 243).
- No gain expected: another order of the expert weights. Their access pattern alone (384-byte pieces) reads at 215 GB/s, row by row 220 to 240.

## Copies in read-ahead loops, and the prefill around the GEMMs (2026-12-20, evening)

- **Done**: `pipeline(2) unroll(2)` in the routed experts' small-step loops. Without unrolling, 16 to 27% of the loop's vector instructions were copies from one read-ahead
  step to the next, and a copy of a value still being loaded waits for it (`s_waitcnt vmcnt(0)` every step). Kernels 7% (1 row: 3%), served x2 42.4 -> 43.8, x3 53.4 -> 54.5,
  x4 64.9 -> 66.3 tok/s, replies identical. Dense loops: only wq_b and the wo_a slices gain (2 to 5%); short loops lose up to 20%.
- **Done**: 256 x 128 tiles for every matrix (wq_b 36.4 -> 40.6 TFLOPS), the eight wo_a slices side by side (32 workgroups each, 40 compute units), the expert classes of a
  stage side by side: prefill at 8K 1,359 -> 1,384 tok/s (medians of 12 prompts, two passes), replies identical.
- One scalar address a K stage in the GEMMs: 18% fewer vector instructions, 1.4 to 2% in isolation, nothing measurable served (kept).
- No gain: the dots of hc_*_fn in a kernel of their own that reads fn once for eight tokens. The boundary fell from 192 to 147 ms, the new kernel took 93, and replies change.
  The boundary is bound by reading and writing the streams, not by fn.
- Profile of a 5.2K prefill, 3.96 s of kernel time: dense GEMMs 35%, expert GEMMs 32%, attention 11%, hyper-connections 7%, the rest 15%. No idle time between kernels.
- One prefill run scatters by 2%. Compare builds alternating (A B A B), each with the median of 12 different prompts.

## Measured ceilings (2026-12-20, night)

- Prefill GEMM, 256 x 128, 1,024 rows (wq_b / wo_b): 40.7 / 42.6 TFLOPS; without the unpacking 45.6 / 48.7; without reading weights or inputs either 45.8 / 49.3.
  Peak 57. So with free weights, and every other kernel at zero time, this kernel design gives at most 86% of the peak.
- The largest expert class holds 76 to 81% of the routed rows, its tiles are 88 to 92% full and it does ~37 TFLOPS of useful work. 47 to 63% of the rows belong to experts
  with 192 rows or more: a 256-row class is worth perhaps 1 to 1.5% of the prefill (estimate, not built).
- Decode, two streams: 90% of the memory limit is a step of 34 ms. Dense reads at the raw read speed (19.7 ms) and experts at their unpack-only speed (13.4 ms)
  already take 33; the small kernels take 8.6 more today. All three together: ~42 ms, 48 tok/s, 74%.

## Small steps: independent launches side by side (2026-12-20, night)

- **Done**: the mixing weights (`ds4_hc_dots_c4` + `ds4_hc_sinkhorn_wc4`, 19.6 us, twice a layer) beside the attention and the experts: they are read only after them,
  and nothing in those blocks writes %x (checked over all 318 blocks of the program). +1 to 1.5%.
- **Done**: wq_a beside wkv and its norm / rope / fp8 (scratch on the experts' %mxr2 / %mp1). +0.4%.
- Release candidate against the fifth release, alternating, medians of 8 (decode) and 2 x 12 prompts (prefill): x1 30.3 -> 31.8, x2 41.5 -> 44.7, x3 52.3 -> 55.4,
  x4 63.7 -> 67.2 tok/s; prefill 8K 1,356 -> 1,377. 48 of 48 greedy replies identical (code, math, seven languages, prompts up to 60,000 characters),
  the fifth release against itself also 48 of 48.
- Left: attention of small steps fills 8 workgroups (2 rows x 4 head groups) of 40 compute units; a split over keys would change the sum order.
