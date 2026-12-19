# Tricks from Mia (TensorFold) and loom-fun, and where we stand

Working notes for DeepSeek-V4.1-Flash-1214 (DS4) on Strix Halo with Mia's EXL3 quant, in the order we learned things: later sections correct earlier
ones, and the README has the current numbers. Paths under `ref/` and `.local/` are local copies of the sources named here.
Goal: match or beat Mia's recipe for prefill (PP) and decode (TG), one and several streams, with 1M tokens of KV.

Sources
- **Mia / TensorFold**: `ref/tensorfold` (zig `zig/src/families/deepseek_v41`, CUDA `zig/kernels/cuda`). Live on one DGX Spark:
  One DGX Spark running it unchanged was the comparison machine; its `TF_*` environment lists the recipe's switches.
- **loom-fun**: `huggingface.co/loom-fun/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-loom`, sources in `.local/lf_ds4/program` (git-ignored; fetch
  again if missing). Same model in Loom on gfx1151 ("Gorgon Halo", 192 GB), other quant (GGUF IQ). Credits Gufo and Lucebox (MIT).
- **Official**: `ref/ds-inference/model.py`.

## Numbers (2026-12-19, commit 3dfc409)

Same prompts, same script (`tools/compare_servers.py`), greedy, thinking off, tok/s:

| | ours | Mia on a DGX Spark |
|---|---:|---:|
| Rome paragraph, x1 | 30.4 | 36.3 |
| CPU cache, x1 | 34.0 | 44.7 |
| Python CSV, x1 | 44.6 | 63.9 |
| count to forty, x1 | 59.4 | 97.2 |
| long texts, x1 | 27.5 | 35.5 |
| long texts, x2 total | 40.4 | 57.7 |
| long texts, x3 total | 48.8 | 66.4 |
| long texts, x4 total | 57.6 | 80.6 |

| repeat a 1,800-character file (`tools/compare_copying.py`) | 68 (cap 3: 53) | 153 |
| rename a function in it | 64 (cap 3: 52) | 126 |

Served results of the drafting work (b6acf1a, state fix after it): drafted and undrafted text equal on 10 prompts, a second turn and 4
streams. Cap 7 against 3: Rome 29.0 / 30.1, Python 41.7 / 44.0, copying 68 / 53. Drafting on 2 / 3 / 4 streams (`SPEC_OCC_MIN=5`): 36 / 37 / 41
against 40 / 49 / 58 without, so it stays off.

Her published 34 / 49 / 56.7 / 59.8 are from other prompts: do not compare against them.

Mia's PP on real text (`tools/compare_prefill.py`, cold): 960 at 1K, 1,260 at 2K, 1,370 at 3.5K, 1,630 at 9K, 1,700 at 18K. Her
published ~2,100 is not what this text gives. Ours with the same script, cold, 4,096-token chunks, drafter loaded,
117.9 GB: 680 at 1K, 890 at 2K (610 just past 2,048), 930 at 3.5K, 1,030 at 8-9K, 1,050 at 14K. Before the prefill work: 490 / 465 / 600.

loom-fun (its README): PP 1,147 at 2K, 1,330 at 8K, 1,427 at 33K, 1,437 at 66K; TG 20 plain, 28.8 drafted (temperature 1).
Ours PP, real text: 620-690 first read, ~740 with the Engram rows in the page cache (1,536-token chunks).

Mia's measured step table (from her server's `calib-zig-*.json`), ms by rows in the step: 1: 38.7, 2: 44.7, 3: 50.2, 4: 54.8, 5: 59.1, 8: 68.9,
16: 90.7; draft pass 5.65. In use: 2.30 drafts and 1.37 accepted a round (2.37 tokens a round) over 80K rounds.

## Decode

| Trick | Who | Us | Source / notes |
|---|---|---|---|
| Unpack an expert once for all rows that use it | both | **done** `x3k/gen_moes.py` | `exl3_grouped.cuh`; loom-fun `dspark/kernel/ds41_dspark_moe_vbucket.loom` |
| Number of drafts chosen each round from the confidence head and a cost table | both | **done** `ds4_dsp_conf`, `ds4_dsp_plan`; costs in `ROUND_MS` | `draft/depth.zig` bestK; loom-fun `ds41_dspark_evict_select_epoch`. By live rows over all streams; 1 .. 4 measured, 5 and up estimated. Re-measure `ROUND_MS` (`DSP_COST`) after every step-cost change |
| Per-position correction of the confidence (kept / predicted) | Mia | **done** `ds4_dsp_learn` | `draft/calib.zig` (decay .97, prior 2, factor 0.2 .. 3); kept on the device behind the draft cache, one table for all streams. Off: `DSP_CALIB=0` |
| Markov step over a shortlist | both | **done** (margin 20) | |
| Dense kernels take 8 rows a weight read, only live rows | loom-fun | **done** `_b8`, `_lv`; row loops of 1, 2, 4, 6, 8; verify and drafter heads too | dense reads already run at ~206 of 240 GB/s up to 4 rows. Dense reads of a step, standalone (`x3k/bench_step.py`): 38 ms at 1 row, 43 at 4, 50 at 6 (61 before the 6-row loop), 61 at 8. An 8-row step with <= 4 live rows still costs 2-4 ms more than a 4-row step |
| **Copy drafting** (longest suffix match in the history) | both | **done** `x3k/gen_dspcopy.py` | match 4 .. 63 over the row's whole history, ties to the newest; her bands, priors and decays; up to 7 drafts (the server's packet holds 8 rows; hers go to 16). Needs `--draft-depth 7` to pay: depth 3 also caps copies at 3. Off: `DSP_COPY_MIN=64` |
| **Wide steps**: 5 to 16 rows cheap, so depth 5 and long copies pay | Mia | **done** for the dense layers `x3k/gen_x3mm16.py`, open for the experts | estimated round: 72 ms at 4 rows, 94 at 6, 119 at 8 (hers 55 / 62 / 69 without the draft pass): our 8-row loops are compute-bound. DSpark stays at 3 drafts (`DSP_DEPTH`) |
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
| KV in the model's own packed formats (Mia: 1,790 B a token) | official, loom-fun, Mia | **done** `x3k/gen_ds4kv.py` | **890 B a token** (was 6,144): the official model does quantize its cache, after norm and RoPE: compressed rows E2M1 x E4M3 scale per 16 (288 B), indexer keys E2M1 x E8M0 per 32 (68 B), window K E4M3 x E8M0 per 32 (528 B, also what the epoch itself attends to), indexer queries E2M1 x E8M0. Ratio-2 sources store 8 rows a page of 16 positions. One plane of 14,240 B pages. `DS4_KV=f16` at build time: the former program, byte for byte |
| Drafter cache as a 128-token window | Mia | **done** | 406 KB in each row slot (256 positions, so rejected drafts never reach the window) in place of 3,084 B a token; the paged token history (4 B) stays. A proposal at a fork position reads the reader slot: it runs before the target's fork copy |
| Indexer scratch bounded, scored in strips | Mia | **done** `x3k/gen_ds4idx.py` | was context x 4 B x chunk rows (17 GB at 1M with 4,096-token chunks, 268 MB at 16K). Now 151 MB over `%xr` / `%part` in prefill, at most 64 MiB in decode, both in the step's scratch |
| Scores of a row split over workgroups, WMMA in decode too | | **done** | one row, one index layer: 449 -> 36 us at 4K (ratio 2), 12.5 -> 0.32 ms (ratio 2) and 24.9 -> 0.70 ms (ratio 1) at 131K. There are 8 index layers a token. At 1M: 7.7 ms for layer 20 and 2.6 ms for each ratio-2 source, mostly the single-workgroup top-512 pick |
| Layers 24-36 rank only layer 20's 16K candidates | official, loom-fun | **done** `ds4_idx_cand` | we did not do it. 2,048 blocks of 8, the newest always in; no effect up to 16,384 tokens. 0.1 ms a layer at any context |
| Short contexts skip the ranking | Mia | partly | rows with at most 512 visible entries select all without scores; the query projection still runs |
| Positions past 262K | | **done** | `--context 1048576` lifts the kernels' bound (`KERNEL_CONTEXT`, set by `kit/build.py`); stores, pages and rotation tables checked at position 1,048,575 |
| Display memory for KV (spark-attic, 2 GB) | Mia | option | our 2 GiB VRAM carve-out is almost unused; `loom-serve --devices` takes named pools |
| Scratch shared between stages, 64 MiB weight slabs | | **done** | keep `--memory_bytes=121000000000`; a higher cap killed the desktop session |

## Tried, no gain (do not repeat)

- Full-rate hash multiply in the wave32 prefill GEMMs: 20% slower (kept in wave64 decode: +1-2%).
- Prefill's grouped expert GEMM for small decode steps: 36 against 54 tok/s on four streams.
- HIP versions of the expert decode: u24 multiply, fewer instructions, other tile orders. Only wave64 helped, and it is in Loom now.
- Skipping unused dense rows at 4 rows or fewer: no change.

## Rules of work

- Read how both do it first, then change ours. Compare on the same prompts on both servers.
  The prefill rewrites since `93777d3` are not yet checked against the reference.
- Credit TensorFold / Mia, loom-fun, Gufo, Lucebox, exllamav3 and DeepSeek in the recipe.

## Memory lessons

- The server keeps one scratch block per queued program and per shape. Scratch that every program of a step needs lives in the residual
  allocation (`gen_ds4.scratch_place`), used again by the head and the drafter's catch-up.
- `/v1/status` -> server.resources.pools[0].memory splits weights, storage and workspace. A `--workspace_idle_ms` limit unloads the weights.
- `kit/build.py` no longer counts the Engram tables as weights for DS4, and an explicit `--context` stands (`--memory-gib` still sizes the pool).
- Computed for 4,096-token chunks, 4 rows (GB beside 116.5 of weights): packed KV 1.7 at 4K, 1.9 at 256K, 2.6 at 1M (KV 0.93); f16 1.8, 8.4, 28.6.
- Loom 0.3.0 compiled a scalar f16 multiply by a constant wrongly in `ds4_attn_pf_r*` (the scale came out near zero): the packed readers scale in f32.
- The server writes a row's reader / writer slot only into the target's page table, not into the draft table: state in the row slot needs the target's `%origins`.
- Temporary files go to `.local`: the system's temporary directory is in RAM on this machine, and 37 GB there froze it (2026-12-19, 05:20).

## Scoreboard: sparkDash (Mia's own benchmark), 2026-12-19

`tools/sparkdash/run.mjs`: prose, temperature 1, top_k 20, thinking on, 400 tokens, total tok/s, median of 3; prefill on word filler.

| | Mia published | Mia, measured here | ours (packed KV, 1M context, depth 7) |
|---|---:|---:|---:|
| prefill 4K / 8K | 2,058 / 2,145 | 2,046 / 2,090 | 1,292 / 1,261 |
| prefill 16K / 32K | 2,140 / 2,118 | not run (her memory guard) | 1,318 / 1,245 |
| decode x1 / x2 / x3 / x4 | 34.0 / 49.0 / 56.7 / 59.8 | 32.6 / 48.0 / 55.3 / 60.5 | 35.2 / 41.5 / 51.1 / 62.2 |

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
- No gain: 256-row expert tiles (74.8 against 72.5 ms); DSpark drafting with several streams, also with new step costs (x3 46 against 51).
