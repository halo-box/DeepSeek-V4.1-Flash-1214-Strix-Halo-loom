# Kit speculative-decoding contract, for a DS4-owned "DSpark" drafter in kit/gen_ds4.py

Paths relative to `kit/` unless noted. Line numbers are from the current copy. Companion of `docs/KIT_ARCH_CONTRACT.md`.
KB background: `~/loom-ref/loom-skills/skills/loom-kb/topic/speculative.md` ("How a step runs", "Recurrent layers other than
gated delta-net").

## 0. Summary of findings

1. The serving ABI (stage tables, control `@epoch`, storage allocations, results/committed packets) is selected by
   `DRAFT["kind"]`. The `"dflash"` ABI fits DSpark exactly: no carry, a K/V draft cache on the pool's pages, per-token
   features in the `residual` allocation, propose = `execute_4`, warm = `execute_5`.
2. Recommended: keep `DRAFT["kind"] == "dflash"` (control/storage/prepare/kb/tune/proposal_counts stay unchanged) and add
   one flag, `DRAFT["arch"] = True`. The flag sends program and kernel generation to `gen_ds4` instead of `gen_dflash`.
   That flag needs about 12 small edits (section 1.3). A new kind name instead needs about 25 edits (section 1.4).
3. DS4 cannot use the generic feature capture: `g_dfl_tap` copies `%x[t][H]`, but DS4 has `%x[t][4][H]`. DS4 also emits
   no `// ---- layer N` markers, and the DFlash path renames `%residual` to `%features`, which breaks DS4's Engram reads.
   DS4 must keep `%residual` and write its own taps.
4. `kit/ds4_engram.py` conflicts with the drafted controller in 5 places (section 6.3). Most important: its stage
   slots 128+i / 256 / 257 overwrite the verify/warm stage tables at byte 640..1160. It also cannot find its storage and
   control anchors after `build_draft`, and it never reads Engram rows in the drafted `@epoch`. Rewrite it with
   `ple_stream.py` as the model (that module already targets the drafted controller).
5. DS4 per-row state in verify epochs: the 128-slot window ring, the compressor pending pair and the Engram history are
   written for rejected drafts unless you handle them (section 4.4).

---

## 1. Draft kind selection and wiring (build.py, gen_llm.py, gen_draft.py, build_draft.py)

### 1.1 build.py flow
- CLI: `--drafter` (55), `--draft {auto,mtp,dflash,ngram,assist,none}` (56-59), `--draft-depth` (60). `SPEC=off` -> none (96-97).
- `a.drafter = a.drafter or cfg["drafter"]["gguf"]` (98). `auto` -> `cfg["drafter"]["kind"]`, else mtp, else dflash if a drafter, else assist (99-101).
- `--draft dflash` requires a drafter file (104-105). Depth = `--draft-depth` or tuned depth or 3, clamped to 1..7 (106-108):
  `DRAFT = {"kind": a.draft, "depth": max(1, min(7, _depth))}`.
- `kb_choices.apply(cfg, DRAFT["kind"], ...)` (118): choices are resolved per draft kind.
- dflash (127-137): `gen_dflash.config(a.drafter)` (asserts GGUF arch `dflash`, `draft/gen_dflash.py:32-60`) ->
  `DRAFT.update(gguf, layers, kv_heads, head_dim, taps=len(target_layers), block_size)`. An untuned depth becomes `min(3, block_size-1)`.
- Pool bytes per position (160-161): `+= kv_heads*head_dim*2*2*layers` (K and V planes per draft layer, F16).
- Weight bytes (207-208): `+= getsize(DRAFT["gguf"])`.
- DS4 recurrent slot: `recurrent_bytes = gen_ds4.SLOT_BYTES` (215-217). `LLM_RING_OFFSET = ring_offset(recurrent_bytes)` (226, 276).
- gen_llm runs with `LLM_DRAFT=json.dumps(DRAFT)` (275-278). gen_llm writes `draft_weights.loom` / `head_weights.loom`
  when it prepares weights at load time. build.py moves them into the package and sets `DRAFT["policy"]` / `DRAFT["head_policy"]` (286-297).
- Template patches (1041-1043): `build_draft.patch_prepare / patch_storage / patch_control`.
- Card (1171-1174): `card_execution` writes `execution.draft_depth`. `card_drafter` adds the `"draft"` parameter scope
  (a symlink to `DRAFT["gguf"]`, format **"gguf"** hard-coded, `draft/build_draft.py:859-875`).
- `proposal_counts.apply` (1218-1219, `DRAFT_KINDS = ("assist","dflash","mtp")`, `draft/proposal_counts.py:30`).
- Then `ds4_engram.py` patches the finished package (1332-1333). **It runs after all draft patches** (section 6.3).

### 1.2 Every switch on the kind (`"dflash"` explicitly, or the dflash fall-through)
| File:line | What it does for dflash |
|---|---|
| build.py:56 | choices list |
| build.py:99-101, 104-107 | auto pick, require drafter file, tuned depth |
| build.py:127-137 | `gen_dflash.config` -> DRAFT geometry |
| build.py:160-161 | pool bytes of the draft K/V |
| build.py:207-208 | `weights_bytes += getsize(DRAFT["gguf"])` (`dflash`, `assist`) |
| gen_llm.py:36 | `single_form(kind)` (mtp only; harmless) |
| gen_llm.py:7707-7710 | `LAST_OUT` with dflash re-reads `gen_dflash.config` (only with env LAST_OUT=1) |
| gen_llm.py:7938 | `hf_rename` keeps names on drafter roots `%w_enc %w_ctx %w_draft` |
| gen_llm.py:8351 | PROPOSE_HEAD_ROWS copy for `mtp`/`dflash` (only with env PROPOSE_HEAD_ROWS>0) |
| gen_llm.py:8376-8399 | dflash facts: `gen_dflash.config`, `DPREP`, Q4_0 proposal head (`head_weights.loom`), `gfacts.update(dflash=..., dflash_taps=...)` |
| gen_llm.py:8431-8432 | `spec.append(gen_dflash.programs(gfacts))` |
| gen_llm.py:8463-8464 | `spec_kernels += gen_dflash.kernels(gfacts) + prep_weights.library(...)` |
| gen_llm.py:8512 | phead rewrite of `@llm_<kind>_propose` (only with a "phead") |
| draft/gen_draft.py:34-35 | `enabled()`: kind in (mtp, dflash, ngram, assist) |
| draft/gen_draft.py:1155-1158 | `first_binding()` -> `"%features"` for dflash |
| draft/gen_draft.py:1161-1172, 1191-1197 | `_with_taps` + signature rename `%residual` -> `%features` in `@llm_advance` |
| draft/build_draft.py:75-101 | `root_sources`: dflash is the fall-through (`["model"]+head+["draft","draft"]`, warm `["draft","draft"]`) |
| draft/build_draft.py:161-164 | warm/propose root names; `block = block_size if kind == "dflash" else 1` |
| draft/build_draft.py:301 | kind word: `dict(mtp=1, dflash=2, ngram=3, assist=4)` |
| draft/build_draft.py:326-327 | storage: `pos_bytes = kv_heads*head_dim*2, planes = 2*layers, rows_per_token = taps, carry 0` |
| draft/build_draft.py:565, 814, 841 | `dflash = kind in ("dflash","ngram")`: propose `execute_4`, warm `execute_5` |
| draft/build_draft.py:862 | `card_drafter` adds the "draft" scope for dflash/assist |
| draft/proposal_counts.py:30 | SDK 0.3 proposal counts for dflash |
| draft/tune.py:285-317, 397-400 | tune searches dflash depths and calls `gen_dflash.config(cfg["drafter"]["gguf"])` |
| kb_choices.py:59-70 | resolves facets with `draft_kind` |

### 1.3 Recommended minimal integration: kind stays `"dflash"`, plus `DRAFT["arch"] = True`
The ABI of the dflash path is exactly what DSpark needs. Change only *who generates* the programs:
1. build.py:127-137: `if cfg["arch"] == "ds4": _d = gen_ds4.draft_config(a.drafter)`. It returns `layers, kv_heads,
   head_dim, target_layers, block_size` plus `arch=True`, `pos_bytes=1024`, `planes=3` (section 5).
   Set `DRAFT.update(..., arch=True)`. Keep depth <= `block_size` when the anchor row also proposes (section 7).
2. build.py:104 and 207-208: allow a drafter that is not a GGUF (or put DSpark into the model scope, step 9).
3. build.py:160-161 and build_draft.py:326: use `DRAFT.get("pos_bytes")` / `DRAFT.get("planes")` when present
   (one K=V latent plane per draft layer instead of K+V).
4. gen_draft.py:1155-1158: `first_binding()` returns `"%residual"` when `DRAFT.get("arch")`.
   gen_draft.py:1191-1197: `advance_program` returns the program unchanged (after `_defer_flush`) when `DRAFT.get("arch")`.
   Taps are the arch's job. `verify_program` (1276-1281) then keeps `%residual` through `fb`.
5. gen_llm.py:8376: the dflash fact block runs only `if not gen_draft.DRAFT.get("arch")`. Otherwise
   `gfacts.update(gen_nemochonk.draft_facts(CFG, gfacts))` (gen_ds4 is imported as `gen_nemochonk`, gen_llm.py:176-180).
6. gen_llm.py:8431: `spec.append(gen_nemochonk.draft_programs(gfacts) if DRAFT.get("arch") else gen_dflash.programs(gfacts))`.
7. gen_llm.py:8463: `spec_kernels += gen_nemochonk.draft_kernels(gfacts)` for arch drafters.
8. The taps and the verify-safe state handling go in `gen_ds4.program_parts` (sections 3 and 4). It reads `gl.gen_draft.DRAFT`.
9. Parameter roots: if the DSpark weights are in the model's safetensors set, make `root_sources` (build_draft.py:75)
   return `["model"]*4, ["model"]*2` for `draft.get("arch")` and skip `card_drafter`. Otherwise fix `card_drafter`'s
   `"format": "gguf"` (build_draft.py:873). **The root count and order of your launch signatures must match `root_sources`**
   (section 2).

### 1.4 Alternative: a new kind `"dspark"`
Every row of 1.2 needs a branch. In addition: `warm_root/propose_root` dicts (build_draft.py:161-163), `block` (164), kind word
(301, pick 5), `dflash = ... in ("dflash","ngram","dspark")` (565), `DRAFT_KINDS`, `gen_draft.enabled()`, tune.py pin/search,
and `kb_choices`/loom-kb registry entries for draft facets. That is more churn for no ABI gain. Not recommended.

---

## 2. Command programs a drafter provides

The control program binds stages by position: first the parameter roots (`@parameter(stage, i, ...)`, in `root_sources` order),
then the runner buffers in `execute_N` order. Names are free; **position and count are the contract**.

### 2.1 `@llm_dflash_warm` (catch-up), gen_dflash.py:1739
```
command.def public @llm_dflash_warm() launch(%w_enc: buffer, %w_ctx: buffer, %features: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer)
```
- Roots: `wsrc = ["draft","draft"]` (build_draft.py:100-101), or what your `root_sources` returns.
- Buffers come from `@epoch` (build_draft.py:841):
  `execute_5(%wstage, %residual, %accepted, %draft_origins, %draft_cache, %tokens)`
  - `%features` = the residual allocation (allocation 0). The taps the target stage wrote this epoch are in it.
  - `%metadata` = `%committed` after a verify epoch, else the epoch's `%metadata` (build_draft.py:834-839).
  - `%origins` = the draft page table (a copy of the target's row records + page maps, build_draft.py:393-396).
  - `%arena` = the draft cache (allocation 9).
  - `%tokens` = the epoch's packed input ids.
- Config: `llm.tokens` (the shape's token count: the same `%t` as the target stage of this epoch), `llm.spans`,
  `llm.context`, `llm.pool` (prepare, build_draft.py:283-287). There is no width.
- Computes: for each live token of the packet (`g_token_info` over `%metadata`; tokens past the committed length are
  padding), the drafter context at that token's position. DFlash does `fc(features) -> enc.output_norm -> attn_k/attn_v ->
  k_norm/RoPE -> g_dfl_kv_store`. DSpark: `fc(3x5120 features) -> norm -> per draft layer one 512 latent K=V` stored at the
  position's page slot.
- When: once per epoch, after the target stage (advance **or** verify, prefill chunks included), if drafting is on
  (`kind != 0`) and not `WARM_SKIP` (build_draft.py:831-846). Stage per packing shape `i`: `WARM_TABLE + 4*i`.

### 2.2 `@llm_dflash_propose`, gen_dflash.py:1780
```
command.def public @llm_dflash_propose() launch(%w_embed: buffer, [%w_head: buffer,] %w_draft: buffer, %w_ctx: buffer[, %w_phead: buffer], %epoch: buffer, %target_tokens: buffer, %origins: buffer, %arena: buffer)
```
- Roots: `["model", ("model" if untied head), "draft", "draft"]`, or `["model","draft","draft","phead"]` with a Q4_0
  proposal head (build_draft.py:97-101). The DS4 cfg has `tied_embeddings: False`, so there are 4 roots
  `%w_embed %w_head %w_draft %w_ctx` unless you change `root_sources`.
- Buffers (build_draft.py:814): `execute_4(%pstage, %metadata, %tokens, %draft_origins, %draft_cache)`.
  - `%epoch` = the encoded epoch metadata (16-byte header + 9-i32 records, cursor in word 4, flags word 6; PROPOSE = bit 1).
  - `%target_tokens` = the verifier's packed input ids. The anchor is at `cursor`, the drafts go to `cursor+1+j`.
- Config (build_draft.py:256-266): `llm.tokens = cap * min(block_size, width)`, `llm.spans = cap` (cap = 2^level),
  `llm.width = depth+1`, `llm.epoch_spans = span_capacity`, `llm.epoch_tokens = maximum`, `llm.context`, `llm.pool`.
  Declare `config.decl @llm.epoch_spans / @llm.epoch_tokens` once (gen_dflash.py:1903-1905). `@llm.width` is declared by
  `verify_program` (gen_draft.py:1421).
- Computes (gen_dflash.py:1780-1902): `g_dfl_prepare` turns PROPOSE spans into blocks (record: `length=min(BS,width)`,
  temperature 0, cursor `b*BS`, flags 1; ids `[anchor, mask...]`; head rows `rows_meta` of `depth` records per block, record j
  has length `j+1+first_row`). Then `g_token_info`, the draft layers, the head over `row_cap = spans*depth` rows, and the
  selection (`g_head_select`, or DSpark `g_dsp_markov`+`g_dsp_pick` x depth). Last, `g_dfl_publish` writes
  `proposals[b*depth+j]` to `%target_tokens[slot+1+j]`.
  **The only output that matters is the tokens written into `%target_tokens`.**
- When: before the target stage, `scf.if %proposes` (and not gated). Stage = `propose_first + min(level(span_count), levels-1)`,
  one stage per power-of-two cohort (build_draft.py:240-270, 806-815).

### 2.3 Programs the trunk provides (gen_draft, from the arch's advance text)
- `@llm_advance` (gen_draft.py:1191): ordinary epochs.
  `launch(%weights, %residual, %metadata, %origins, %arena, %tokens, %outputs)`, `execute_6` (build_draft.py:827).
- `@llm_verify` (gen_draft.py:1276-1423): `launch(%weights, %residual, %metadata, %origins, %arena, %tokens, %committed, %results)`,
  `execute_7(%vstage, %residual, %metadata, %origins, %state, %tokens, %committed, %results)` (build_draft.py:819). Config adds
  `llm.width` (2..8) and `llm.gated` (0/1). Section 4 has the details.

### 2.4 Stage creation (prepare, build_draft.py:113-311)
- Per packing shape i (`count` shapes, tokens/spans from `%shapes`): verify stage `@stage(verify_root, i)` -> `VERIFY_TABLE+4i`
  (640), warm stage `@stage(warm_root, i)` -> `WARM_TABLE+4i` (1152). Gated verify stage (tag 256+i) for (s tokens, s spans)
  shapes -> `GATE_TABLE+4s` (1700), packed `(idx+1) | stage<<8`.
- Propose stages, tags 0..levels-1, created back to back. The first id goes to `[1664]`, levels to `[1668]`, kind to `[1672]`.
  `levels = min(ceil(log2(span_capacity))+1, bitlen(8192//block))`.

---

## 3. Target features (`%features` = the residual allocation)

- DFlash capture: `_with_taps` (gen_draft.py:1161-1172) inserts
  `kernel.launch @g_dfl_tap[%t](%t, %tap_slot_k, %x, %features)` before the `// ---- layer {i+1}` marker. If that marker is
  missing, it inserts before the head. Taps: `dflash_taps = [t-1 for t in target_layers]` (gen_llm.py:8397; `tap_layers`,
  gen_dflash.py:63-65), so a tap is the residual stream at the **input** of layer `target_layers[k]`.
- Layout (`g_dfl_tap`, gen_dflash.py:490-515): `features[t][NT][H] f32` from byte 0. It copies `x[t][H]` (32-value groups, HG = H/32).
- Size: storage `hidden_row = 4*H*taps` per token, residual allocation = `max(maximum*hidden_row, span_capacity*4)`
  (build_draft.py:333-339, 405-406).
- Both `@llm_advance` and `@llm_verify` contain the taps: verify is a text transform of the advance body.
- **Why DS4 cannot use it:** (a) `gen_ds4.layer_text` emits no `// ---- layer N` markers, so all taps would land before the
  head. (b) DS4 `%x` is `[t][4][5120]`, so `g_dfl_tap` would read stream 0 of mixed tokens. (c) `advance_program` renames
  `%residual` to `%features`, but DS4 layers 1/14 read Engram rows from `%residual` (`ds4_engram_emb(%residual, ...)`,
  gen_ds4.py:89), and `ds4_engram.py` stages rows at residual bytes `[0, t*ROW)`, ROW = 12672 (x3k/gen_engram.py:4-5, 23-26).
- **DS4 does it itself** (with `DRAFT["arch"]`, section 1.3 step 4):
  - In `program_parts.layer_text(i)`, at the very start, for `i in (37, 38, 39)` (slot k = 0,1,2):
    `kernel.launch @ds4_feat_tap[%t](%x, %residual, %t, %fslot_k) : [index](buffer, buffer, index, index)`.
    It writes `mean_s x[t][s][:]` to `residual[FB + (t*3 + k)*5120*4]`, where `FB = align256(%t * 12672)`
    (the Engram staging is `[0, t*ROW)`). Warm runs with the same `llm.tokens` as the target stage, so it can compute the same FB.
  - Storage: `DRAFT["taps"]=3` gives `hidden_row = 61440 B` per token. Section 6.3 adds `maximum*ROW + 4096`.
  - Optional: store the features as f16 (30720 B per token). Only your warm reads them.

---

## 4. Verify path

### 4.1 What the device does (gen_draft.py:1276-1423, kernels 45-385)
- Packing: `encode_epoch` (build_draft.py:602-731) moves each span to packed cursors. A speculative span reserves
  `length = depth+1` slots (the anchor from the host, then zeroed placeholders that propose fills). Device record word 4 =
  cursor, flags |= 4 (speculative) | credit<<8. Gated epochs (occupancy >= `SPEC_OCC_MIN`=2 streams, or `SPEC_CTX_MAX`) verify
  anchors only (length 1, no spec bit).
- Trunk over all `%t` tokens. Then the head over **every** row: `g_spec_rows` (gen_draft.py:56) expands spans into
  `rows = min(spans*width, t)` synthetic records. Record j of a spec span = (cursor, position, length j+1), so the head reads
  token `cursor+j` and samples with the counter of position `pos+j+1`. A known span gives one record (its last token).
- Tail (gen_draft.py:1361-1385): `%head = command.parameter %weights, "output.weight"`, `g_head_mv`/`g_head_mv_t4` over
  `%rows_meta` -> `%vpartials`/`%vlogits`, `g_head_select` -> `%predictions`, then
  `g_spec_accept(%spans, %rows, %t, %metadata, %tokens, %predictions, %results, %committed, %replay)`.
- `g_spec_accept` (gen_draft.py:176-330): per spec span it emits predictions while each one equals the next draft, and stops
  at EOS or the output credit. `consumed == output_count == n`.
  - `%results`: per span `{consumed, outputs, token[8]}`.
  - `%committed`: every span, `length = consumed`, flags = bit 0 only. Warm reads it.
  - `%replay`: spec spans only, `length = consumed`, flags 0, **original cursors**.
- Control: `@feedback(1, %results, 0, spans*40)`. `publish_epoch` (build_draft.py:733-783) publishes consumed/known/outputs.

### 4.2 What gen_ds4 must support
- Keep the standard head text in the trunk (`%head = command.parameter %weights, "output.weight"` + the `g_head_mv` pair).
  `_split_head` (gen_draft.py:1127) cuts there. `head_rewrite` (gen_ds4.py:348-390, called at gen_llm.py:8919-8920 on the whole
  text) then also rewrites the verify tail, because its regexes match `g_head_mv[%rows](%rows, %t, %rows_meta, %h, %head,
  %vpartials, %vlogits)`. `g_nc_head_gather` uses `%rows_meta` (cursor+length-1), so gathering every row already works.
  Logits stride `CHUNKS*128 = 129280 = V`.
- `%h` = the final normed hidden for **all** t (the last layer's `ds4_hc_pre(..., norm.weight, %h)`, gen_ds4.py:148) and the
  `%h = buffer.alloca ... %x_size` line (asserted at gen_draft.py:1192).
- Arbitrary span layouts (t = spans*(depth+1) plus other rows' prefill). The DS4 kernels already handle any layout.
- `SPEC_EXACT` defaults to 1 for NC/ds4 (gen_llm.py:8444), so `small_gemm` does not rewrite DS4 programs.

### 4.3 Rollback
- Paged K/V and compressed/indexer planes past the accepted frontier F are unreachable. The next span from F rewrites each
  position before any query reads it: a query at p reads plane entries `j < (p+1)/ratio`, written earlier in the same launch
  order. Nothing to do.
- Per-row slot state is **not** paged. It must not publish for rejected drafts.

### 4.4 DS4 per-row state (slot: ring at RINGOFF, pending at PENDOFF, Engram history at HISTOFF; gen_ds4.py:30-35)
| State | Writer | Problem in verify | Fix |
|---|---|---|---|
| Window ring 40 x 128 x 1 KiB | `ds4_ring_store` (x3k/gen_ds4attn.py:336-367): positions `>= end-128` -> slot `pos % 128` | A rejected `P+k` overwrites slot `(P+k)%128`, which holds `P+k-128`. That position is still inside the next window. | **A**: ring of 256 slots (`% 256` in ring_store, `ds4_attn_r*`, `ds4_attn_pf_r*`; SLOT_BYTES grows by 5 MiB). A rejected write then hits `P+k-256` (outside every window) and is rewritten before it is read. This is the same argument as the penalty ring, gen_llm.py:4979-4982. **B**: replay hook (below) with buffers `[("%kv",512)]` and ring_store skipping flag-4 spans. |
| Compressor pending pair (ratio-2 sources 2/8/14) | `ds4_comp_r2` stashes kv/score when a span ends on an even position (gen_ds4attn.py:370-460) | The verify span ends at `P+depth`, not at F | **A**: stash every even position into an 8-entry ring `(pos/2)%8`. Read entry `(pos-1)/2` (spans are <= 8 tokens). **B**: replay `[("%kraw",512),("%sraw",512)]`, ordinals 0..2 -> `%pendoff2/8/14`, with the stash skipped for flag-4 spans. |
| Engram history (3 ids before the next span) | `ds4_engram_hist[%spans]` in the embed text (gen_ds4.py:212, x3k/gen_engram.py:216-262) | Uses `end = s0+len` of the speculative span | Replay hook with **no buffers** (like PLE n-gram, gen_llm.py:8303-8308): `{"name":"ds4hist","match":"  kernel.launch @ds4_engram_hist[%spans]","buffers":[],"replay":lambda k: <same launch with %replay as metadata>}`, plus a flag-4 skip in the kernel. Or derive the ids from the penalty token ring (`LLM_RING_OFFSET`, already safe for drafts). |
| Fork copy | `ds4_fork_copy` | none (spec spans never start at a fork) | keep any new ring inside `SLOT_BYTES` |

**Replay hook** (gen_draft.py:1331-1357, 1411-1417): append to `gl.MODEL_PARTS["replay"]` inside `program_parts`, before
gen_llm builds `gfacts` (8343):
`{"name", "match": line prefix of the launch, "buffers": [(ssa, f32 width)], "replay": f(k) -> text}`.
- Before every matching launch, `g_spec_save_w{W}[%t](%t, k, buf, %rc_<name>_<bi>)` captures `t x W` f32 into slot k, under
  `scf.if %not_gated`.
- After `g_spec_accept`: `g_spec_load_w{W}` restores into the same SSA, then `replay(k)` runs. All of it is inside
  `scf.if %not_gated`.
- `k`: the `%layer_N` operand if the line has one, else the hit's ordinal. DS4 writes `%layer{L}` (no underscore), so k is the ordinal.
- **Your replay text must rebuild `%info` from the replay packet**:
  `kernel.launch @g_token_info[%t](%t, %spans, %replay, %info)`. The GDN path does this (gen_draft.py:1392). The generic
  path does not. Pass `%replay` where the kernel reads `%metadata`.
- Kernels `g_spec_save_w/g_spec_load_w` are generated for each distinct width (gen_draft.py:376-377, 652-685).
- Capture memory: `t * W * 4 * hits`. The ring (40 x 512) costs 80 KiB per verify token, which is why Option A is preferred.
- The commit kernels must skip spans with flag bit 4 **only when drafting**. In non-drafted builds bit 4 is never set, so an
  unconditional check is also fine.

---

## 5. Draft K/V storage

- Allocation 9 = `pool * pos_bytes * planes` (build_draft.py:359-372). The second cache region record is at geometry+104:
  `[alloc 9, offset 0, planes, plane_bytes = pool*pos_bytes, block_bytes = 16*pos_bytes]` (build_draft.py:381-392).
  geometry grows 104 -> 144 bytes (376-378).
- Draft page table (`%draft_origins`, allocation 10 size) = a copy of the target's origins (build_draft.py:393-396): same
  per-row `view<5xi64>` records `[reader, writer, 0, fork, map offset]` and the same page maps. loom-serve keeps both in step,
  so prefix reuse, forks and checkpoints cover the draft cache.
  Correction: only the page maps are kept in step. The slot records (`[reader, writer, 0, fork]`) are uploaded to the target's table alone
  (hrx-loom `loom_serve_text_publish_state_bindings`), so a drafter with per-row state gets the target's origins and state: `DRAFT["slot_window"]`
  adds them to `execute_6` (propose) and `execute_7` (warm).
- Addressing: `g_dfl_kv_offset` (gen_dflash.py:569-595):
  `page = map[pos/16]; slot = page*16 + pos%16; byte = (plane*pool + slot) * POSB`.
  DFlash: K plane `2*layer`, V plane `+pool*POSB`, F16 `[kv_heads][head_dim]`.
- DSpark on pages (recommended): `pos_bytes = 1024` (512 f16), `planes = 3` (one K=V latent per draft layer). The current
  formulas give `2*layers` planes of `kv_heads*head_dim*2`. Either add the `pos_bytes/planes` overrides (1.3 step 3), or fake
  `kv_heads=1, head_dim=256` and split the latent over planes 2l/2l+1 (no code change, uglier).
  Cost: +3 KiB per pool position (DS4 target is 6 KiB). The window is just
  `ctx_start = max(0, P-128)` (DFlash2 does the same, gen_dflash.py:707-710).
- As built: `pos_bytes = 1028`. A page is 16 x 1024 B of latents, then 16 x 4 B of token ids (plane 0: the copy drafter's history), so
  the server's page copies cover both. The drafter's state (`x3k/gen_dspcopy.py` STATE_BYTES) follows the planes in allocation 9. A
  windowed latent cache can move out of the pages; the 4 B history must stay paged.
- 128-slot ring instead: the draft cache is addressed by page, not by row, so a ring must live in the target row slot
  (`SLOT_BYTES += 3*128*1024`). Propose/warm would then need the target `%origins/%state`. That changes `execute_4/5`
  in `patch_control` (assist precedent: `execute_5(%pstage, %metadata, %tokens, %origins, %state, %carry)`, build_draft.py:814).
  It also loses context after a prefix-cache hit (acceptance only, not output). Not worth it unless pool memory is the limit.

---

## 6. prepare / storage / control patches, and the Engram conflict

### 6.1 build_draft.patch_prepare (113-311)
- New rodata: `@verify_root "llm_verify"`, `@warm_root`, `@propose_root`, keys `llm.width/gated/epoch_spans/epoch_tokens`,
  `@draft_scope "draft"`, policy names (165-183).
- The template check `"llm requires pooled epochs without MTP ..."` (templates/prepare.loom:50, 71-73) is `%no_draft`
  (`draft_depth == 0`). The patch replaces it with `draft_depth <= 7` (185-187). The message text is unchanged.
- `%control_bytes = index.constant 2048` (188-189): the header is fixed at 2048. Sampling records start at 2048.
- Stage tables (190-207, 225-309), as in 2.4. `@llm_storage(..., %drafting)` gets a 7th argument (306-310).

### 6.2 patch_storage (314-409) and patch_control (412-849)
- Storage: allocation 0 = `feedback_bytes = max(maximum*hidden_row, span*4)`. Allocation 5 = span floor. 6 = carry (0 for
  dflash). 7 = committed (`span*40+16`). 8 = results (`span*84`, banks 40/44). 9 = draft cache. 10 = draft table. Everything is
  0 when `drafting == 0` (serve-time `draft_depth 0`).
- Control:
  - the 3 sampling constants `index.constant 640 : offset` -> 2048 (asserts exactly 3, 577-579)
  - `@encode_epoch/@publish_epoch/@epoch` renamed `@plain_*` and wrapped (591-849)
  - `execute_4/5/7` decls (594-600)
  - control-state map: advance 128, `VERIFY_TABLE` 640, `WARM_TABLE` 1152, `PROPOSE_FIRST/LEVELS/KIND` 1664/1668/1672,
    `GATE_FLAG` 1676, `WARM_SKIP` 1680, `GATE_TABLE` 1700 (32 x i32), `GATE2_TABLE` 1840, `RED_PROPOSE_FIRST` 1968 (21-46)
- `@epoch` order: propose (if `%proposes` and ungated) -> verify (`%verifies`) or advance -> warm (if `kind != 0`).
  With the gates on, the target and warm stages use `%eff_index` (the gated shape).

### 6.3 Conflicts with kit/ds4_engram.py (runs after all of the above, build.py:1332)
1. **Stage slots** (ds4_engram.py:23-25, 89-117): `REQ_SLOT=128, CKPT=256, ORD=257, STAGE_SLOTS=384`, view at `%header_bytes`
   (128). Byte offsets: request stage i at `640+4i`, which **is** `VERIFY_TABLE[i]`. The checkpoint at 1152 is `WARM_TABLE[0]`.
   The ordinal at 1156 is `WARM_TABLE[1]`. Drafted verify/warm dispatch would run Engram request stages. The `HEADER=1664` it
   computes is also `PROPOSE_FIRST`. Fix: in drafted mode use ple_stream's layout (ple_stream.py:24-29):
   - put the Engram block after 2048 (e.g. ckpt/ordinal at 2048/2052, request table at 2112 + 4i)
   - move the sampling records to the new header (e.g. 2688)
   - replace `%control_bytes = index.constant 2048` in prepare (ple_stream.py:178)
   - replace both `%header`/`%sampling_header` = 2048 constants in control (ple_stream.py:199-202)
   Detect drafted mode with `"@plain_epoch(" in control`.
2. **Control constants**: it asserts 3 x `index.constant 640 : offset` (ds4_engram.py:132-135). After `build_draft` there are 0,
   so the build aborts.
3. **Storage anchor**: it replaces `allocation(%c0, %residual_bytes ...)` (ds4_engram.py:76-81). `build_draft` already changed
   that line to `%feedback_bytes`, so the build aborts. Drafted fix (ple_stream.py:140-147): replace
   `%residual_bytes = scalar.muli %maximum, %hidden_row` with `maximum*(hidden_row + ROW) + 4096`. This matches the feature
   base FB = `align256(t*ROW)` of section 3.
4. **Dispatch anchor**: `"%completion = func.call @execute_6(%stage, %residual, ..."` exists only in the dead `@plain_epoch`.
   The drafted `@epoch` uses `%astage`/`%vstage` (build_draft.py:819, 827), so Engram rows would never be read. Fix: insert
   the request + read_indirect + join **before `  %target = scf.if %verify -> (i64) {`**. That point is after propose, so
   `%tokens` already holds the drafts the verifier embeds. Use the shape `%eff_index` if it is defined, else `%shape_index`
   (ple_stream.py:212-262). Define your own stage-table view; `%stage_origin` exists only in `@plain_epoch`.
5. `hal.buffer -> ptr<@HalBuffer>` (ds4_engram.py:130) also converts the drafted decls/signatures consistently. No conflict.
   `@llm_ds4_engram_requests` (stage tag 1000+i on its own root) does not collide with draft tags (0..levels-1, 256+i).
6. Stale docstring: "slot 64 + i ... 126/127" (ds4_engram.py:6-7).

---

## 7. Sampling, acceptance, proposal head

- Acceptance = "sample the target at the true position, accept while the sample equals the draft" (g_spec_accept). There is no
  rejection-sampling correction, and none is needed. Greedy (temperature 0) and seeded sampling give exactly the output of
  `draft_depth 0`, because each synthetic record samples with counter `position+j+1`, the same draw plain decode makes
  (gen_draft.py:52-55, 176-183). Penalties: bit 5 rides along (build_draft.py:660-664). The `spec` gate compares against
  `model_target.json` (depth 0, same programs).
- Proposals are greedy by construction: `g_dfl_prepare` zeros the temperature word of the block/head records
  (`out[kb,2]=0`, gen_dflash.py:1053). DSpark's `g_dsp_markov`/`g_dsp_pick` (gen_dflash.py:1169-1370) is an exact argmax
  over `logits[row] + w2 . w1[prev]` (+bias), lowest id on ties.
  - Signature: `g_dsp_markov(%blocks, %depth, %step, %block_tokens, %draft, %draft_ids, %logits, %w1, %w2[, %w2b], %proposals, %parts)`,
    grid `[CHUNKS]`
  - Signature: `g_dsp_pick[%spans](%spans, %depth, %step, %draft, %parts, %proposals)`
  - Rows are `block*depth + step`. The anchor row proposes when `markov.anchor` (`first_row`, gen_dflash.py:1163-1166), so
    depth <= block_size.
  - `markov_kernels(g)` needs `g["dflash"]["markov"]` and `["tensors"]["markov_w1/w2.weight"]["type"]`, plus `CHUNKS, V,
    row_bytes, FMT, SB` and a `g_<fmt>_values` helper in COMMON. You can call it with a synthetic `g`.
  - `g_dfl_prepare/g_dfl_publish` are emitted only inside `gen_dflash.kernels(g)` (which needs a full DFlash geometry). Copy them,
    or factor them out (gen_dflash.py:961-1160).
- Q4_0 proposal head (`PROPOSE_HEAD`, default `q4_0`, gen_llm.py:8386-8390): only in the dflash fact block. It quantizes
  `output.weight`. **For DS4 that is the BF16 embedding alias** (cfg `output.weight.hf = embed.weight`), not the EXL3 head, so it
  must stay off. The arch path in 1.3 skips it, which also leaves out the `phead` root and `head_weights.loom`. Do not set
  `PROPOSE_HEAD_ROWS` (gen_llm.py:8351).
- Own logits/argmax: allowed. Verification never reads the drafter's logits; only the ids written into `%target_tokens` count.
  - To reuse the EXL3 head in propose, emit the trunk head pattern on a model-scope root:
    `%head = command.parameter %w_head, "output.weight"` + the `scf.if { g_head_mv[%row_cap](%row_cap, %t, %rows_meta, %h, %head, %partials, %logits) } else { g_head_mv_t4... }`
    pair. `head_rewrite` turns it into `head.trellis/suh/svh` from that root and writes `%logits [rows][V]` + `%partials`, which
    is what `g_dsp_markov` reads.
  - To use your own head kernel, do not emit that pattern: `head_rewrite` rewrites every match in the program set.

## 8. Implementation checklist (DS4 DSpark)
1. build.py/gen_llm/gen_draft/build_draft: the arch switch (1.3), `pos_bytes=1024, planes=3, taps=3`, roots.
2. gen_ds4: `draft_config`, `draft_programs(g)` (`@llm_dflash_warm` 2 roots + 5 buffers, `@llm_dflash_propose` 4 roots +
   4 buffers), `draft_kernels(g)` (tap, fc/norm/latent store, block prepare/publish, draft attention over draft cache
   `[P-128,P)` + block, Markov), feature taps in `layer_text(37..39)` at `FB = align256(t*12672)`.
3. Verify safety: ring 256 (or replay), pending ring (or replay), Engram-history replay hook + flag-4 skips.
4. ds4_engram.py drafted mode (6.3 items 1-4).
5. Gates: `spec` gate (depth 0 vs drafted, greedy + seeded), and a rejected-draft test at a position near a 128 boundary.
