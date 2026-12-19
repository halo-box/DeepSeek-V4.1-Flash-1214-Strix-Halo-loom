<p align="center"><img src="media/halo-box.png" alt="Halo Box" width="220"></p>

<h1 align="center">DeepSeek-V4.1-Flash-1214 on one AMD Strix Halo, with Loom</h1>

Serves the full **DeepSeek-V4.1-Flash-1214** from a single 128 GB AMD Strix Halo (`gfx1151`) through an OpenAI-compatible API: DSpark speculative
decoding and copy drafting, a 1,048,576-token context and four conversations at once.

> **Status: first release, 2026-12-19.** Measured on one machine.

It is a port of [Mia's AI Lab's One-DGX-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) to AMD's
[Loom](https://github.com/ROCm/hrx-system) compiler, and serves
[her 1.55 bpw EXL3 quant](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) unmodified. The ideas are mostly hers, TensorFold's
and loom-fun's: see [CREDITS.md](CREDITS.md).

- **One command:** `./start.sh` prepares and starts, `./stop.sh` stops.
- **Not included:** images. The quant has the vision tower; this port does not run it yet.

---

## Performance (1x Strix Halo, sparkDash)

Measured with the functions of [sparkDash](https://github.com/MiaAI-Lab/sparkDash), Mia's own benchmark, with the settings of her README, at the defaults
below. The "DGX Spark" columns are her published numbers. We ran the same script against her recipe on a DGX Spark (decode, and prefill up to 8K tokens) and
got them within 5%.

### Decode: sparkDash Prose (`temp 1`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per stream (tok/s) | TTFT | DGX Spark, aggregate |
| --- | ---: | ---: | ---: | ---: |
| **x1** | **34.4** | 34.4 | `466 ms` | 34.0 |
| **x2** | **41.5** | 20.7 | `577 ms` | 49.0 |
| **x3** | **51.1** | 17.0 | `622 ms` | 56.7 |
| **x4** | **61.8** | 15.5 | `767 ms` | 59.8 |

x1 is the median of 12 runs between 27.9 and 36.6: sampling changes how many drafts are accepted. Two to four streams run without drafts, which is faster
here. This test favours us. Greedy, thinking off, one stream, we get 29 tok/s on prose, 43 on code and 77 repeating a file, where her recipe on a DGX Spark
gets 36, 64 and 153.

### Prefill: sparkDash (4K to 256K)

| Context | Prompt tokens | Prefill (tok/s) | TTFT | DGX Spark |
| --- | ---: | ---: | ---: | ---: |
| **4K** | `4,111` | **1,407** | `3.31 s` | 2,058 |
| **8K** | `8,215` | **1,336** | `6.54 s` | 2,145 |
| **16K** | `16,405` | **1,348** | `12.56 s` | 2,140 |
| **32K** | `32,790` | **1,282** | `25.96 s` | 2,118 |
| **64K** | `65,559` | **1,267** | `52.14 s` | 2,052 |
| **128K** | `131,097` | **1,221** | `107.74 s` | 1,932 |
| **256K** | `262,167` | **1,124** | `233.57 s` | 1,750 |

Runs differ by 2 to 4%, and a hot machine is slower. Real text and code is slower than this filler: about 960 tok/s at 3.7K tokens and 1,020 to 1,100 from 7K
to 14K. Prompts under 2K run at about 1,000.

**A DGX Spark is 1.5 to 1.7 times as fast at prefill.** Its tensor cores have an FP8 instruction that does twice the work of FP16, and her kernels use it. This
GPU has none; we measured its int8 and FP16 matrix units at the same 57 TFLOPS.

---

## Accuracy

> **In progress.** The full comparison (six prompts, up to 3,700 tokens) is still running; this table will be completed.

Greedy replies judged by a reference model that reads each reply back: `ds4/ref_model.py`, our PyTorch forward over the same quant, which follows DeepSeek's
inference code including its cache compression. How often is the served token also the reference's first choice?

| | First choices, 2 of 6 prompts so far |
| --- | ---: |
| This recipe, drafting on | 272 of 276 (98.6%) |
| This recipe, drafting off | 270 of 277 (97.5%) |
| Mia's recipe on a DGX Spark | 262 of 270 (97.0%) |

That is far too little text to rank the two. It checks that this port computes the same model, not how good the model is: see Mia's README for her quality
benchmarks of the quant. We have not run them on this port. Tool: `ds4/judge_replies.py`.

Recall: three access codes hidden at 2%, 35% and 80% of a prompt of real code, all found at 3K, 14K, 53K and 200K tokens. The context goes to 1,048,576
tokens; the longest prompt we have run is 262,167.

---

## Requirements

- A Strix Halo with **128 GB**, with the GPU allowed to use nearly all of it as GTT memory.
- **Nothing else running.** `start.sh` wants 117 GiB available: no browser, no other models, no large files in a RAM-backed `/tmp`. The server uses about
  119 GB and 8 to 9 GiB stay free. With a higher limit the kernel killed processes on our machine, and once the machine froze.
- **About 430 GB of disk:** the quant (110 GB), DeepSeek's two Engram shards (203 GB) and derived files (110 GB). Use an NVMe drive: a long prompt reads
  hundreds of thousands of small Engram rows.
- Linux with glibc 2.39 or newer, `git`, and [uv](https://docs.astral.sh/uv/) or Python 3.12+ with `venv`.

## Quick start

```bash
git clone https://github.com/halo-box/DeepSeek-V4.1-Flash-1214-Strix-Halo-loom.git
cd DeepSeek-V4.1-Flash-1214-Strix-Halo-loom
cp scripts/local.sh.example scripts/local.sh   # optional: model folders, port
./start.sh
```

The first start installs `hrx-loom` 0.3.0, downloads and verifies the weights, regroups the experts per layer (the same bytes), builds the Loom package and
starts the server. The first request after a build waits while the GPU programs compile. Later starts take seconds.

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "DeepSeek-V4.1-Flash-1214",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 500
}'
```

Set `"reasoning_effort": "none"` to answer without thinking. `loom-serve` has **no API key**: keep it on loopback, or put a proxy with authentication in
front.

## Main settings

In `scripts/local.sh` or the environment; all of them are in `scripts/config.sh`.

| Setting | Default | |
| --- | --- | --- |
| `MODEL_DIR`, `ENGRAM_DIR`, `WORK_DIR` | under `~/models/ds41-1214` | the quant, DeepSeek's shards 47 and 48, derived files |
| `HOST`, `PORT` | `127.0.0.1`, `8888` | |
| `CONTEXT` | `1048576` | shared by all conversations; 894 bytes a token |
| `ROWS` | `4` | conversations kept in memory |
| `MAX_TOKENS` | `4096` | longest reply, thinking included; larger values are not tested yet |
| `DRAFT_DEPTH` | `7` | `0` turns drafting off |
| `PREFILL` | `4096` | prompt tokens a step; 6144 does not fit |
| `MEMORY_BYTES` | `121000000000` | do not raise on 128 GB |

`systemd/ds4-loom.service` is an optional user service.

## What we tested

- `prepare.sh` in fresh environments: the four small derived files and one of the 40 expert layers come out byte for byte as the ones we serve, and the
  Loom package has the same programs.
- 24 of 24 fresh starts passed a ten-request check, after a bug that had crashed about one start in five was fixed (`tools/check_assumes.py` found it).
- The same long greedy prompt gives the same reply after a restart.
- **Not tested:** a full install on an empty disk in one go, other Strix Halo machines, and prompts past 262K tokens.

## Troubleshooting

- **"only N GiB of memory available"**: close other programs. `Shmem` in `/proc/meminfo` is memory held by files in a RAM-backed folder.
- **503 "retained state leaves insufficient completion capacity"**: lower `MAX_TOKENS` or `CONTEXT`.
- **The server disappeared**: see `logs/memguard.log`. The guard kills it when less than 5 GiB stay free for 4 s, because the machine freezes when memory
  runs out.
- **Build errors**: `logs/build.log`; `FORCE_BUILD=1 ./start.sh` builds again.

## Repository layout

| | |
| --- | --- |
| `start.sh`, `stop.sh`, `scripts/`, `systemd/` | running it |
| `ds4/` | weight preparation, the chat format, the reference model and `judge_replies.py` |
| `x3k/` | generators and tests of the GPU kernels |
| `kit/` | the Loom model kit of loom-skills with the DeepSeek-V4.1 generators (`gen_ds4*.py`, `ds4_engram.py`) |
| `tools/` | benchmarks and `check_assumes.py` |
| `docs/TRICKS.md` | the optimizations, where each comes from, what it gained, and what did not work |

## License and credits

The recipe is [MIT](LICENSE); parts that follow Apache-2.0 projects are listed in [NOTICE](NOTICE). The model and the quant are MIT and are downloaded from
their authors. Thanks to Mia's AI Lab, TensorFold, turboderp, loom-fun, Gufo, Lucebox, DeepSeek and AMD: [CREDITS.md](CREDITS.md).
