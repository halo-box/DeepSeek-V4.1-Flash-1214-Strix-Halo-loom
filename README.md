<p align="center"><img src="media/halo-box.png" alt="Halo Box" width="220"></p>

<h1 align="center">DeepSeek-V4.1-Flash-1214 on one AMD Strix Halo, with Loom</h1>

Serves the full **DeepSeek-V4.1-Flash-1214** from a single 128 GB AMD Strix Halo (`gfx1151`) through an OpenAI-compatible API: DSpark speculative
decoding and copy drafting, image input, a 1,048,576-token context and four conversations at once.

> **Status: third release, 2026-12-20:** one conversation generates 4% faster. The second release brought image input, faster prefill and a memory guard that
> counts what the GPU can really use. Measured on one machine.
>
> **On Ubuntu 26.04, boot with `kho=off`** (see [Requirements](#requirements)): the kernel otherwise keeps 8.7 GiB that the GPU cannot use, and the server does not start.

It is built on [Mia's AI Lab's One-DGX-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark), rewritten for AMD's
[Loom](https://github.com/ROCm/hrx-system) compiler, and serves
[her 1.55 bpw EXL3 quant](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) unmodified. The ideas are mostly hers, TensorFold's
and loom-fun's: see [CREDITS.md](CREDITS.md).

- **One command:** `./start.sh` prepares and starts, `./stop.sh` stops.
- **Images (known bug, do not rely on them yet):** up to 4 a request (PNG, JPEG, WebP, GIF), sent as `image_url` parts. About one reply in six to a question
  about a picture breaks off in the middle of a sentence, often after the word "there", and then generates nothing visible up to `max_tokens` (7 of 40 in
  our test). We are looking for the cause. Replies to text are not affected in our tests. `VISION=0` turns image input off.

---

## Performance (1x Strix Halo, sparkDash)

Measured with the functions of [sparkDash](https://github.com/MiaAI-Lab/sparkDash) at the defaults below.

### Decode: sparkDash Prose (`temp 1`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **x1** | **30.1** | 30.1 | `466 ms` |
| **x2** | **41.5** | 20.7 | `577 ms` |
| **x3** | **51.1** | 17.0 | `622 ms` |
| **x4** | **61.8** | 15.5 | `767 ms` |

x1 is the median of 36 runs between 27.1 and 36.7: the sampled text decides how many drafts are accepted. The release before gives 28.9 on the same test;
earlier versions of this page said 34.4 and 31.1, from fewer runs. Two to four streams run without drafts, which is faster here. Greedy, thinking off, one
stream: 28 to 32 tok/s on prose, 46 on code; 77 repeating a file (first release).

### Prefill: sparkDash (4K to 256K)

| Context | Prompt tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **4K** | `4,116` | **1,378** | `3.35 s` |
| **8K** | `8,210` | **1,362** | `6.41 s` |
| **16K** | `16,406` | **1,351** | `12.53 s` |
| **32K** | `32,789` | **1,339** | `24.87 s` |
| **64K** | `65,559` | **1,267** | `52.14 s` |
| **128K** | `131,097` | **1,221** | `107.74 s` |
| **256K** | `262,167` | **1,124** | `233.57 s` |

4K to 32K are means of four runs on two fresh servers; 64K and up are from the first release, not measured again. Runs differ by 2 to 4%. Real text and code
is slower than this filler: about 1,100 tok/s at 4K to 5K tokens, 1,170 at 10K and 1,200 to 1,230 at 20K to 40K, with the Engram rows already in the file cache.
Prompts under 2K run at about 1,000. After pictures, prefill is 1 to 1.5% slower: the vision tower takes memory from the file cache.

---

## Accuracy

Greedy replies judged by a reference model that reads each reply back: `ds4/ref_model.py`, our PyTorch forward over the same quant, which follows DeepSeek's
inference code including its cache compression. How often is the served token also the reference's first choice?

| Six prompts of 14 to 3,688 tokens | First choices |
| --- | ---: |
| This release, drafting on | 941 of 960 (98.0%) |
| Second release, drafting on | 935 of 956 (97.8%) |
| First release, drafting on | 928 of 956 (97.1%) |
| First release, drafting off | 937 of 957 (97.9%) |

The two long prompts: 155 (971 tokens) and 157 (3,688 tokens) of 160 in this release. Differences this small are rounding on near ties. Longer
prompts are not judged.

This checks that the kernels compute the model correctly, not how good the model is: for quality benchmarks of the quant, see its author's README. We have
not run those here. Tool: `ds4/judge_replies.py`.

Recall: three access codes hidden at 2%, 35% and 80% of a prompt of real code, all found at 3K, 14K, 53K and 200K tokens. The context goes to 1,048,576
tokens; the longest prompt we have run is 262,167.

---

## Requirements

- A Strix Halo with **128 GB**, with the GPU allowed to use nearly all of it as GTT memory.
- **`kho=off` on the kernel command line** where kexec handover is on (Ubuntu 26.04's 7.0 kernel). It keeps 8.7 GiB that the GPU cannot use but `MemAvailable`
  counts: the kernel killed our server with 8.4 GiB "available". `start.sh` refuses to start on such a kernel. On Ubuntu: add `kho=off` to
  `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, run `sudo update-grub`, reboot; `CmaFree` in `/proc/meminfo` is then 0.
- **Nothing else running.** `start.sh` wants 117 GiB usable: no browser, no other models, no large files in a RAM-backed `/tmp`. The server uses about
  119 GB; 9 GiB stay free, 7 to 7.5 GiB once pictures were used.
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
| `VISION` | on | `0` turns image input off |
| `PREFILL` | `4096` | prompt tokens a step; 6144 does not fit |
| `MEMORY_BYTES` | `121000000000` | do not raise on 128 GB |

`systemd/ds4-loom.service` is an optional user service.

## What we tested

- `prepare.sh` in fresh environments: the four small derived files and one of the 40 expert layers come out byte for byte as the ones we serve, and the
  Loom package has the same programs.
- 24 of 24 fresh starts passed a ten-request check, after a bug that had crashed about one start in five was fixed (`tools/check_assumes.py` found it).
- The same long greedy prompt gives the same reply after a restart.
- Pictures: 14 questions with known answers (shapes, text, a chart, wide and tall pictures, two pictures in order, a follow-up, a picture across the
  4,096-token border), three rounds on one server: `tools/image_check.py`. These checks missed the bug named at the top: 7 of 40 other picture replies broke off. Text replies are the same with and without `VISION`.
- **Not tested:** photos and other real pictures, WebP and GIF, a full install on an empty disk in one go, other Strix Halo machines, and prompts past 262K tokens.

## Troubleshooting

- **"the kernel keeps several GiB for kexec handover"**: boot with `kho=off`, see Requirements.
- **"only N GiB of memory usable"**: close other programs. `Shmem` in `/proc/meminfo` is memory held by files in a RAM-backed folder.
- **503 "retained state leaves insufficient completion capacity"**: lower `MAX_TOKENS` or `CONTEXT`.
- **The server disappeared**: see `logs/memguard.log`. The guard kills it when less than 5 GiB stay usable for 4 s, because the machine freezes when memory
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
