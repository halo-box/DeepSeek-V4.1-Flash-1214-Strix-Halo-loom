<p align="center"><img src="media/halo-box.png" alt="Halo Box" width="220"></p>

<h1 align="center">DeepSeek-V4.1-Flash-1214 on one AMD Strix Halo, with Loom</h1>

Serves the full **DeepSeek-V4.1-Flash-1214** from a single 128 GB AMD Strix Halo (`gfx1151`) through an OpenAI-compatible API: DSpark speculative
decoding and copy drafting, image input, a 1,048,576-token context and four conversations at once.

> **Status: sixth release, 2026-12-20:** generation for two to four conversations 5 to 8% faster, with the same replies. Conversations that share a long
> system prompt reuse it: a new one on a 31K-token prompt answers after 2.7 s instead of 25.7 s. Replies up to 32,768 tokens. The fourth release fixed
> replies to pictures that broke off (update if you use images). Measured on one machine.
>
> **On Ubuntu 26.04, boot with `kho=off`** (see [Requirements](#requirements)): the kernel otherwise keeps 8.7 GiB that the GPU cannot use, and the server does not start.

It is built on [Mia's AI Lab's One-DGX-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark), rewritten for AMD's
[Loom](https://github.com/ROCm/hrx-system) compiler, and serves
[her 1.55 bpw EXL3 quant](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) unmodified. The ideas are mostly hers, TensorFold's
and loom-fun's: see [CREDITS.md](CREDITS.md).

- **One command:** `./start.sh` prepares and starts, `./stop.sh` stops.
- **Images:** up to 4 a request (PNG, JPEG, WebP, GIF), sent as `image_url` parts. `VISION=0` turns them off.

---

## Performance (1x Strix Halo, sparkDash)

Measured with the functions of [sparkDash](https://github.com/MiaAI-Lab/sparkDash) at the defaults below.

### Decode: sparkDash Prose (`temp 1`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **x1** | **31.1** | 31.1 | `323 ms` |
| **x2** | **44.6** | 22.3 | `435 ms` |
| **x3** | **55.4** | 18.5 | `504 ms` |
| **x4** | **67.0** | 16.8 | `671 ms` |

Medians of 18 runs on two fresh servers. x1 runs lie between 28.3 and 39.3: the sampled text decides how many drafts are accepted, so one stream is about
as fast as in the fifth release (30.1, median of 36). Two to four streams vary by less than 1% and run without drafts, which is faster here. The fifth
release gives 41.3, 52.2 and 63.6. Greedy, thinking off, one stream: 28 to 32 tok/s on prose, 46 on code; 77 repeating a file (first release).

### Prefill: sparkDash (4K to 256K)

| Context | Prompt tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **4K** | `4,113` | **1,458** | `3.10 s` |
| **8K** | `8,211` | **1,416** | `6.08 s` |
| **16K** | `16,399` | **1,410** | `11.92 s` |
| **32K** | `32,788` | **1,393** | `23.83 s` |
| **64K** | `65,553` | **1,305** | `50.53 s` |
| **128K** | `131,094` | **1,274** | `103.19 s` |
| **256K** | `262,166` | **1,186** | `221.34 s` |

4K to 32K are means of six runs on two fresh servers after a warm-up run; 64K and up one run each. Runs differ by up to 7%. Real text and code is slower than
this filler: about 1,140 tok/s at 4K to 5K tokens, 1,210 at 10K and 1,240 to 1,270 at 20K to 40K, with the Engram rows already in the file cache.
Prompts under 2K run at about 1,000. After pictures, prefill is 1 to 1.5% slower: the vision tower takes memory from the file cache.

---

## Accuracy

Greedy replies judged by a reference model that reads each reply back: `ds4/ref_model.py`, our PyTorch forward over the same quant, which follows DeepSeek's
inference code including its cache compression. How often is the served token also the reference's first choice?

| Six prompts of 14 to 3,688 tokens | First choices |
| --- | ---: |
| This release, the fifth and the fourth (same replies), drafting on | 928 of 960 (96.7%) |
| Third release, drafting on | 941 of 960 (98.0%) |
| Second release, drafting on | 935 of 956 (97.8%) |
| First release, drafting on | 928 of 956 (97.1%) |
| First release, drafting off | 937 of 957 (97.9%) |

The two long prompts: 149 (971 tokens) and 151 (3,688 tokens) of 160. That this is lower than the third release is chance: on ten other
prompts (15 to 1,000 tokens), the build just before the main change of the fourth release gives 1,558 of 1,600 first choices (97.4%) and the fourth release 1,560 (97.5%). Longer prompts are not
judged.

This checks that the kernels compute the model correctly, not how good the model is (tool: `ds4/judge_replies.py`). This release gives the same greedy
replies as the fifth on 48 prompts (code, math, seven languages, prompts up to 60,000 characters).

Quality, fifth release (same replies), greedy, thinking off: HumanEval 157 of 164 (95.7%), 200 GSM8K problems 197 (98.5%), tool calls 14 of 14, questions
about 16 photos 16 (PNG, JPEG, WebP, GIF). For more benchmarks of the quant, see its author's README.

Recall: three access codes hidden at 2%, 35% and 80% of a prompt of real code, all found at 3K, 14K, 53K and 200K tokens. The context goes to 1,048,576
tokens; the longest prompt we have run is 262,167.

---

## Requirements

- A Strix Halo with **128 GB**, with the GPU allowed to use nearly all of it as GTT memory.
- **`kho=off` on the kernel command line** where kexec handover is on (Ubuntu 26.04's 7.0 kernel). It keeps 8.7 GiB that the GPU cannot use but `MemAvailable`
  counts: the kernel killed our server with 8.4 GiB "available". `start.sh` refuses to start on such a kernel. On Ubuntu: add `kho=off` to
  `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, run `sudo update-grub`, reboot; `CmaFree` in `/proc/meminfo` is then 0.
- **Nothing else running.** `start.sh` wants 117 GiB usable: no browser, no other models, no large files in a RAM-backed `/tmp`. The server uses about
  118 GB at start and up to 122 GB with pictures and all 48 shared prompt starts in use; at least 6 GiB stayed free in our stress test.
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
| `MAX_TOKENS` | `32768` | longest reply, thinking included |
| `PREFIX_CACHE` | `48` | shared prompt starts kept, see below; 10 to 17 MB each |
| `DRAFT_DEPTH` | `7` | `0` turns drafting off |
| `VISION` | on | `0` turns image input off |
| `PREFILL` | `4096` | prompt tokens a step; 6144 does not fit |
| `MEMORY_BYTES` | `123000000000` | needs `kho=off`; 124 GB made the kernel kill processes |

`systemd/ds4-loom.service` is an optional user service.

## Containers (best effort)

`container/Containerfile` builds two Ubuntu 26.04 images. Both work with the GPU (Loom's kernel tests pass in them) and build a package that is
byte for byte the one we serve, but we have not served the model from a container yet: treat them as best effort.

Use podman with `crun` (Ubuntu: `sudo apt install podman crun`). With `runc` the container loses the `render` group and cannot open the GPU.
No ROCm in the image: Loom's wheel brings its own runtime and needs only `/dev/kfd` and `/dev/dri`.

**Serving**: `start.sh` in the foreground. The folder with the weights is mounted at `/models`, laid out as the defaults under
`~/models/ds41-1214`; the first start fetches what is missing, regroups the experts and builds the package in `/models/loom/container`.

```bash
podman build -f container/Containerfile --target serve -t ds4-loom:serve .
podman run -d --name ds4-loom --init --network host \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined --security-opt label=disable \
  -v ~/models/ds41-1214:/models ds4-loom:serve
podman logs -f ds4-loom    # "ready: ..." when it answers; podman stop ds4-loom stops it
```

Settings go in as `-e NAME=value` (`-e PORT=8888`). The memory needs are the same as without a container: nothing else running.

**Working in it**: the same environments in a toolbx image, for the repository in your home folder. On Ubuntu use distrobox, which keeps the `render` group:

```bash
podman build -f container/Containerfile --target toolbox -t ds4-loom:toolbox .
distrobox create --name ds4-loom --image localhost/ds4-loom:toolbox --additional-flags "--group-add keep-groups"
distrobox enter ds4-loom
./start.sh
```

Plain `toolbox create --image localhost/ds4-loom:toolbox` works only where `/dev/kfd` and the render node are readable by every user (Fedora):
Ubuntu's toolbox drops the `render` group and has no option to keep it.

## Shared system prompts

A new conversation reuses the part of an earlier prompt that is the same, in whole blocks of 4,096 tokens, so a shared system prompt is read once.
`tools/shared_prompt.py URL MODEL` measures it (here after three unrelated long chats):

| System prompt | First conversation | A new conversation |
| --- | ---: | ---: |
| 2,683 tokens | 2.8 s | 2.7 s (shorter than a block: not shared) |
| 11,040 tokens | 9.3 s | 2.9 s (8,192 reused) |
| 30,991 tokens | 25.7 s | 2.7 s (28,672 reused) |

A reused prompt can give a reply worded a little differently from a full read: the prompt is computed in other pieces. With the fifth release's two
places, such prompts were almost never reused.

## What we tested

- `prepare.sh` in fresh environments: the four small derived files and one of the 40 expert layers come out byte for byte as the ones we serve, and the
  Loom package has the same programs.
- 24 of 24 fresh starts passed a ten-request check, after a bug that had crashed about one start in five was fixed (`tools/check_assumes.py` found it).
- The same long greedy prompt gives the same reply after a restart.
- Pictures (`tools/image_check.py`): 14 questions with known answers (shapes, text, a chart, wide and tall pictures, two pictures in order, a follow-up, a
  picture across the 4,096-token border) and free descriptions of 40 random drawings, on two fresh servers. Text replies are the same with and without `VISION`.
- Memory, at 123 GB: pictures, then 30 long chats that fill all 48 shared prompt starts, then pictures again, with the model pinned: no errors, at least
  6.2 GiB free.
- Long replies without thinking: 6,509 and 4,509 tokens at 34 to 37 tok/s, ending normally. With thinking, a proof question thought coherently for
  over 10,000 tokens and was cut off by its 14,000-token limit while answering: give such requests a large `max_tokens`.
- **Not tested:** a full install on an empty disk in one go, other Strix Halo machines, and prompts past 262K tokens.

## Troubleshooting

- **"quant checksum mismatch" with `README.md: FAILED`**: the quant's README changed after its `SHA256SUMS` was written; `git pull`, the check now
  skips `.md` files.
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
