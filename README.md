# Muse Glimmer 1.5 30B on the Jetson AGX Thor

Runs Meta's [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) with its DFlash 2 drafter and
image input on one Jetson AGX Thor. It uses vLLM from a public container image and serves an OpenAI-compatible API with up to
1M tokens of context.

Tested on a Jetson AGX Thor (T5000, 128 GB) with **Jetson Linux R38.2.2, driver 580 and CUDA 13.0**, power mode MAXN. Other releases are
untested.

## Quick start

You need Docker with the NVIDIA runtime, about 60 GB of free disk space, and about 72 GiB of free memory.

```bash
git clone https://github.com/hhackbarth/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-Jetson-Thor.git && cd Muse-Glimmer-1.5-30B-NVFP4-DFlash2-Jetson-Thor
./setup.sh          # pulls the image (11 GB), downloads 19 GB of weights, checks and prepares them
./run.sh start      # about 6 minutes the first time, then about 3
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "Why is the sky blue? Two sentences."}]}'
```

`./run.sh stop`, `status` and `logs` do what they say. Run one GPU server at a time.

**On your network:** the server listens on 127.0.0.1. To reach it from other machines, set a key and open it:
`VLLM_API_KEY=choose-one BIND=0.0.0.0 ./run.sh start`.

**Other settings** are in [`settings.env`](settings.env), and each can be set for one start, such as `CTX=262144 SEQS=2 UTIL=0.40 ./run.sh start`.
Requests that name no `reasoning_effort` get `low`.

## Watch the temperature

Long prompts keep the GPU at about 100 W. With the `cool` fan profile, the hottest sensor (`tj`) reached 105 °C. The
Thor throttles at 109 °C and shuts down at 114.5 °C. Watch `tegrastats` during your first long prompts, above all if the machine
also does other work.

## Measured

[`scripts/bench.py`](scripts/bench.py) on the Thor itself, temperature 0, `reasoning_effort` low, up to 600 tokens per reply. Raw rows are in
[`results/bench.jsonl`](results/bench.jsonl).

| | tok/s |
|---|---:|
| Essay | 31–33 |
| Code | 57–76 |
| Return a file with a renamed function | 193–195 |
| Four requests at once, together | 109 |
| Read a prompt of 2K / 13K / 52K tokens | 2,990 / 3,460 / 3,120 |
| Read a prompt of 290K tokens | 1,780 |

- The first token of a short prompt arrives after about 0.25 s. A code hidden in the long prompts was found every time.
- With these settings, all requests together can hold about 2 million tokens of context, so two full 1M conversations just about fit.
- These are speed tests. Answer quality was not measured.

## What it took

Stock commands fail on this driver. These are the fixes, in case you build your own setup:

| Problem | Fix here |
|---|---|
| vLLM's Marlin kernels: `cudaErrorUnsupportedPtxVersion`. They ship as PTX built with CUDA 13.2, which driver 580 cannot compile. | `humming` for the W4A16 layers (attention, `lm_head`, drafter); it compiles on the device. FlashInfer runs the W4A4 MLPs. |
| `humming`: `ZeroDivisionError`. The Thor driver reports a memory bandwidth of 0. | One line of its `device.py` falls back to 273 GB/s; `run.sh` mounts the changed copy. |
| This vLLM build loads the embedding and the vision tower only as BF16. The checkpoint has them as NVFP4 and MXFP8. | [`scripts/prepare_weights.py`](scripts/prepare_weights.py) writes those tensors out as BF16. All other weights keep Meta's bytes. |
| `illegal memory access` during warm-up. | `--no-enable-extensible-kv-cache` |
| `AssertionError` in `page_size_bytes` with an FP8 KV cache and the drafter. | BF16 KV cache |
| CUDA error 803 with the image's own `libcuda`. | `NVIDIA_FORWARD_COMPAT=0`, and the host's library directory first in `LD_LIBRARY_PATH` |

The image is [Mjolnir's](https://github.com/GoBrrr-ai/mjolnir) build of vLLM (a November 2026 nightly with patches for the Thor), pinned by
digest. Its patches make FlashAttention 4 work on the Thor's `sm_110` GPU.

## Known limits

- **`response_format` with a JSON schema is ignored.** The model answers in prose. Tool calls work.
- **The same request can give different text**, even at temperature 0.
- **No video**, and up to four images per request.
- **Memory:** the Thor usually has no swap, so a server that takes too much can freeze it. `run.sh` starts a small guard that stops only this
  container when less than 5 GiB stay available. After a stop, the driver keeps the memory until the page cache is dropped.
  `run.sh` does that if `sudo` works without a password, and otherwise prints the command.

## Related

- [pauloacribeiro92/muse-glimmer-thor-spark](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark) is another vLLM recipe for the same model on JetPack 7.1, with
  Marlin kernels from a CUDA 13.0 wheel and an FP8 KV cache. It documents
  many measurements on long contexts.
- [tu95/pico-thor](https://github.com/tu95/pico-thor) is a separate CUDA engine written for the Thor.

## License

Scripts: [Apache-2.0](LICENSE). The model and the image have their own licenses, see [NOTICE](NOTICE). Not affiliated with Meta, NVIDIA, vLLM
or Mjolnir.
