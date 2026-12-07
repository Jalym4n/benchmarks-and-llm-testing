# Local LLM Deployment Guide: NVIDIA + PyTorch

This is a general, hardware- and model-agnostic guide. Specific numbers (driver versions, CUDA tags,
library versions) change often, so treat them as **minimums or examples** and check the linked sources
when you actually deploy.

---

## 1. The stack, bottom to top

```
┌──────────────────────────────────────────────┐
│ Your app / client (curl, OpenAI SDK, UI)     │
├──────────────────────────────────────────────┤
│ Serving layer   vLLM / SGLang / FastAPI      │  ← OpenAI-compatible HTTP API
├──────────────────────────────────────────────┤
│ Inference lib   transformers + accelerate    │  ← loads weights, generates tokens
├──────────────────────────────────────────────┤
│ PyTorch (CUDA build)                         │  ← ships its own CUDA runtime + cuDNN
├──────────────────────────────────────────────┤
│ NVIDIA driver (kernel module, nvidia-smi)    │  ← the only thing installed system-wide
├──────────────────────────────────────────────┤
│ GPU                                          │
└──────────────────────────────────────────────┘
```

Things people often get wrong:

- **You usually don't need the CUDA Toolkit (`nvcc`).** PyTorch pip wheels bundle the CUDA runtime.
  You only need the toolkit to *compile* extensions such as `flash-attn` from source.
- **The driver decides the maximum CUDA version you can run.** `nvidia-smi` shows "CUDA Version: X.Y",
  which is the *highest* runtime the driver supports, not what's installed. Any PyTorch wheel built
  for CUDA ≤ X.Y works.
- **Keep the serving engine in its own environment.** vLLM, SGLang, and others pin a specific torch version.

---

## 2. Hardware sizing

### 2.1 GPU memory (VRAM) is the main constraint

```
VRAM needed ≈ weights + KV cache + activations/overhead (~10–20%) + CUDA context (~0.5–1 GB)
weights     = parameters × bytes per parameter
KV cache    = 2 × layers × kv_heads × head_dim × context_len × batch × bytes per element
```

| Precision        | Bytes/param | Notes                                              |
|------------------|-------------|----------------------------------------------------|
| FP32             | 4           | Never used for inference in practice               |
| FP16 / BF16      | 2           | Default "full quality"                             |
| FP8 / INT8       | 1           | FP8 needs Ada/Hopper/Blackwell; small quality loss |
| INT4 (AWQ/GPTQ/NF4) | ~0.5–0.6 | Big savings; usually acceptable quality            |

Approximate **weights-only** memory:

| Model size | FP16/BF16 | 8-bit   | 4-bit    |
|------------|-----------|---------|----------|
| 1–3B       | 2–6 GB    | 1–3 GB  | 1–2 GB   |
| 7–8B       | ~16 GB    | ~8 GB   | ~5 GB    |
| 13–14B     | ~28 GB    | ~14 GB  | ~8 GB    |
| 30–34B     | ~64 GB    | ~32 GB  | ~19 GB   |
| 70B        | ~140 GB   | ~70 GB  | ~40 GB   |

KV-cache example: a Llama-3-8B-class model (32 layers, 8 KV heads, head_dim 128) at 8k context, batch 1,
FP16 uses about **1.07 GB**. At 128k context that becomes about 17 GB, so long context can cost more than the weights.

**Mixture-of-Experts (MoE)** models must hold *all* experts in memory, even though only some are active per token.
Size them by total parameters, not active parameters.

👉 `python scripts/estimate_vram.py --model <hf-id> --dtype bf16 --context 8192` does this math for you.

### 2.2 GPU architecture determines which features you get

| Architecture | Examples                    | Compute cap. | BF16 | FlashAttn-2 | FP8 | FP4 |
|--------------|-----------------------------|--------------|------|-------------|-----|-----|
| Turing       | RTX 20xx, T4                | 7.5          | ✗*   | ✗           | ✗   | ✗   |
| Ampere       | A100, A10, RTX 30xx, A6000  | 8.0 / 8.6    | ✓    | ✓           | ✗   | ✗   |
| Ada Lovelace | RTX 40xx, L4, L40S          | 8.9          | ✓    | ✓           | ✓   | ✗   |
| Hopper       | H100, H200                  | 9.0          | ✓    | ✓ (+FA3)    | ✓   | ✗   |
| Blackwell    | B200, RTX 50xx              | 10.0 / 12.0  | ✓    | ✓           | ✓   | ✓   |

\* Turing has no native BF16. Use FP16 there (the scripts pick this automatically).
**Blackwell needs PyTorch built for CUDA 12.8 or newer.**

### 2.3 The rest of the machine

- **System RAM**: at least as much as the largest model file, ideally 1.5–2×. Weights pass through RAM while loading.
- **Disk**: NVMe SSD. Models range from 5 to 150+ GB each. Keep the Hugging Face cache (`HF_HOME`) on a large, fast disk.
- **PSU/cooling**: sustained inference holds the GPU at full TDP. Check `nvidia-smi` for thermal throttling.
- **Multi-GPU**: works with both `device_map="auto"` (layer split, simple, slower) and vLLM tensor parallelism
  (fast). NVLink helps tensor parallelism. PCIe works but scales less well.

---

## 3. OS and NVIDIA driver

**Recommended OS:** Ubuntu 22.04 or 24.04 LTS. On Windows, use WSL2 with the *Windows* NVIDIA driver installed;
do **not** install a Linux driver inside WSL.

### Install the driver (Ubuntu)

```bash
sudo apt update
ubuntu-drivers devices                 # shows the recommended driver
sudo ubuntu-drivers install            # or: sudo apt install nvidia-driver-<version>
sudo reboot
nvidia-smi                             # must list your GPU(s)
```

- Use a recent production branch. For CUDA 12.8 wheels or Blackwell GPUs, use driver **570+**.
- On cloud VMs, prefer the provider's GPU image, which comes with the driver preinstalled.
- On servers with multiple GPUs, enable persistence mode: `sudo nvidia-smi -pm 1`.
- Datacenter GPUs with NVSwitch (such as 8×H100) also need `nvidia-fabricmanager` matching the driver version.

### Optional: CUDA Toolkit

Only install it if you need to compile kernels. Get it from NVIDIA's apt repo and match it to the torch CUDA tag
(for example, toolkit 12.8 with `cu128` wheels).

### Optional: Docker with GPUs

Install Docker, then the **NVIDIA Container Toolkit**:
<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>

```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

👉 `./scripts/check_system.sh` checks all of this.

---

## 4. Python environment and PyTorch

Use Python 3.10–3.12, which have the widest wheel support. Brand-new Python releases often lack wheels for
bitsandbytes, vLLM, and similar packages. Always use an isolated environment (venv, uv, or conda).

```bash
./scripts/setup_env.sh          # auto-detects CUDA tag from driver
./scripts/setup_env.sh cu126    # or force a tag
./scripts/setup_env.sh cpu      # CPU-only (testing)
```

It's equivalent to the following manual steps:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/core.txt -r requirements/quant.txt -r requirements/serve.txt
```

Get the current tags and install command from <https://pytorch.org/get-started/locally/>.

**Verify:**

```bash
python scripts/verify_gpu.py
```

It should report `CUDA available: True`, your GPU names and compute capability, and a reasonable matmul TFLOPS
figure. If it doesn't, see §11.

---

## 5. Choosing a model

Where to find models: the Hugging Face Hub (<https://huggingface.co/models>).

Checklist for each candidate:

1. **Instruct/chat vs base.** For chat, use the `-Instruct`/`-Chat`/`-it` variant. Base models only complete text.
2. **License.** Some are Apache/MIT. Others (Llama, Gemma, and so on) have custom terms and are **gated**: accept
   the terms on the model page, then run `hf auth login` (older versions: `huggingface-cli login`) or set `HF_TOKEN`.
3. **Size vs your VRAM.** Run `estimate_vram.py`.
4. **Format.** It must match your runtime:

| Format                       | Runs on                         | Notes                                   |
|------------------------------|---------------------------------|-----------------------------------------|
| safetensors (FP16/BF16)      | transformers, vLLM, SGLang      | Default. Use this.                      |
| safetensors + AWQ / GPTQ     | transformers*, vLLM, SGLang     | Pre-quantized 4-bit. Fast in vLLM.      |
| safetensors FP8              | vLLM, SGLang (Ada/Hopper+)      | Near-lossless, 2× smaller               |
| bitsandbytes (on-the-fly)    | transformers                    | `--quant 4bit/8bit`. Easy but slower.   |
| GGUF                         | llama.cpp, Ollama, LM Studio    | **Not PyTorch.** Different toolchain.   |
| `.bin` / `.pth` pickles      | transformers                    | Legacy. Prefer safetensors (safer).     |

\* AWQ/GPTQ in transformers needs extra packages (`autoawq` / `gptqmodel` + `optimum`). Check the model card.

5. **Context length.** Check `max_position_embeddings` in `config.json`. You can run at a *shorter* context to save memory.
6. **`trust_remote_code`.** Some models ship custom Python code, which runs on your machine. Only enable it for sources you trust.

**Download:**

```bash
python scripts/download_model.py <org/model>                       # into HF cache
python scripts/download_model.py <org/model> --local-dir models/x  # into a folder
```

---

## 6. Running inference (transformers)

```bash
python scripts/run_inference.py --model <id-or-path> --prompt "Explain KV cache in two sentences."
python scripts/run_inference.py --model <id-or-path> --interactive
python scripts/run_inference.py --model <id-or-path> --quant 4bit           # fit bigger models
python scripts/run_inference.py --model <id-or-path> --attn flash_attention_2  # needs flash-attn installed
```

Key knobs (shared by all scripts through `llm_common.py`):

| Flag           | Default | Meaning                                                              |
|----------------|---------|----------------------------------------------------------------------|
| `--dtype`      | auto    | bf16 if supported, else fp16 (fp32 on CPU)                           |
| `--quant`      | none    | `8bit` / `4bit` with bitsandbytes (NF4 + double quant)               |
| `--device-map` | auto    | `auto` spreads across GPUs/CPU. `cuda:0` pins to one GPU             |
| `--attn`       | sdpa    | `sdpa` (built into PyTorch), `flash_attention_2`, `eager`            |
| `--max-memory` | –       | e.g. `0=22GiB,1=22GiB,cpu=64GiB` to cap per-device usage             |

If `device_map=auto` offloads layers to CPU, it still runs but **very slowly**. Watch the load log and
`nvidia-smi`, and use quantization or a smaller model instead.

---

## 7. Serving

| Option                 | Throughput | Effort | When to use                                                     |
|------------------------|------------|--------|-----------------------------------------------------------------|
| `serve_transformers.py`| Low        | None   | Dev, debugging, any model transformers supports. 1 request at a time |
| **vLLM**               | High       | Low    | Default production choice: PagedAttention, continuous batching, OpenAI API |
| SGLang                 | High       | Low    | Alternative to vLLM, strong for structured output and prefix caching |
| TensorRT-LLM / NIM     | Highest    | High   | Max NVIDIA perf. Needs engine builds and more ops work          |
| llama.cpp / Ollama     | Medium     | Low    | GGUF, CPU+GPU split, desktops. Not PyTorch                      |

### vLLM

```bash
./scripts/setup_vllm.sh                      # separate .venv-vllm
./scripts/serve_vllm.sh <model>              # http://127.0.0.1:8000/v1
TP=2 ./scripts/serve_vllm.sh <model>         # tensor parallel across 2 GPUs
MAX_MODEL_LEN=32768 GPU_MEM_UTIL=0.92 ./scripts/serve_vllm.sh <model>
./scripts/serve_vllm.sh <model> --quantization fp8   # extra args pass through
```

vLLM pre-allocates `GPU_MEM_UTIL` × VRAM and fills whatever weights don't use with KV cache. If it fails to start
with an out-of-memory error or "max seq len is larger than KV cache", lower `MAX_MODEL_LEN` or raise `GPU_MEM_UTIL`.

### Calling either server

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "<model>", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
print(client.chat.completions.create(model="<model>", messages=[{"role":"user","content":"Hi"}]).choices[0].message.content)
```

### Security

- Both launchers bind to **127.0.0.1** by default. Only use `--host 0.0.0.0` behind a firewall or reverse proxy.
- vLLM supports `--api-key`. Put auth/TLS in a proxy (nginx, Caddy) for anything shared.

---

## 8. Benchmarking

Two levels:

1. **In-process** (`benchmark.py`): raw model speed on this GPU with transformers.
   - **TTFT / prefill**: time to first token. Grows with prompt length.
   - **Decode tok/s**: tokens per second after the first. Usually limited by memory bandwidth.
   - **Peak VRAM**.
   ```bash
   python scripts/benchmark.py --model <id> --prompt-tokens 128,1024,4096 --new-tokens 256 --batch-sizes 1,4
   ```
2. **Endpoint** (`bench_endpoint.py`): real serving performance under concurrency (vLLM or anything else OpenAI-compatible).
   ```bash
   python scripts/bench_endpoint.py --model <id> --requests 64 --concurrency 1,8,32 --max-tokens 256
   ```

Both append JSON lines to `results/`, tagged with GPU, model, and settings, so you can compare runs across machines.

Rules for fair comparisons: same prompt length, output length, dtype or quantization, and batch or concurrency.
Always warm up first. Check that nothing else is using the GPU (`nvidia-smi`). For quality comparisons, use an eval
harness such as `lm-evaluation-harness`; speed isn't the only metric.

Rough expectation: single-stream decode tok/s ≈ memory bandwidth ÷ bytes of weights read per token. For example,
an 8B BF16 model (~16 GB) on a ~1 TB/s GPU gives at most about 60 tok/s.

---

## 9. Docker

```bash
cd docker
docker compose up transformers-server                     # builds from Dockerfile
MODEL_ID=<id> docker compose --profile vllm up vllm       # official vLLM image
```

Mount the Hugging Face cache (`~/.cache/huggingface`) so models are downloaded once and shared. `HF_TOKEN` comes
from `.env`.

---

## 10. Useful environment variables

| Variable                    | Purpose                                                        |
|-----------------------------|----------------------------------------------------------------|
| `CUDA_VISIBLE_DEVICES=0,1`  | Which GPUs a process can see                                   |
| `HF_HOME=/data/hf`          | Where models are cached (put on big disk)                      |
| `HF_TOKEN`                  | Access to gated models                                         |
| `HF_HUB_OFFLINE=1`          | Never hit the network. Use cache only (air-gapped/prod)        |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Reduces fragmentation OOMs              |
| `TOKENIZERS_PARALLELISM=false` | Silences tokenizer fork warnings                            |

Copy `configs/.env.example` to `.env` and fill it in.

---

## 11. Troubleshooting

| Symptom                                                   | Likely cause and fix                                                   |
|-----------------------------------------------------------|----------------------------------------------------------------------|
| `nvidia-smi: command not found` / "couldn't communicate"  | Driver not installed or not loaded. Reinstall and reboot. Check Secure Boot (MOK enrollment) |
| `torch.cuda.is_available() == False`                      | CPU-only torch was installed (`torch.version.cuda` is None). Reinstall with `--index-url .../cuXXX` |
| "CUDA driver version is insufficient"                     | Wheel's CUDA is newer than the driver supports. Upgrade the driver or use an older `cuXXX` tag |
| "no kernel image is available for execution"              | Torch build doesn't support your GPU arch (often Blackwell with an old wheel). Use cu128+ |
| `CUDA out of memory` while loading                        | Model too big. Use `--quant 4bit`, a smaller model, or more GPUs     |
| `CUDA out of memory` during generation                    | KV cache. Shorten context or batch. Set `expandable_segments:True`   |
| Very slow, GPU utilization low                            | Layers offloaded to CPU (`device_map` warning). Check `nvidia-smi` memory |
| bf16 errors on older GPU                                  | Turing or older. Use `--dtype fp16`                                  |
| Gibberish output                                          | Base model used for chat, missing chat template, or wrong dtype (fp16 overflow: try bf16) |
| 401/403 downloading                                       | Gated model. Accept terms on the HF page and log in               |
| `flash_attn` import or build failure                      | Needs Ampere+, a matching CUDA toolkit, and lots of RAM to build. Prefer prebuilt wheels or stay on `sdpa` |
| vLLM fails to start                                       | Reduce `--max-model-len`. Check that vLLM's torch/CUDA matches the driver. Keep it in its own venv |

Monitoring: `watch -n1 nvidia-smi`, `nvtop`, or `nvidia-smi dmon -s pucm` (power, utilization, clocks, memory).

---

## 12. Checklists

**New machine**
- [ ] `check_system.sh` passes: driver loaded, GPUs visible, enough disk and RAM
- [ ] `setup_env.sh` done, `verify_gpu.py` passes
- [ ] `HF_HOME` on a large disk, `HF_TOKEN` set if needed
- [ ] (optional) Docker + NVIDIA Container Toolkit, test container sees GPUs

**New model**
- [ ] License OK, instruct variant chosen, format is safetensors
- [ ] `estimate_vram.py` says it fits with headroom (aim for under 90% VRAM)
- [ ] `download_model.py`, then a `run_inference.py` smoke test (output looks sane)
- [ ] `benchmark.py` baseline saved to `results/`
- [ ] Serve with vLLM, then run `bench_endpoint.py` at target concurrency
- [ ] Bound to localhost or behind auth before exposing
