# Local LLM Deployment (NVIDIA + PyTorch)

A general-purpose starter kit for running open-weight LLMs locally on NVIDIA GPUs with PyTorch.
It does not assume a particular GPU or model. Everything is driven by arguments and environment variables.

- **[GUIDE.md](GUIDE.md)** is the full walkthrough: hardware sizing, drivers, environment, model selection, serving, benchmarking, and troubleshooting.
- **[FINETUNING.md](FINETUNING.md)** covers fine-tuning (LoRA/QLoRA) for a specific organization or purpose. The worked example is a
  local red-team assistant for a company that handles PHI, including PHI governance, synthetic data, eval, and a test-env probe harness.
- **`scripts/`** holds the tools the guides use.

## Quick start (on the GPU machine)

```bash
# 0. Check the host: GPU, driver, CUDA, disk, RAM
./scripts/check_system.sh

# 1. Create a venv and install PyTorch (CUDA build picked automatically from the driver) and the deps
./scripts/setup_env.sh            # or: ./scripts/setup_env.sh cu128
source .venv/bin/activate

# 2. Confirm PyTorch can see and use the GPU
python scripts/verify_gpu.py

# 3. Check that a model will fit before downloading it
python scripts/estimate_vram.py --model Qwen/Qwen2.5-7B-Instruct --dtype bf16 --context 8192

# 4. Download it, then chat with it
python scripts/download_model.py Qwen/Qwen2.5-7B-Instruct
python scripts/run_inference.py --model Qwen/Qwen2.5-7B-Instruct --interactive

# 5. Benchmark it
python scripts/benchmark.py --model Qwen/Qwen2.5-7B-Instruct --prompt-tokens 512 --new-tokens 256

# 6. Serve it behind an OpenAI-compatible API
python scripts/serve_transformers.py --model Qwen/Qwen2.5-7B-Instruct          # simple, one request at a time
./scripts/setup_vllm.sh && ./scripts/serve_vllm.sh Qwen/Qwen2.5-7B-Instruct    # production throughput
python scripts/bench_endpoint.py --model Qwen/Qwen2.5-7B-Instruct --concurrency 8
```

Example model IDs are placeholders. Swap in whatever you're testing.

## Layout

```
.
├── README.md                 you are here
├── GUIDE.md                  full deployment guide
├── FINETUNING.md             fine-tuning guide (PHI red-team worked example)
├── requirements/
│   ├── core.txt              transformers, accelerate, hub, etc. (torch is installed separately)
│   ├── quant.txt             bitsandbytes (on-the-fly 8/4-bit)
│   ├── serve.txt             fastapi + uvicorn for serve_transformers.py
│   └── finetune.txt          peft, trl, datasets, pyyaml
├── scripts/
│   ├── check_system.sh       host pre-flight (driver, GPUs, disk, RAM, docker GPU support)
│   ├── setup_env.sh          venv + correct PyTorch CUDA wheel + requirements
│   ├── setup_vllm.sh         separate venv for vLLM (it pins its own torch)
│   ├── verify_gpu.py         PyTorch/CUDA sanity check + quick matmul TFLOPS test
│   ├── estimate_vram.py      weights + KV-cache memory estimate (manual or from HF config)
│   ├── download_model.py     download from Hugging Face Hub (safetensors only by default)
│   ├── llm_common.py         shared model-loading code (dtype, quantization, attention)
│   ├── run_inference.py      one-shot or interactive chat with streaming output
│   ├── benchmark.py          in-process TTFT / decode tok/s / peak VRAM, appends to results/
│   ├── serve_transformers.py minimal OpenAI-compatible server (FastAPI)
│   ├── serve_vllm.sh         vLLM OpenAI-compatible server launcher
│   ├── bench_endpoint.py     load-test any OpenAI-compatible endpoint (stdlib only)
│   └── finetune/
│       ├── synth_phi.py      synthetic PHI-shaped records + canary tokens (stdlib)
│       ├── phi_scan.py       regex PHI/identifier scanner, used as a gate (stdlib)
│       ├── prepare_dataset.py normalize/validate/dedupe/PHI-gate/split to chat JSONL
│       ├── train_lora.py     LoRA/QLoRA SFT with TRL (YAML config + --set overrides)
│       ├── eval_finetune.py  base vs fine-tuned eval, refusal/scope, canary-leakage tests
│       ├── merge_lora.py     merge adapter into a standalone model
│       └── redteam_probe.py  scope-locked probe harness for test environments (stdlib)
├── docker/
│   ├── Dockerfile            PyTorch CUDA runtime image with this repo
│   └── docker-compose.yml    transformers server and vLLM server services
├── configs/
│   ├── .env.example          environment variables to copy into .env
│   └── finetune/             QLoRA config, red-team system prompt, scope allowlist example
├── data/examples/            sample train/eval/probe JSONL for the red-team example
├── models/                   optional local model storage (git-ignored)
└── results/                  benchmark output (JSONL)
```

## Platform notes

- The target is **Linux (Ubuntu 22.04/24.04) with an NVIDIA GPU**. Windows works through **WSL2**.
- macOS has no CUDA. You can edit and read these files on a Mac, but the scripts need the NVIDIA machine.
  (`run_inference.py` will fall back to CPU or Apple `mps` for tiny models, which is only useful for smoke tests.)
