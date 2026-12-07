#!/usr/bin/env bash
# Host pre-flight check for local LLM deployment. Read-only, safe to run anytime.
set -u

ok()   { printf '  \033[32m[ok]\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m[warn]\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m[fail]\033[0m %s\n' "$*"; }
section() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

section "OS"
uname -srm
if [ -f /etc/os-release ]; then . /etc/os-release; echo "  $PRETTY_NAME"; fi
if grep -qi microsoft /proc/version 2>/dev/null; then warn "Running under WSL2: driver must be installed on Windows, not inside WSL"; fi
[ "$(uname -s)" = "Darwin" ] && bad "macOS has no CUDA support. Run this on the NVIDIA Linux machine"

section "CPU / RAM"
if have nproc; then echo "  CPU threads: $(nproc)"; fi
if have free; then free -h | sed 's/^/  /'; fi

section "Disk (model cache)"
CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$CACHE" 2>/dev/null
df -h "$CACHE" | sed 's/^/  /'
avail_gb=$(df -Pk "$CACHE" | awk 'NR==2 {print int($4/1024/1024)}')
if [ "${avail_gb:-0}" -lt 100 ]; then warn "Only ${avail_gb} GB free at $CACHE. Large models need 15-150+ GB each"; else ok "${avail_gb} GB free at $CACHE"; fi

section "NVIDIA driver / GPUs"
if have nvidia-smi; then
  if nvidia-smi >/dev/null 2>&1; then
    ok "nvidia-smi works"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap,pcie.link.gen.max,power.limit --format=csv 2>/dev/null | sed 's/^/  /' \
      || nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | sed 's/^/  /'
    cuda_max=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
    echo "  Max CUDA runtime supported by driver: ${cuda_max:-unknown}"
    echo "  GPU topology:"; nvidia-smi topo -m 2>/dev/null | sed 's/^/    /' | head -20
    pm=$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader 2>/dev/null | sort -u | tr '\n' ' ')
    [ -n "$pm" ] && echo "  Persistence mode: $pm (enable on servers: sudo nvidia-smi -pm 1)"
  else
    bad "nvidia-smi present but failed. Driver not loaded (reboot? Secure Boot?)"
  fi
else
  bad "nvidia-smi not found. Install the NVIDIA driver (see GUIDE.md section 3)"
fi

section "CUDA toolkit (optional, only for compiling extensions)"
if have nvcc; then nvcc --version | tail -2 | sed 's/^/  /'; else echo "  nvcc not installed (fine for pip-installed PyTorch)"; fi

section "Python"
for py in python3 python3.12 python3.11 python3.10; do
  v=$("$py" --version 2>/dev/null) && echo "  $py -> $v"
done
have uv && echo "  uv available: $(uv --version)"

section "PyTorch (if installed in current env)"
python3 - <<'PY' 2>/dev/null || echo "  torch not installed in this environment"
import torch
print(f"  torch {torch.__version__}  cuda build: {torch.version.cuda}  cuda available: {torch.cuda.is_available()}")
PY

section "Docker GPU support (optional)"
if have docker; then
  if docker info 2>/dev/null | grep -qi nvidia; then ok "NVIDIA runtime registered with Docker"
  else warn "Docker found but NVIDIA runtime not detected. Install NVIDIA Container Toolkit"; fi
else
  echo "  docker not installed"
fi
echo
