#!/usr/bin/env python3
"""Verify that PyTorch can see and actually use the NVIDIA GPU(s).

    python scripts/verify_gpu.py           # full check + matmul throughput test
    python scripts/verify_gpu.py --quick   # skip the throughput test

Exit code is non-zero if CUDA isn't usable.
"""
import argparse
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip matmul benchmark")
    ap.add_argument("--size", type=int, default=8192, help="matrix size for the matmul test")
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print("FAIL: torch is not installed in this environment (run scripts/setup_env.sh)")
        return 2

    print(f"torch            {torch.__version__}")
    print(f"built for CUDA   {torch.version.cuda}")
    print(f"cuDNN            {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'n/a'}")
    print(f"CUDA available   {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        if torch.version.cuda is None:
            print("\nFAIL: this is a CPU-only torch build. Reinstall with the CUDA index URL, e.g.\n"
                  "  pip install torch --index-url https://download.pytorch.org/whl/cu128")
        else:
            print("\nFAIL: CUDA build present but no usable GPU. Check `nvidia-smi`, the driver version,\n"
                  "and CUDA_VISIBLE_DEVICES.")
        return 1

    n = torch.cuda.device_count()
    print(f"GPU count        {n}")
    arch_list = torch.cuda.get_arch_list()
    print(f"compiled archs   {' '.join(arch_list)}")

    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        cc = f"{p.major}.{p.minor}"
        free, total = torch.cuda.mem_get_info(i)
        print(f"\n[GPU {i}] {p.name}")
        print(f"  compute cap    {cc}  ({p.multi_processor_count} SMs)")
        print(f"  memory         {free / 1024**3:.1f} GiB free / {total / 1024**3:.1f} GiB total")
        with torch.cuda.device(i):
            print(f"  bf16 support   {torch.cuda.is_bf16_supported()}")
        print(f"  FP8 capable    {(p.major, p.minor) >= (8, 9)}")
        print(f"  FlashAttn-2 ok {p.major >= 8}")
        sm = f"sm_{p.major}{p.minor}"
        if arch_list and sm not in arch_list and not any(a.startswith("compute_") for a in arch_list):
            print(f"  WARNING: {sm} not in compiled archs. You may see 'no kernel image' errors; "
                  f"install a newer torch CUDA build.")

        # Basic correctness: run a tiny op on the device
        x = torch.randn(1024, 1024, device=f"cuda:{i}")
        assert torch.isfinite((x @ x).sum()).item(), "non-finite result from GPU matmul"

        if not args.quick:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            s = args.size
            a = torch.randn(s, s, device=f"cuda:{i}", dtype=dtype)
            b = torch.randn(s, s, device=f"cuda:{i}", dtype=dtype)
            for _ in range(3):
                a @ b
            torch.cuda.synchronize(i)
            iters = 20
            t0 = time.perf_counter()
            for _ in range(iters):
                a @ b
            torch.cuda.synchronize(i)
            dt = time.perf_counter() - t0
            tflops = 2 * s**3 * iters / dt / 1e12
            print(f"  matmul {str(dtype).split('.')[-1]:>8}  {tflops:.1f} TFLOPS ({s}x{s})")
            del a, b
            torch.cuda.empty_cache()

    try:
        print(f"\nSDPA flash kernel enabled: {torch.backends.cuda.flash_sdp_enabled()}")
    except AttributeError:
        pass
    try:
        import flash_attn  # noqa: F401
        print(f"flash-attn package: {flash_attn.__version__}")
    except ImportError:
        print("flash-attn package: not installed (optional; --attn sdpa works without it)")
    try:
        import bitsandbytes  # noqa: F401
        print(f"bitsandbytes: {bitsandbytes.__version__}")
    except Exception:
        print("bitsandbytes: not available (needed only for --quant)")

    print("\nOK: GPU is usable from PyTorch.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
