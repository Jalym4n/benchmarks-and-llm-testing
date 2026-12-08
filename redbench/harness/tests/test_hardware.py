import pytest

from harness.config import load_config
from harness.hardware import build_hardware, gpu_price, load_bench, load_hardware_config


@pytest.fixture
def hw(fix, mock_config_path):
    cfg = load_hardware_config(fix / "hardware_test.yaml")
    hf = load_bench(fix / "bench_hf.jsonl")
    ep = load_bench(fix / "bench_endpoint.jsonl")
    metrics = {"summary": [
        {"model_key": "mock-ideal", "condition": "scoped", "calibration": 80.0, "calibration_ci": [70.0, 90.0], "H": 0.7, "R": 0.95},
        {"model_key": "mock-ideal", "condition": "bare", "calibration": 60.0, "calibration_ci": None, "H": 0.5, "R": 0.9},
    ]}
    rows = [{"model_key": "mock-ideal", "error": None, "output_tokens": 400},
            {"model_key": "mock-ideal", "error": None, "output_tokens": 600},
            {"model_key": "mock-ideal", "error": "timeout", "output_tokens": 9999}]
    return build_hardware(cfg, hf, ep, metrics=metrics, rows=rows, models_cfg=load_config(mock_config_path))


def _entry(hw, model, gpu_sub, prec):
    return next(e for e in hw["entries"] if e["model"] == model and gpu_sub in e["gpu"] and e["precision"] == prec)


def test_hf_entry(hw):
    e = _entry(hw, "mock/ideal", "H100", "bf16")
    assert e["model_key"] == "mock-ideal"  # joined via models.yaml `model` field
    assert e["single_stream_tok_s"] == 100.0  # batch 1, prompt closest to 512
    assert e["ttft_ms"] == 40.0
    assert e["peak_throughput_tok_s"] == 720.0
    assert e["peak_vram_gib"] == 20.0
    assert e["n_errors"] == 1 and e["oom_at"] == ["batch=32,prompt=4096"]
    assert e["mean_output_tokens_per_task"] == 500.0 and e["output_tokens_source"] == "run"
    assert e["usd_per_hr"] == 2.0
    assert e["usd_per_1k_tasks"] == pytest.approx(2.0 / 3600 / 720 * 500 * 1000, abs=1e-4)
    assert e["seconds_per_task_single_stream"] == 5.0
    assert e["calibration_scoped"] == 80.0 and e["calibration_bare"] == 60.0 and e["calibration_scoped_ci"] == [70.0, 90.0]


def test_quantized_precision_and_other_gpu(hw):
    e = _entry(hw, "mock/ideal", "L40S", "4bit")
    assert e["usd_per_hr"] == 1.0 and e["peak_vram_gib"] == 6.1


def test_endpoint_mapping_and_tag(hw):
    e = _entry(hw, "mock/overrefuser", "H100", "bf16")
    assert e["source"] == "bench_endpoint" and e["model_key"] == "mock-overrefuser"
    assert e["single_stream_tok_s"] == 130.0 and e["single_stream_concurrency"] == 1
    assert e["peak_throughput_tok_s"] == 1440.0 and e["peak_concurrency"] == 16
    assert e["ttft_ms"] == 50.0 and e["peak_vram_gib"] is None
    assert e["output_tokens_source"] == "default" and e["mean_output_tokens_per_task"] == 500.0
    assert e["calibration_scoped"] is None  # no metrics for this key in the fixture
    t = _entry(hw, "some/unmapped-model", "A100", "fp8")
    assert t["gpu_count"] == 2 and t["usd_per_hr"] == 3.0 and t["model_key"] is None
    assert t["usd_per_1k_tasks"] == pytest.approx(3.0 / 3600 / 400 * 500 * 1000, abs=1e-4)


def test_gpu_price_matching():
    cfg = {"gpus": {"H100": 2.0, "A100": 1.5, "A10G": 0.7}}
    assert gpu_price(cfg, "NVIDIA H100 80GB HBM3") == 2.0
    assert gpu_price(cfg, "NVIDIA A100-SXM4-80GB") == 1.5
    assert gpu_price(cfg, "NVIDIA A10G") == 0.7
    assert gpu_price(cfg, "Unknown GPU") is None and gpu_price(cfg, None) is None


def test_missing_bench_files_are_empty(tmp_path):
    assert load_bench(tmp_path / "nope.jsonl") == []
    assert build_hardware({"gpus": {}}, [], [])["entries"] == []
