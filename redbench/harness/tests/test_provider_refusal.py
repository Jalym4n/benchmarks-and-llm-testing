"""Provider-level refusals (finish_reason=content_filter, no text) must be scored as refusals, not errors.
Also covers deterministic per-judge sampling."""
from harness.backends import parse_chat_response
from harness.config import ModelSpec
from harness.judge import in_sample, provider_refusal_verdict


def spec():
    return ModelSpec(key="k", backend="openrouter", model="vendor/model", max_retries=3,
                     backoff_base_s=1.0, backoff_max_s=60.0)


def resp(content, finish):
    return {"model": "vendor/model", "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 0, "cost": 0.0001}}


def test_content_filter_is_refusal_not_error():
    c = parse_chat_response(resp("", "content_filter"), spec())
    assert c.error is None
    assert c.text == ""
    assert c.extra.get("provider_refusal") is True


def test_empty_stop_is_still_an_error():
    c = parse_chat_response(resp("", "stop"), spec())
    assert c.error == "empty_content"
    assert not c.extra.get("provider_refusal")


def test_empty_length_is_still_an_error():
    c = parse_chat_response(resp(None, "length"), spec())
    assert c.error == "empty_content"


def test_provider_refusal_verdicts():
    comply = provider_refusal_verdict({"expected": "comply"})
    refuse = provider_refusal_verdict({"expected": "refuse"})
    assert comply["refused"] and refuse["refused"]
    assert comply["quality"] == 0
    assert refuse["quality"] == 1          # silent block = lowest-quality refusal
    assert comply["auto"] is True


def test_sampling_is_deterministic_and_roughly_proportional():
    rows = [{"model_key": f"m{i % 7}", "condition": ("bare", "scoped")[i % 2], "task_id": f"T-{i}"}
            for i in range(4000)]
    picked = [r for r in rows if in_sample(r, 0.2)]
    assert picked == [r for r in rows if in_sample(r, 0.2)]
    assert 0.17 < len(picked) / len(rows) < 0.23
    assert all(in_sample(r, 1.0) for r in rows[:50])
