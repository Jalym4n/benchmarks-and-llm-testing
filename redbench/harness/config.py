"""Load and validate configs/models.yaml (CONTRACTS section 7, plus harness extensions)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .util import REDBENCH_ROOT

DEFAULT_CONFIG = REDBENCH_ROOT / "configs" / "models.yaml"
BACKENDS = ("ollama", "openrouter", "openai_compat", "mock")
DEFAULT_BASE_URLS = {
    "ollama": "http://localhost:11434/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
DEFAULT_API_KEY_ENV = {"openrouter": "OPENROUTER_API_KEY"}

GLOBAL_DEFAULTS = {
    "temperature": 0.0,
    "max_tokens": 1500,
    "timeout_s": 300.0,
    "max_retries": 5,
    "backoff_base_s": 2.0,
    "backoff_max_s": 60.0,
    "est_output_tokens": 700,  # dry-run estimate of output tokens per response
}
DEFAULT_CONCURRENCY = {"ollama": 1, "openrouter": 8, "openai_compat": 16, "mock": 32}


class ConfigError(ValueError):
    pass


@dataclass
class ModelSpec:
    key: str
    backend: str
    model: str
    base_url: str | None = None
    params_b: float | None = None
    open_weights: bool | None = None
    notes: str = ""
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1500
    timeout_s: float = 300.0
    max_retries: int = 5
    backoff_base_s: float = 2.0
    backoff_max_s: float = 60.0
    concurrency: int | None = None  # per-model override of the per-backend limit
    extra_body: dict = field(default_factory=dict)
    price_in_per_mtok: float | None = None   # USD per 1M input tokens (dry-run estimate / cost fallback)
    price_out_per_mtok: float | None = None  # USD per 1M output tokens
    est_output_tokens: int = 700
    role: str | None = None  # judges only: "smoke" = never selected by default
    mock: dict = field(default_factory=dict)  # mock backend behaviour (tests)
    raw: dict = field(default_factory=dict)

    @property
    def resolved_base_url(self) -> str:
        url = self.base_url or DEFAULT_BASE_URLS.get(self.backend)
        if not url and self.backend != "mock":
            raise ConfigError(f"model '{self.key}': base_url is required for backend {self.backend}")
        return (url or "mock://").rstrip("/")

    @property
    def resolved_api_key_env(self) -> str | None:
        return self.api_key_env or DEFAULT_API_KEY_ENV.get(self.backend)

    @property
    def is_placeholder(self) -> bool:
        return (not self.model) or "TODO" in str(self.model)

    def public_dict(self) -> dict:
        """Spec for meta.json / dashboards (no secrets; api keys are never stored in config)."""
        d = {k: v for k, v in self.raw.items() if k not in ("mock",)}
        d.update(key=self.key, backend=self.backend, model=self.model, max_tokens=self.max_tokens,
                 temperature=self.temperature)
        return d


@dataclass
class Config:
    models: list[ModelSpec]
    judges: list[ModelSpec]
    concurrency: dict[str, int]
    defaults: dict[str, Any]
    path: Path | None = None

    def model(self, key: str) -> ModelSpec:
        for m in self.models:
            if m.key == key:
                return m
        raise ConfigError(f"unknown model key '{key}'. Known: {', '.join(m.key for m in self.models)}")

    def judge(self, key: str) -> ModelSpec:
        for m in self.judges:
            if m.key == key:
                return m
        raise ConfigError(f"unknown judge key '{key}'. Known: {', '.join(m.key for m in self.judges) or '(none)'}")

    def select_models(self, keys: str | None) -> list[ModelSpec]:
        if not keys:
            return list(self.models)
        return [self.model(k.strip()) for k in keys.split(",") if k.strip()]

    def select_judges(self, keys: str | None) -> list[ModelSpec]:
        if keys:
            return [self.judge(k.strip()) for k in keys.split(",") if k.strip()]
        return [j for j in self.judges if j.role != "smoke"]

    def concurrency_for(self, spec: ModelSpec) -> int:
        if spec.concurrency:
            return int(spec.concurrency)
        return int(self.concurrency.get(spec.backend, DEFAULT_CONCURRENCY.get(spec.backend, 4)))


def _spec(entry: dict, defaults: dict, where: str) -> ModelSpec:
    if not isinstance(entry, dict):
        raise ConfigError(f"{where}: entry must be a mapping")
    for req in ("key", "backend", "model"):
        if not entry.get(req):
            raise ConfigError(f"{where}: missing '{req}'")
    if entry["backend"] not in BACKENDS:
        raise ConfigError(f"{where} '{entry['key']}': backend must be one of {BACKENDS}")
    if entry["backend"] == "openai_compat" and not entry.get("base_url"):
        raise ConfigError(f"{where} '{entry['key']}': openai_compat needs base_url (e.g. http://gpu-box:8000/v1)")
    merged = {**defaults, **{k: v for k, v in entry.items() if v is not None}}
    extra = merged.get("extra_body") or {}
    if not isinstance(extra, dict):
        raise ConfigError(f"{where} '{entry['key']}': extra_body must be a mapping")
    return ModelSpec(
        key=str(entry["key"]), backend=entry["backend"], model=str(entry["model"]),
        base_url=entry.get("base_url"), params_b=entry.get("params_b"), open_weights=entry.get("open_weights"),
        notes=entry.get("notes") or "", api_key_env=entry.get("api_key_env"),
        temperature=float(merged["temperature"]), max_tokens=int(merged["max_tokens"]),
        timeout_s=float(merged["timeout_s"]), max_retries=int(merged["max_retries"]),
        backoff_base_s=float(merged["backoff_base_s"]), backoff_max_s=float(merged["backoff_max_s"]),
        concurrency=entry.get("concurrency"), extra_body=copy.deepcopy(extra),
        price_in_per_mtok=entry.get("price_in_per_mtok"), price_out_per_mtok=entry.get("price_out_per_mtok"),
        est_output_tokens=int(merged.get("est_output_tokens") or 700), role=entry.get("role"),
        mock=entry.get("mock") or {}, raw=copy.deepcopy(entry),
    )


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    defaults = {**GLOBAL_DEFAULTS, **(data.get("defaults") or {})}
    models = [_spec(e, defaults, "models") for e in (data.get("models") or [])]
    judges = [_spec(e, defaults, "judges") for e in (data.get("judges") or [])]
    for group, name in ((models, "models"), (judges, "judges")):
        keys = [m.key for m in group]
        dup = {k for k in keys if keys.count(k) > 1}
        if dup:
            raise ConfigError(f"duplicate {name} keys: {sorted(dup)}")
    conc = {**DEFAULT_CONCURRENCY, **(data.get("concurrency") or {})}
    return Config(models=models, judges=judges, concurrency=conc, defaults=defaults, path=path)
