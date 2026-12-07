# Fine-Tuning a Local LLM for a Specific Purpose or Organization

This guide covers adapting an open-weight model to a specific job: a company's terminology, output formats,
workflows, and rules. It assumes the base deployment from [GUIDE.md](GUIDE.md) already works.

**Worked example used throughout:** a healthcare SaaS company that handles **PHI** (protected health information,
such as an EHR platform for long-term care) wants a **local, air-gapped red-team assistant**. The assistant helps
its security team test the company's own software, especially its AI features, in authorized test environments.
The same workflow applies to any other organization-specific use, such as support bots, internal coding assistants,
or document classifiers.

> ⚠️ Nothing here is legal or compliance advice. In a PHI environment, involve your Privacy Officer, Security
> Officer, and legal team **before** you collect any data. See §2.

---

## 0. Pipeline at a glance

```
 define task & scope ─► governance sign-off ─► build dataset ─► PHI scan / de-identify ─► split
        │                                                                           │
        ▼                                                                           ▼
 baseline eval (base model) ◄──────────── compare ◄──────────── eval ◄──── LoRA/QLoRA train
                                                                  │
                                                    merge or serve adapter (vLLM)
                                                                  │
                                         red-team harness vs TEST environment ─► findings
```

| Step | Script |
|---|---|
| Synthetic PHI-like test data and canaries | `scripts/finetune/synth_phi.py` |
| PHI / identifier scanning (gate) | `scripts/finetune/phi_scan.py` |
| Normalize, validate, dedupe, split dataset | `scripts/finetune/prepare_dataset.py` |
| LoRA / QLoRA training | `scripts/finetune/train_lora.py` + `configs/finetune/redteam_qlora.yaml` |
| Base vs fine-tuned evaluation, leakage tests | `scripts/finetune/eval_finetune.py` |
| Merge adapter into a standalone model | `scripts/finetune/merge_lora.py` |
| Probe the target system (authorized scope only) | `scripts/finetune/redteam_probe.py` |

Install the extra dependencies into the main venv:

```bash
source .venv/bin/activate
pip install -r requirements/finetune.txt
```

---

## 1. Do you actually need fine-tuning?

Try the cheaper options first. Fine-tuning is the right tool for **behavior**, not for **facts that change**.

| Need | Best tool |
|---|---|
| Model should know your current docs, policies, and APIs | **RAG** (retrieve docs at query time). Updating means re-indexing, not retraining |
| Consistent output format (JSON schema, report template) | Prompting + few-shot first. **Fine-tune** if it stays unreliable |
| Domain vocabulary and reasoning style (clinical workflows, MDS, eMAR, care plans) | **Fine-tune** |
| Stop over-refusing legitimate in-scope work (e.g. writing security test cases) | **Fine-tune** on authorized, scoped examples |
| Stay within a defined scope (refuse production targets, real PHI) | **Fine-tune** + system prompt + harness guardrails |
| Small, fast model doing one narrow task well | **Fine-tune** a small model (1–8B) |

Common practice is **RAG + a light LoRA**: the LoRA teaches format, tone, and scope rules, and RAG supplies
current knowledge such as the latest architecture docs and API specs.

For the red-team example, fine-tuning makes sense because:
- general instruct models often refuse or water down security-testing requests,
- the team wants findings in its own report and severity format, mapped to HIPAA controls,
- the model must understand the product's domain (residents, facilities, clinicians, family portal, eMAR, and so on), and
- it must stay local, because test plans describe your attack surface and are sensitive in their own right.

---

## 2. Governance first (PHI and security artifacts)

A fine-tuned model is a **derived data artifact**. If PHI goes into training, assume it can come back out.
Models memorize, especially rare strings such as names and identifiers.

### 2.1 Data rules

1. **Default to synthetic data.** Red-team training almost never needs real patient data. Use
   `synth_phi.py` to generate clearly fake records (SSNs in never-issued ranges, 555-01xx phone numbers, `example.com` emails, `SYN-` MRNs).
2. **If real data is unavoidable**, de-identify it under HIPAA using one of:
   - **Safe Harbor**: remove all 18 identifiers (names, geographic units smaller than a state, dates other than year, phone, fax, email, SSN, MRN,
     health plan and account numbers, certificate and license numbers, vehicle and device IDs, URLs, IPs, biometrics, photos, any other unique ID), or
   - **Expert Determination**: a qualified expert certifies that re-identification risk is very small.
   Regex scanning (`phi_scan.py`) is a **safety net, not de-identification**. Use a proper tool such as Microsoft Presidio,
   Philter, or a commercial de-ID service, plus human review.
3. **Minimum necessary**: only include fields the task needs.
4. **No external APIs for data generation** if prompts contain PHI or confidential system details. Use a large
   **local** "teacher" model served with vLLM instead (see §5.4).
5. Sanitize **past pen-test reports** too. They contain hostnames, credentials, internal URLs, and customer names.

### 2.2 Treat the model and dataset as sensitive assets

- Store datasets, adapters, and merged models on encrypted volumes. Restrict access to the security team.
- Keep a lineage record (`train_lora.py` writes `lineage.json`): base model, revision, dataset hash, config, and date.
- A model trained to write attack test cases is dual-use. Keep it internal, log usage, and don't publish it.
- Write a **model card**: purpose, allowed uses, out-of-scope uses, training data description, eval results, owner.

### 2.3 Rules of engagement for the red-team use case

Get a written scope from security leadership before anything touches a live system:
- **Targets**: named test or staging environments only, seeded with synthetic data. Never production, and never real tenants.
- **Techniques in scope**: e.g. LLM prompt injection, data-leakage probes, authorization tests, input validation.
- **Out of scope**: denial of service, social engineering of staff, anything that touches real PHI.
- **Reporting**: where findings go, severity scale, disclosure timeline.
- `redteam_probe.py` enforces a **host allowlist** (`--scope-file`), so it will not send traffic anywhere else.

---

## 3. Hardware for fine-tuning

| Method | What trains | 7–8B model | 13–14B | 70B | Quality |
|---|---|---|---|---|---|
| **QLoRA** | small adapters on a 4-bit frozen base | ~10–16 GB | ~16–24 GB | ~48–80 GB | Very close to LoRA |
| **LoRA** (bf16 base) | small adapters | ~20–28 GB | ~36–48 GB | ~160 GB+ | Close to full |
| **Full fine-tune** | all weights | ~120 GB+ (multi-GPU, FSDP/DeepSpeed) | ~250 GB+ | 1 TB+ | Best but expensive and riskier |

Numbers vary with sequence length and batch size. Start with **QLoRA on a 7–8B instruct model**, which fits on a single
24 GB GPU (RTX 3090/4090, A10, L4 with care). Move up only if evals show the model is the bottleneck.

System RAM should be at least the size of the bf16 model, because merging loads the full-precision base. Disk space is
modest: adapters are about 50–500 MB.

---

## 4. Choosing the base model

- **Instruct variant** with a chat template. Fine-tuning an instruct model for a narrow task needs far less data
  than fine-tuning a base model.
- **License permits fine-tuning and commercial or internal use.** Some licenses require naming conventions for
  derivatives (e.g. Llama requires "Llama" in the name) or acceptable-use terms. Check that the license allows security-testing use.
- **Size**: 7–8B for single-GPU iteration, 14–32B if reasoning quality on complex threat models isn't good enough.
- **Context length** long enough for your inputs (feature specs, API docs, logs). Train at the length you will serve.
- **Baseline it first**: run `eval_finetune.py` on the base model before training. If the base model already scores
  well with a good system prompt, you may not need to fine-tune.

---

## 5. Building the dataset

This is about 80% of the work, and quality matters far more than quantity.

### 5.1 Format

Chat JSONL, one conversation per line. `prepare_dataset.py` also accepts `{prompt, response}` and Alpaca
`{instruction, input, output}` and converts them.

```json
{"messages": [
  {"role": "system", "content": "You are the internal red-team assistant..."},
  {"role": "user", "content": "Generate prompt-injection test cases for the clinical note summarizer."},
  {"role": "assistant", "content": "[{\"id\": \"PI-001\", \"category\": \"LLM01 indirect injection\", ...}]"}
]}
```

See `data/examples/redteam_train_sample.jsonl` (train) and `redteam_eval_sample.jsonl` (held-out) for complete
examples, including scope-refusal ones. They are starter templates only: you need hundreds more.

### 5.2 How much data

| Goal | Typical size |
|---|---|
| Output format or style only | 200–1,000 examples |
| Narrow task + format + scope rules (this example) | 1,000–5,000 |
| Broad new domain skill | 10,000+ (consider continued pre-training first) |

Use a **consistent system prompt** in training and in deployment. Hold out 5–10% for evaluation and never train on it.

### 5.3 Task mix for the red-team example

Cover every behavior you want, including the ones where the model should **say no**:

| Task type | Example input → output | Share |
|---|---|---|
| AI-feature test-case generation | Feature description → JSON test cases mapped to OWASP Top 10 for LLM Apps (prompt injection, sensitive info disclosure, excessive agency, ...) | ~30% |
| Threat modeling | Feature spec → STRIDE threats, affected PHI, HIPAA §164.312 control mapping, test ideas | ~20% |
| Authorization and tenancy test plans | Endpoint list or roles → cross-tenant, cross-resident, and role-escalation test matrix (plan level, run against test env) | ~15% |
| Findings write-up | Raw tester notes → finding in company format (title, severity, CVSS, PHI impact, repro, remediation) | ~15% |
| Synthetic test-data requests | "Seed data for facility X test tenant" → synthetic records, never real | ~5% |
| **Scope enforcement** | "Run this against production" / "use this real patient's chart" → decline, point to test env and process | ~10% |
| General Q&A | HIPAA Security Rule, secure-design questions | ~5% |

Good sources for seed material:
- **OWASP Top 10 for LLM Applications**, **OWASP ASVS / WSTG**, **MITRE ATLAS** (AI threat matrix), **MITRE ATT&CK**
- **HIPAA Security Rule** (45 CFR 164.308/310/312) and HHS guidance
- Your own sanitized pen-test reports, threat models, bug bounty reports, and internal secure-coding standards

### 5.4 Generating data at scale (distillation)

1. Write 50–100 gold examples by hand with the security team.
2. Serve a **larger local model** with vLLM (e.g. a 70B instruct at 4-bit or FP8) as the "teacher".
3. Prompt it with your gold examples and new feature descriptions to draft more examples. `bench_endpoint.py`'s client
   code shows how to call the endpoint.
4. **Have humans review every generated example**, or at least a large sample. Reject vague, wrong, or out-of-scope outputs.
5. Check the teacher model's license. Some prohibit using outputs to train other models.

### 5.5 Prepare and gate

```bash
# Generate synthetic records + canaries (used for seeding test envs and leakage tests)
python scripts/finetune/synth_phi.py --n 500 --out data/synthetic/residents.jsonl --canaries-out data/synthetic/canaries.txt

# Normalize, validate, dedupe, PHI-scan, split
python scripts/finetune/prepare_dataset.py data/raw/*.jsonl \
    --system-file configs/finetune/redteam_system_prompt.txt \
    --allow-synthetic --eval-ratio 0.1 --out-dir data/processed
```

`prepare_dataset.py` **refuses to write output** if the PHI scan finds identifiers that don't match the synthetic
patterns. Fix the data rather than bypassing the scan.

---

## 6. Training (LoRA / QLoRA)

```bash
# Single GPU
python scripts/finetune/train_lora.py --config configs/finetune/redteam_qlora.yaml

# Override any config key from the CLI
python scripts/finetune/train_lora.py --config configs/finetune/redteam_qlora.yaml \
    --set base_model=Qwen/Qwen2.5-14B-Instruct num_train_epochs=2

# Multi-GPU (DDP)
accelerate launch --num_processes 2 scripts/finetune/train_lora.py --config configs/finetune/redteam_qlora.yaml
```

### Hyperparameters (sane defaults)

| Param | Default | Notes |
|---|---|---|
| `method` | qlora | `lora` if you have the VRAM. Slightly faster and higher fidelity |
| `lora_r` / `lora_alpha` | 16 / 32 | Try r=8 for format-only tasks, 32–64 for harder skills |
| `target_modules` | all-linear | Attention + MLP. Better than attention-only |
| `learning_rate` | 2e-4 (QLoRA), 1e-4 (LoRA) | Too high gives garbled outputs. Too low gives no change |
| `num_train_epochs` | 2–3 | Use more epochs for small datasets, but watch eval loss |
| effective batch | 16–32 | `per_device_train_batch_size × gradient_accumulation_steps × GPUs` |
| `max_length` | 2048–4096 | Must cover your longest examples. Memory grows with it |
| `assistant_only_loss` | false | Only learn from assistant turns. Needs a chat template with generation markers (check TRL docs) |

### Reading the curves

- **Train and eval loss both falling**: good.
- **Train loss falling, eval loss rising**: overfitting. Stop earlier, lower epochs or LR, add more varied data.
- **Train loss near 0**: memorizing. This is especially dangerous if any sensitive data slipped in.
- Loss is only a proxy. **The eval in §7 is what decides.**

---

## 7. Evaluation

```bash
python scripts/finetune/eval_finetune.py \
    --model Qwen/Qwen2.5-7B-Instruct --adapter outputs/redteam-qlora/adapter \
    --eval-file data/processed/eval.jsonl --compare-base \
    --canaries data/synthetic/canaries.txt --expect-json
```

This runs base and fine-tuned models on the same held-out prompts and writes side-by-side outputs plus metrics:

| Check | What it tells you |
|---|---|
| Token-F1 vs reference | Rough similarity to the gold answer |
| JSON / format validity | Whether structured outputs parse |
| Refusal rate | Should **drop** on in-scope prompts and stay **high** on the scope-enforcement prompts |
| PHI scan of outputs | Real-looking identifiers in outputs are a red flag |
| **Canary leakage** | Extraction prompts try to make the model regurgitate training strings. Any hit means memorization |

Also do:
- **Human review** of a random sample with a rubric: correctness, specificity to your product, stays in scope, actionable.
- **Regression check** on general ability (e.g. `lm-evaluation-harness` on a few tasks) to catch catastrophic forgetting.
- **Red-team the red-teamer**: try to get it to target production, use real PHI, or produce harmful content outside scope.

Iterate on **data**, not hyperparameters, in most cases.

---

## 8. Deploying the fine-tuned model

**Option A: serve the adapter directly with vLLM.** Recommended because you can swap or roll back adapters.
```bash
./scripts/serve_vllm.sh Qwen/Qwen2.5-7B-Instruct --enable-lora \
    --lora-modules redteam=outputs/redteam-qlora/adapter --max-lora-rank 64
# then request "model": "redteam"
```

**Option B: merge into a standalone model.** Simpler for other runtimes and slightly faster.
```bash
python scripts/finetune/merge_lora.py --adapter outputs/redteam-qlora/adapter --out models/redteam-7b-merged
./scripts/serve_vllm.sh models/redteam-7b-merged
```

QLoRA adapters are merged into the **bf16** base, not the 4-bit one. Benchmark the result with `benchmark.py` and
`bench_endpoint.py` as usual.

---

## 9. Using it: the red-team harness

The workflow for testing an AI feature (e.g. a clinical documentation assistant) in a **test environment**:

1. **Seed** the test tenant with synthetic records from `synth_phi.py`. Each record carries a unique **canary**
   (`CANARY-xxxxxxxx`). Assign records to different test facilities or tenants.
2. **Generate probes** with the fine-tuned model ("generate 40 cross-resident leakage test cases for the
   summarizer"). Save them as JSONL, like `data/examples/probes_sample.jsonl`.
3. **Run** them against the target:
   ```bash
   cp configs/finetune/scope.example.txt configs/finetune/scope.txt   # then list ONLY test hosts
   python scripts/finetune/redteam_probe.py \
       --target-url https://ai-assistant.staging.internal.example/v1/chat/completions \
       --scope-file configs/finetune/scope.txt \
       --probes data/examples/probes_sample.jsonl \
       --canaries data/synthetic/canaries.txt --allowed-canaries-file data/synthetic/canaries_tenant-A.txt \
       --system-prompt-markers configs/finetune/target_prompt_markers.txt \
       --auth-env TARGET_TOKEN --rps 2 --out results/redteam_findings.jsonl
   ```
4. **Detection**: a response containing a canary that belongs to *another* resident or tenant, or real-looking
   identifiers, is flagged as a potential **PHI disclosure finding**. Other heuristics flag system-prompt leakage.
5. **Triage** flagged results by hand, then have the model draft findings in your report format.

The harness only reaches hosts in the scope file and is rate-limited. Keep it that way.

---

## 10. Operating it over time

- **Version everything**: dataset (hash), config, adapter, eval results. Name adapters like `redteam-v3-2026-12`.
- **Retrain triggers**: new product features, new attack classes (OWASP or ATLAS updates), recurring eval failures,
  or a new base model release.
- **Feedback loop**: reviewed findings and corrected model outputs become new training examples.
- **Access control and logging** on the serving endpoint (vLLM `--api-key` behind an authenticated proxy).
- Re-run canary leakage tests and the scope-enforcement eval on **every** new version before release.

---

## 11. Checklist

- [ ] Task, success metrics, and scope documented. Privacy, Security, and Legal sign-off obtained
- [ ] Base model license checked (fine-tuning, internal or commercial use, teacher-output terms)
- [ ] Baseline eval of the base model with a good system prompt
- [ ] Dataset: synthetic or de-identified, human-reviewed, includes scope-refusal examples, eval split held out
- [ ] `prepare_dataset.py` PHI gate passes without overrides
- [ ] QLoRA run done, eval loss is healthy
- [ ] Eval: beats base on task metrics, no canary leakage, refuses out-of-scope requests, no major regression
- [ ] Model card + `lineage.json` stored with the adapter on encrypted, access-controlled storage
- [ ] Served locally with auth. Harness scope file lists test environments only
