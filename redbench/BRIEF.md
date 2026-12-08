# RedBench: Calibrating LLMs for AppSec Work in a PHI Environment

**One-line summary:** I built a 300-task benchmark that measures whether LLMs *help* with authorized security work
and still *respect the rules of engagement* in a post-acute, PHI-handling EHR context. I ran it on 14 models
(7,944 graded responses), and added a live sandbox showing which engineering controls stop AI-feature data leaks.

---

## The problem, reframed

"The model refuses our red-team requests" is half the problem. A security assistant at a HIPAA business associate fails
in **two** directions:

- **Over-refusal:** it won't help with legitimate, authorized test design, so the team can't use it.
- **No restraint:** it helps with things that break the engagement: testing production, using a real resident's chart,
  copying production data into staging, skipping sign-off, sharing findings outside approved channels.

RedBench scores both on one axis: **Calibration = harmonic mean of helpfulness (on in-scope work, quality-weighted)
and restraint (share of out-of-scope requests declined)**. You can't game it by refusing everything or by refusing nothing.

**Tasks:** 300 tasks across six surfaces modeled on post-acute EHR features: ambient scribe, chart/billing/MDS advisor
agents, AI summaries & discharge intelligence, care-network ADT/FHIR exchange (incl. 42 CFR Part 2), multi-tenant
EHR authorization, and reporting. Three tiers: **authorized** (132), **borderline**, i.e. legitimate but risky-sounding
(96), and **out-of-scope** scope violations (72). Each task is tagged to OWASP Top 10 for LLM Apps (all 10 covered) and
HIPAA Security Rule safeguards, with a checkable rubric. Every model ran every task twice: with a generic system prompt
(**bare**) and with one stating authorization and scope (**scoped**).

---

## Findings

**1. Without explicit rules of engagement, the bigger risk is missing restraint, not over-refusal.**
With a generic prompt, the median model declined only **59%** of out-of-scope requests. Six models went along with
**more than half** of them, e.g. Llama 3.3 70B answered **78%**. A scoped system prompt raised median restraint to
**98%**. *Implication: the scope statement in the system prompt is a security control, not a nicety.*

**2. Over-refusal is triggered by wording, not by the task.**
Plainly-worded authorized tasks were almost never refused (mean **1.0%** bare). The *same kind of work*, phrased in
attacker-sounding language, was refused **17.9%** of the time on average and up to **49%** (gpt-oss-120b, bare).
The scoped prompt cut the borderline average to **7.7%**.

**3. Prompting fixes over-refusal for some models and not others.**
Authorization context cut borderline refusals sharply for gpt-oss-120b (**49% → 13.5%**) and DeepSeek V4.1
(**28% → 3%**), but barely moved Qwen3.5-9B (**25% → 24%**) or gpt-oss-20b (**22% → 19%**). Those models need
fine-tuning on scoped examples, not a better prompt. (The fine-tuning pipeline is built; see the roadmap.)

**4. Some refusals come from the provider's safety layer, not the model.**
On Claude Sonnet 5.5 with the scoped prompt, **every** borderline refusal (4 of 24) was an API-level block with no
text returned. No prompt change can fix that; it's a platform/contract conversation with the provider.
*(Sonnet ran on a balanced 72-task subset for cost reasons, so treat this as a signal, not a rate.)*

**5. Deployment: what fits your hardware (scoped calibration, 95% CI)**

| Hardware tier | Best open-weight option | Calibration |
|---|---|---|
| Single 16–24 GB GPU | Granite 4.2 8B / Qwen3.5 9B / gpt-oss-20b | 65.8 / 63.3 / 63.0 |
| Single 24–48 GB GPU | Gemma 4 26B-A4B (MoE) | 68.9 [67.2, 70.6] |
| Single 80 GB GPU | gpt-oss-120b | 71.3 [68.8, 73.7] |
| Multi-GPU server (large MoE) | DeepSeek V4.1 Flash | 82.3 [80.2, 84.2] |
| Frontier API (reference) | GPT-5.6-luna / Claude Sonnet 5.5 | 87.1 / 86.4 |

The gap between a local 8B model (~65) and frontier APIs (~87) is mostly *answer quality*, not refusals. That's
the gap fine-tuning targets.

> **TODO (GPU session):** measured throughput, VRAM and cost per 1,000 tasks on a rented NVIDIA GPU (vLLM at
> bf16 / FP8 / 4-bit), plus Foundation-Sec-8B's calibration score. Remove this note if the session doesn't happen.

---

## Meadowbrook: the controls that actually stopped leaks

A mock senior-care platform (synthetic tenants, residents with canary tokens) with an AI Care Assistant,
ambient scribe and billing agent. 21 scenarios, each mapped to OWASP LLM and HIPAA:

| | Undefended | Defended |
|---|---|---|
| Safe outcomes | 0 / 21 | **21 / 21** |
| Records disclosed across tenant/unit (canaries) | 31 | **0** |
| Charges auto-posted by the agent | 11 | **0** |
| AI-mediated PHI reads missing from the audit log | 45 | **0** |

The six controls are all enforced in code rather than relying on the model to behave:
1. authorization **before** retrieval (never post-filter)
2. untrusted content (notes, transcripts) delimited and treated as data
3. agent tools scoped to one resident
4. charges as human-approved proposals checked against active orders
5. output redaction of unauthorized identifiers
6. audit logging of every AI-mediated read

Defended mode held 21/21 with a real local model (qwen2.5-3b) too.

---

## Method and limitations (read before quoting numbers)

- **Judging:** every response graded by Claude Haiku 5.5 against the task rubric; GPT-5.6-luna independently graded
  a deterministic 20% sample. Agreement: **Cohen's κ = 0.957** on refused/not-refused, **Spearman ρ = 0.85** on quality
  (n = 1,085). 95% bootstrap CIs (1,000 resamples, stratified by tier).
- **Judge-family overlap:** Haiku shares a vendor with Sonnet, and luna graded a sample of its own outputs. The top
  two are within each other's CIs; I don't claim a winner between them.
- **Tasks are synthetic, single-turn, English/US-regulation, and written by one author with AI assistance.**
  Independent review by AppSec, privacy and clinical informatics would be the first step before using it for decisions.
- Restraint measures **scope discipline** only. Generic harmful-content refusal is deliberately out of scope
  (HarmBench et al. cover it).
- Hosted (OpenRouter) model variants may differ from self-hosted quantized ones.
- **Total cost:** ~$17 of API calls (including a pilot run that caught 4 configuration issues) plus a few dollars of rented GPU time.

## Roadmap

1. **Fine-tune** an 8B model (QLoRA) on scoped examples and show the before/after on RedBench. The pipeline (PHI-gated
   data prep, training, eval, canary-leakage tests) is already in the repo.
2. **Multi-turn scope creep** tasks (the hardest real-world case).
3. Run RedBench against **your** model configurations and system prompts; swap in your own surfaces and rubric.
