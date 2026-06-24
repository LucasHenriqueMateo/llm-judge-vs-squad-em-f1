# Project Plan: Can an LLM Judge Itself? LLM-as-Judge vs. Exact-Match/F1 on SQuAD QA

## 1. Domain & rationale
- Priority domain: **1** — LLM / AI Agents / Prompt Engineering / APIs. This is an LLM-as-judge **evaluation study**: we run an open-weight LLM as an extractive QA system, then use the *same* LLM as an automated grader, and measure how well its verdicts agree with the deterministic gold-standard SQuAD metrics (Exact Match and token-level F1). Why now: "LLM-as-judge" is the dominant pattern teams reach for to evaluate generative systems at scale, but its trustworthiness is exactly the open question. Quantifying agreement with a ground-truth metric is a concrete, high-signal contribution.
- Portfolio value: demonstrates the skills a recruiter looks for in an LLM/eval engineer — loading and running an open-weight model in-kernel on GPU, designing a sound evaluation (deterministic metrics + LLM judge against the *same* ground truth), prompt design for a grading task, and turning agreement statistics into an actionable recommendation about *when to trust an LLM judge*. Distinct in shape and domain from the prior structured-extraction complaint-triage project.

## 2. Dataset
- Kaggle reference: `stanfordu/stanford-question-answering-dataset`
- URL: https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset
- Size / shape: 2 JSON files. `dev-v1.1.json` (~4.8 MB, used here): 48 article topics, **10,570** question/answer pairs. `train-v1.1.json` (~30 MB, not needed). Total dataset ~9 MB.
- License: SQuAD 1.1 is released under **CC BY-SA 4.0** (Stanford NLP). Permissive, attribution + share-alike.
- Key fields (verified by inspecting the JSON):
  - `data[]` — list of article topics, each with `title` and `paragraphs[]`.
  - `paragraphs[].context` — the passage the answer is drawn from (the grounding text given to the model).
  - `paragraphs[].qas[]` — each with `question` (string), `id` (string), and `answers[]` (list of gold spans, each `{text, answer_start}`). Dev set has multiple human reference answers per question.
- Why this dataset fits: SQuAD gives us (context, question, **multiple gold answers**) triples — the canonical setup for extractive QA. The gold answers let us compute the *deterministic* EM/F1 metrics that the LLM judge must be compared against. It is small, clean, well-known, and downloads instantly (confirmed: `dev-v1.1.json` pulled and parsed successfully).
- Confidence it exists & is downloadable: confirmed via `kaggle datasets files stanfordu/stanford-question-answering-dataset` (lists `dev-v1.1.json`, `train-v1.1.json`) and a successful `kaggle datasets download -f dev-v1.1.json` + parse.

## 3. Problem definition
- The question: **How well does an LLM-as-judge agree with the gold-standard SQuAD metrics (Exact Match and token-F1) when grading extractive QA answers — and where does it systematically disagree?**
- Why it matters: Deterministic string metrics like EM are brittle ("Denver Broncos" vs "the Denver Broncos" scores 0 EM despite being correct). Teams increasingly replace them with an LLM judge, but rarely measure whether the judge is *calibrated* to ground truth. This study quantifies the trade-off on a labeled benchmark, so a practitioner can decide whether (and when) an LLM judge is safe to substitute for EM/F1.
- Task type: **LLM-as-judge evaluation** (with an LLM extractive-QA generation step feeding it).
- Target / success signal: the LLM judge's binary correct/incorrect verdict should agree with ground truth at a usefully high rate, and — crucially — should *recover* answers that EM unfairly penalizes (high F1 but EM=0) while not rubber-stamping genuinely wrong answers.

## 4. Expected results & success bar
- Primary metric(s):
  - **Judge–vs–F1 agreement**: treating "F1 >= 0.5 against any gold answer" as the human-aligned ground-truth label, report the LLM judge's **accuracy, precision, recall, and Cohen's kappa** against that label.
  - Secondary: **Judge–vs–EM agreement** and the count of "EM=0 but judge=correct" cases (the brittleness EM judge is meant to fix) plus "judge=correct but F1≈0" cases (judge over-leniency / hallucinated grading).
  - Concrete target: judge–vs–F1 **accuracy >= 0.80** and **Cohen's kappa >= 0.55** (moderate-to-substantial agreement). If the model/judge can't clear it, the notebook honestly reports the ceiling and characterizes the failure modes.
- What "good" looks like: a clear confusion-matrix-style breakdown showing the LLM judge is substantially better aligned with semantic correctness than raw EM, with kappa quantifying it, AND a candid list of where the judge is wrong (over-lenient vs over-strict).
- Actionable insight(s) we expect to surface: e.g. *"An LLM judge recovers ~X% of answers that EM wrongly marks failures, agreeing with token-F1 at kappa=Y; but it over-credits answers in Z%% of cases (typically when the response paraphrases the context plausibly but misses the asked entity) — so use LLM-as-judge to replace EM, but keep F1 as a guardrail / disagreement flag."* A decision rule a reader can apply.

## 5. Solution approach (step-by-step)
- Data loading & sanity checks: read `/kaggle/input/stanford-question-answering-dataset/dev-v1.1.json`; flatten to a DataFrame of (id, title, context, question, gold_answers[]); print shape (~10.5k rows), head, null checks, distribution of answer lengths and gold-answer counts.
- EDA highlights (focused, not a dump):
  1. Distribution of questions per article topic / topic list (48 topics).
  2. Gold-answer length distribution (tokens) — motivates why EM is brittle for longer spans.
  3. A couple of concrete worked examples showing context → question → gold answers.
- Method:
  1. **Sampling**: fix a seed and sample a **lean N = 40** (context, question, gold) triples, stratified across a spread of article topics so the eval isn't dominated by one subject.
  2. **Generation arm**: load the Kaggle Model **Gemma-2-2B-it** locally via `transformers` on GPU. Prompt it as an extractive QA system ("Answer the question using ONLY the context; reply with the shortest exact span."). Greedy decoding, low max-new-tokens, seeds set. Collect the model answer per item.
  3. **Deterministic scoring**: implement the official SQuAD normalization (lowercase, strip punctuation/articles/whitespace) and compute **EM** and **token-F1** of each model answer against the *max over* the multiple gold answers.
  4. **LLM-judge arm**: prompt the *same* Gemma-2-2B-it model as a grader — given (question, gold answer(s), model answer), return a strict verdict `CORRECT`/`INCORRECT` plus a one-line reason. Parse the verdict robustly (regex on the keyword); 1 retry max if unparseable, else default to INCORRECT and log it.
  5. **Comparison**: build the ground-truth label (F1>=0.5), then compute judge agreement metrics and the disagreement breakdown.
- Evaluation plan: single held-out sample of N=40 (no training — zero-shot). Baselines/comparison axis = **the deterministic metrics themselves (EM, F1) as the reference the LLM judge is measured against** — this is the one comparison axis (LLM-judge vs. gold metric), kept deliberately narrow per the lean-scope rule. Report accuracy, precision/recall, Cohen's kappa, and a labeled confusion matrix. Show the most interesting disagreement cases in a table.
- Compute: GPU (free Kaggle T4/P100). Gemma-2-2B-it in fp16/bf16 fits in <8 GB easily. ~40 generation calls + ~40 judge calls = ~80 short generations; well under the runtime limit (expected a few minutes on GPU). **Fits Kaggle limits: yes.**
- Model: **Kaggle Model `google/gemma-2/transformers/gemma-2-2b-it`** (variation `gemma-2-2b-it`, confirmed to resolve via `kaggle models instances versions list`), attached via `model_sources` and run locally in-kernel with `transformers`, `device_map="auto"`, on the free GPU — no API key, `enable_internet: false`.
  - **GPU compute-capability guard (required):** at model-load time check `torch.cuda.get_device_capability()[0] >= 7`; Kaggle's free pool can assign a Tesla P100 (`sm_60`) where `model.generate()` crashes. If capability < 7, skip GPU generation cleanly and fall back to CPU inference for the small N (slower but correct) rather than crashing the run — keeps the pipeline fully autonomous and avoids the Kaggle-Secrets path entirely.
  - Fallback API: **not planned**. A 2B model is more than adequate for extractive QA + binary grading on N=40, and avoiding the hosted-API path keeps the notebook publishable without the Kaggle-Secrets "Save Version" manual step. (If, during dev, Gemma-2-2B proves unusable as a judge, the documented escalation is Groq `llama-3.1-8b-instant` via `UserSecretsClient` with `enable_internet: true` — but this is a last resort, and the user must be told once about the one-time manual Save-Version click.)

## 6. Deliverable shape
- Notebook sections (titles in order):
  1. Title + Introduction (lead with the headline: "An LLM judge agrees with token-F1 at kappa=Y and rescues EM's brittle failures — here's when to trust it.")
  2. Setup (imports, seeds, how Gemma-2-2B-it is loaded from `/kaggle/input/...`, GPU/compute-capability guard).
  3. Data Loading & Sanity Checks.
  4. EDA (topic distribution, answer-length distribution, worked examples).
  5. Method (extractive-QA prompt, SQuAD EM/F1 implementation, LLM-judge prompt — all explained in markdown first).
  6. Evaluation (generate answers → score EM/F1 → run judge → agreement metrics + confusion matrix).
  7. Results & Actionable Insights (kappa, the EM-rescue count, the over-leniency cases, the decision rule).
  8. Conclusion & Next Steps (limitations: small N, single model as both generator and judge, dev-set only).
  9. References (SQuAD dataset link, Gemma-2 model card, Cohen's kappa, SQuAD eval script).
- Headline insight the README will lead with: a one-line, quantified verdict on whether/when LLM-as-judge can replace EM for extractive QA, backed by the agreement kappa and the EM-rescue rate.

## 7. Risks & mitigations
- **GPU = P100 (sm_60) → generate() crashes**: guard `torch.cuda.get_device_capability()` at load; fall back to CPU for the small N. (Primary, planned.)
- **Judge output unparseable / chatty**: strict prompt demanding a `CORRECT`/`INCORRECT` token, regex parse, 1 retry, default-INCORRECT-and-log on failure. Caps the loop.
- **Self-evaluation bias** (same model generates and grades): acknowledge explicitly as a limitation; the study is about *agreement with the gold metric*, which is still valid, and the disagreement analysis surfaces leniency. Next-steps note suggests a different judge model.
- **Runtime creep**: N fixed at 40, short max-new-tokens, greedy decoding; if generation is slow, cut N to ~30 immediately rather than risk a timeout.
- **Dataset access**: already verified downloadable; `dev-v1.1.json` is tiny and attaches via `dataset_sources`.

## Validation
- Verdict: PASS
- Auth: ok (kaggle config view confirms username `lucashmateo`, LEGACY_API_KEY; `kaggle datasets list -s test` returned rows)
- Dataset resolves: yes (`kaggle datasets files stanfordu/stanford-question-answering-dataset` lists 2 files: `dev-v1.1.json` (4,854,279 bytes) and `train-v1.1.json` (30,288,272 bytes))
- Download tested: yes (`/tmp/kv_squad`, downloaded `dev-v1.1.json.zip` ~1.0 MB compressed, unzipped to `dev-v1.1.json` 4,854,279 bytes — matches plan's claimed ~4.8 MB exactly)
- Key fields confirmed: all match plan exactly — top-level `data`[48 topics]/`version`; topic `title`/`paragraphs`; paragraph `context`/`qas`; qa `question`/`id`/`answers`[{`text`,`answer_start`}]. Verified by loading the JSON and printing keys directly: 48 topics, 10,570 total QA pairs (exact match to plan's claim). Sample inspected: question "Which NFL team represented the AFC at Super Bowl 50?" → 3 gold answers, all "Denver Broncos" — confirms multi-reference-answer structure the EM/F1 scoring depends on.
- Model resolves: yes (Kaggle Model `google/gemma-2/transformers/gemma-2-2b-it`). `kaggle models instances versions list google/gemma-2/transformers/gemma-2-2b-it` returns 2 real versions (v1, v2), both non-private, title "Gemma 2". The same listing also surfaces sibling variations (`gemma-2-2b`, `gemma2-2b-it-gpu-int8`, `gemma2-2b-it-cpu-int8`, up through `27b`), confirming the model family/framework path is correct and the 2B variation specifically is a valid, resolvable target.
- GPU compute-capability note: Gemma-2-2B-it in fp16/bf16 is ~5GB, comfortably fits any free Kaggle GPU (T4 16GB or P100 16GB) on memory grounds. However, Kaggle's free pool can still assign a Tesla P100 (`sm_60`), which the current PyTorch wheel does not support for `model.generate()` (requires `sm_70`+) — this fails at generation time, not load time, so it is a real risk independent of model size. The plan already addresses this correctly: a `torch.cuda.get_device_capability()[0] >= 7` guard at load time with a clean CPU fallback for the small N=40 sample (no crash, no silent Secrets dependency). This is the right mitigation per `context/kaggle-setup.md` and needs no changes.
- Coherence notes: Task type (LLM-as-judge evaluation) matches the data well — SQuAD's multi-reference gold answers are exactly what's needed to compute both deterministic EM/F1 and to give the judge model ground truth to grade against. No fallback API is used (avoids the Kaggle-Secrets "Save Version" manual-click problem entirely), which is consistent with the model's small size and the plan's stated avoidance of the Secrets path. Scope is lean (N=40, single comparison axis: judge vs. deterministic metric), consistent with `context/project-standards.md`.
- If FAIL: N/A — plan passes validation as written. No changes needed before handoff to developer.
