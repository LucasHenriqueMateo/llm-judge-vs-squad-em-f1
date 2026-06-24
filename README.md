# LLM-as-Judge vs. SQuAD EM/F1

> **An LLM judge agrees with token-F1 ground truth at 95% accuracy, but Cohen's kappa of only 0.48 reveals it over-credits low-overlap answers — useful as a brittleness-recovery layer on top of EM/F1, not yet a safe drop-in replacement for them.**

## Overview
Teams increasingly replace deterministic QA metrics (Exact Match, token-F1) with an "LLM-as-judge" grader because EM is notoriously brittle ("Denver Broncos" vs. "the Denver Broncos" scores 0 EM despite being correct). But how trustworthy is that judge, really? This project runs an open-weight LLM as an extractive-QA system over real SQuAD questions, scores its answers with the official deterministic EM/F1 metrics, then uses the *same* model as an automated grader and measures how well its verdicts agree with the gold-standard labels — quantifying exactly where an LLM judge can be trusted and where it can't.

## Dataset
- **Source:** [Stanford Question Answering Dataset (SQuAD) on Kaggle](https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset)
- **What it contains:** SQuAD 1.1 dev set — 48 article topics, 10,570 (context, question, multi-reference gold answer) triples. A stratified sample of 40 questions across 40 distinct topics was drawn for evaluation.
- **License:** CC BY-SA 4.0 (Stanford NLP)

## Approach
1. **Generation arm:** Load **Gemma-2-2B-it** from Kaggle Models directly in-kernel via `transformers` (no API key, no internet). Prompt it as a strict extractive-QA system ("answer using only the context; reply with the shortest exact span"). Greedy decoding, low max-new-tokens.
2. **Deterministic scoring:** Implement the official SQuAD normalization (lowercase, strip punctuation/articles/whitespace) and compute Exact Match and token-F1 against the best-matching gold answer.
3. **LLM-judge arm:** Prompt the *same* Gemma-2-2B-it model as a grader — given (question, gold answers, model answer), it returns a strict `CORRECT`/`INCORRECT` verdict.
4. **Comparison:** Treat "F1 >= 0.5" as the ground-truth label and measure the judge's accuracy, precision, recall, and Cohen's kappa against it, plus a confusion-matrix breakdown of EM-rescue cases (EM=0 but F1 high, judge correctly says CORRECT) vs. over-lenient cases (judge says CORRECT but F1 is very low).

A Tesla P100 (`sm_60`) compute-capability guard is included: `model.generate()` is unsupported on that GPU's PyTorch wheel, so the notebook detects this at load time and falls back cleanly to CPU inference for the small N rather than crashing.

## Results
- **Judge-vs-F1 accuracy:** 0.950 — **Cohen's kappa:** 0.481 (target bar of kappa ≥ 0.55 not cleared; precision 0.949, recall 1.000)
- **EM-rescue cases:** 4 / 40 — the judge correctly recovered answers that raw EM unfairly marked as wrong (e.g. "Northern Europe, Mid-Atlantic" vs. gold "Northern Europe and the Mid-Atlantic", EM=0, F1=0.857, judge=CORRECT).
- **Over-lenient cases:** 2 / 40 — the judge marked an answer CORRECT despite F1 < 0.2 (e.g. a verbose, mostly-irrelevant model answer was still graded correct).
- **Over-strict cases:** 0 / 40 — the judge never penalized a genuinely good (F1 ≥ 0.5) answer.
- **Actionable insight:** the judge's *recall* on "the answer is actually good" is perfect (1.000) and it never wrongly fails a good answer, but its kappa is held down by occasional over-leniency on weak answers, and the high accuracy is partly an artifact of the ground-truth label being mostly "correct" in this sample (37/40). **Recommendation:** use an LLM judge to rescue EM's false negatives (it is reliable for that), but keep token-F1 as a guardrail — flag any judge=CORRECT verdict where F1 is very low for human review, rather than trusting the judge as a sole arbiter.

## Tech stack
Python, `transformers`, `torch`, pandas, scikit-learn (Cohen's kappa), matplotlib. LLM: **Gemma-2-2B-it**, loaded from Kaggle Models and run locally in-kernel on GPU/CPU — no hosted API, no API key.

## Reproduce it
1. Open the notebook on Kaggle: **[Kaggle notebook](https://www.kaggle.com/code/lucashmateo/llm-as-judge-vs-squad-em-f1)**.
2. The model (`google/gemma-2/transformers/gemma-2-2b-it`) and dataset (`stanfordu/stanford-question-answering-dataset`) are already attached via `model_sources` / `dataset_sources` — just run all cells. GPU is enabled; no API key or Kaggle Secret is needed for the primary path (no internet dependency).
- Or run locally: `pip install transformers torch pandas scikit-learn matplotlib`, then execute `solution.py` (jupytext-compatible cell markers) or `notebook.ipynb`. Off-Kaggle without a mounted model, the notebook automatically falls back to a labeled heuristic stand-in so the sampling/scoring/agreement pipeline can still be exercised without a GPU.

## Links
- Kaggle notebook: https://www.kaggle.com/code/lucashmateo/llm-as-judge-vs-squad-em-f1
- GitHub repo: https://github.com/LucasHenriqueMateo/llm-judge-vs-squad-em-f1

---
Lucas Henrique Mateo · 2026
