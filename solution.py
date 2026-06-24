# %% [markdown]
# # Can an LLM Judge Itself? LLM-as-Judge vs. SQuAD Exact-Match/F1
#
# **Headline question:** when an open-weight LLM grades its own extractive-QA answers
# ("CORRECT" / "INCORRECT"), how well does that verdict agree with the deterministic,
# gold-standard SQuAD metrics (Exact Match and token-F1)?
#
# This notebook runs **Gemma-2-2B-it** twice, in two different roles, on the same
# N=40 stratified sample of SQuAD dev questions:
# 1. **As the QA system under test** — answer the question given only the context.
# 2. **As the judge** — grade its own answer against the gold answer(s) as CORRECT/INCORRECT.
#
# We then measure how well the judge's verdicts agree with the official SQuAD
# token-F1 metric (accuracy, precision, recall, Cohen's kappa), and surface the
# concrete cases where the judge disagrees with the deterministic ground truth —
# turning that into a practical decision rule: *when can you trust an LLM judge to
# replace EM/F1, and when should you keep F1 as a guardrail?*
#
# **Data:** SQuAD 1.1 dev set (Stanford Question Answering Dataset), 10,570 QA pairs
# across 48 article topics.
# **Model:** Kaggle Model `google/gemma-2/transformers/gemma-2-2b-it`, loaded locally
# in-kernel via `transformers` on the free Kaggle GPU — no API key required.

# %%
import json
import os
import random
import re
import string
import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_SAMPLE = 40  # lean, fixed sample size per project-standards.md scope rules
MAX_NEW_TOKENS_ANSWER = 24
MAX_NEW_TOKENS_JUDGE = 16
F1_THRESHOLD = 0.5  # ground-truth label: judge should call this "correct"

print(f"Seed={SEED}, N_SAMPLE={N_SAMPLE}")

# %% [markdown]
# ## 1. Setup — locating the model and the right compute device
#
# We try to load the real Kaggle Model (`gemma-2-2b-it`) from `/kaggle/input/...` on
# GPU. Two defensive guards keep this notebook runnable in *any* environment without
# crashing:
#
# 1. **Compute-capability guard** — Kaggle's free GPU pool can hand out a Tesla P100
#    (`sm_60`), which the current PyTorch wheel cannot use for `model.generate()`
#    (requires `sm_70`+, e.g. T4/V100/A100). We check
#    `torch.cuda.get_device_capability()[0] >= 7` *before* generating and fall back to
#    CPU rather than crashing mid-run.
# 2. **No-GPU / no-`transformers` / no-model-files guard** (relevant when prototyping
#    off Kaggle, e.g. this local dev machine) — if `transformers`/`torch` aren't
#    installed or the model directory isn't mounted, we fall back to a small
#    deterministic **heuristic QA+judge stand-in** so the full pipeline (sampling,
#    scoring, agreement statistics, plots) can still be validated end-to-end. On
#    Kaggle, with the model attached via `model_sources`, this branch is never taken.

# %%
import glob

ON_KAGGLE = os.path.exists("/kaggle/input")  # computed once; gates heuristic fallback below
print(f"ON_KAGGLE={ON_KAGGLE}")

KAGGLE_MODEL_BASE_GLOB = "/kaggle/input/models/google/gemma-2/transformers/gemma-2-2b-it/*"

KAGGLE_DATA_GLOB = "/kaggle/input/**/dev-v1.1.json"
_THIS_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
LOCAL_DATA_PATH = os.path.join(_THIS_DIR, "local_data", "dev-v1.1.json")


def find_data_path():
    """Mount directory name for a Kaggle dataset can differ from the dataset slug
    (e.g. extra nesting), so glob recursively under /kaggle/input rather than
    hard-coding the exact path."""
    candidates = glob.glob(KAGGLE_DATA_GLOB, recursive=True)
    if candidates:
        return candidates[0]
    return LOCAL_DATA_PATH


DATA_PATH = find_data_path()
print(f"Using data path: {DATA_PATH}")


def find_model_path():
    """Mount path can vary by version; glob for the highest version directory under
    the expected model/framework/variation path rather than hard-coding a version."""
    candidates = sorted(glob.glob(KAGGLE_MODEL_BASE_GLOB), reverse=True)
    for p in candidates:
        if os.path.isdir(p):
            return p
    return None


MODEL_PATH = find_model_path()

USE_REAL_MODEL = False
DEVICE = "cpu"

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("transformers/torch not installed in this environment -> heuristic fallback mode.")

if TRANSFORMERS_AVAILABLE and MODEL_PATH is not None:
    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability()
        if major >= 7:
            DEVICE = "cuda"
            USE_REAL_MODEL = True
            print(f"GPU detected with compute capability {major}.x (>= 7) -> using GPU.")
        else:
            print(
                f"GPU compute capability {major}.x < 7 (likely a P100, sm_60) -> "
                "model.generate() is unsupported on this wheel. Falling back to CPU."
            )
            DEVICE = "cpu"
            USE_REAL_MODEL = True
    else:
        print("No GPU visible -> will run the real model on CPU if model files are present (slower).")
        DEVICE = "cpu"
        USE_REAL_MODEL = True
else:
    if ON_KAGGLE:
        # On Kaggle the model is supposed to be attached via model_sources. If it's not
        # resolving, that is a real failure, not a reason to silently ship heuristic
        # numbers under the user's name. Fail loudly so it gets fixed, not masked.
        raise RuntimeError(
            "ON_KAGGLE=True but the real model is unavailable "
            f"(transformers_available={TRANSFORMERS_AVAILABLE}, model_path={MODEL_PATH}, "
            f"glob={KAGGLE_MODEL_BASE_GLOB}). Refusing to silently fall back to the "
            "heuristic proxy on Kaggle - fix the model_sources attachment instead."
        )
    print(
        "Real model unavailable in this environment (no transformers and/or no "
        f"mounted model matching {KAGGLE_MODEL_BASE_GLOB}). Since ON_KAGGLE=False, "
        "using the heuristic QA+judge stand-in below so the rest of the pipeline can "
        "still be validated locally (without a GPU)."
    )

print(f"USE_REAL_MODEL={USE_REAL_MODEL}, DEVICE={DEVICE}, MODEL_PATH={MODEL_PATH}, ON_KAGGLE={ON_KAGGLE}")

# %%
tokenizer = None
model = None

if USE_REAL_MODEL:
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=dtype)
        model.to(DEVICE)
        model.eval()
        print("Gemma-2-2B-it loaded successfully.")
    except Exception as e:
        if ON_KAGGLE:
            # Fail loudly on Kaggle: a load failure must never be silently replaced by
            # the heuristic proxy - that would ship fake numbers under the user's name.
            raise RuntimeError(f"ON_KAGGLE=True and real model load failed ({e}); refusing to mask with heuristic fallback.") from e
        print(f"Model load failed ({e}); ON_KAGGLE=False, so falling back to heuristic stand-in.")
        USE_REAL_MODEL = False
        tokenizer, model = None, None

# %% [markdown]
# ## 2. Data Loading & Sanity Checks

# %%
with open(DATA_PATH, "r", encoding="utf-8") as f:
    squad_raw = json.load(f)

print(f"SQuAD version: {squad_raw.get('version')}")
print(f"Number of article topics: {len(squad_raw['data'])}")

rows = []
for topic in squad_raw["data"]:
    title = topic["title"]
    for para in topic["paragraphs"]:
        context = para["context"]
        for qa in para["qas"]:
            rows.append(
                {
                    "id": qa["id"],
                    "title": title,
                    "context": context,
                    "question": qa["question"],
                    "gold_answers": [a["text"] for a in qa["answers"]],
                }
            )

df = pd.DataFrame(rows)
print(f"Total QA pairs: {len(df)}")
print(f"Null checks:\n{df.isnull().sum()}")
df.head(3)

# %% [markdown]
# ## 3. EDA
#
# A few focused checks that motivate the method: how many topics are there to
# stratify over, how long are gold answers (short spans are exactly why naive
# Exact Match is brittle), and a couple of concrete worked examples.

# %%
print(f"Number of unique topics: {df['title'].nunique()}")
print("\nTop 10 topics by question count:")
print(df["title"].value_counts().head(10))

# %%
df["gold_answer_count"] = df["gold_answers"].apply(len)
df["primary_answer_len_tokens"] = df["gold_answers"].apply(lambda a: len(a[0].split()) if a else 0)

print("Gold-answer count per question (multi-reference dev set):")
print(df["gold_answer_count"].value_counts().sort_index())

print("\nGold answer length (tokens) distribution:")
print(df["primary_answer_len_tokens"].describe())

import matplotlib

matplotlib.use("Agg")  # non-interactive backend; avoids blocking on plt.show() outside Jupyter
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
df["primary_answer_len_tokens"].clip(upper=10).value_counts().sort_index().plot(kind="bar", ax=ax[0])
ax[0].set_title("Gold answer length (tokens, clipped at 10)")
ax[0].set_xlabel("tokens")
ax[0].set_ylabel("count")

df["title"].value_counts().head(15).plot(kind="barh", ax=ax[1])
ax[1].set_title("Questions per topic (top 15)")
ax[1].invert_yaxis()
plt.tight_layout()
plt.show()

# %% [markdown]
# Most gold answers are very short spans (often 1-3 tokens — names, dates, numbers).
# This is exactly the regime where Exact Match is brittle: a partial span or a
# paraphrase ("Denver" vs "Denver Broncos", or "third title" vs "their third Super
# Bowl title") scores EM=0 despite being substantially correct. That motivates
# checking whether an LLM judge can recover those cases while still catching
# genuinely wrong answers.

# %%
print("Worked example:")
example = df.iloc[0]
print(f"Topic: {example['title']}")
print(f"Context (truncated): {example['context'][:300]}...")
print(f"Question: {example['question']}")
print(f"Gold answers: {example['gold_answers']}")

# %% [markdown]
# ## 4. Method
#
# **Sampling.** We draw a lean, seed-fixed **N=40** sample, stratified across article
# topics (sampling round-robin across distinct topics) so the eval isn't dominated by
# one subject.
#
# **Generation arm.** Gemma-2-2B-it is prompted as an extractive QA system: *"Answer
# the question using ONLY the context. Reply with the shortest exact answer span,
# nothing else."* Greedy decoding, short `max_new_tokens`, deterministic.
#
# **Deterministic scoring.** We implement the official SQuAD normalization
# (lowercase, strip punctuation/articles/extra whitespace) and compute **Exact Match**
# and **token-F1** of the model's answer against the *best-matching* gold answer
# (multiple references per question in the dev set).
#
# **Judge arm.** The *same* model is then prompted as a grader: given the question,
# the gold answer(s), and the model's own answer, it must reply with a single keyword,
# `CORRECT` or `INCORRECT`. The verdict is parsed with a strict regex; on an
# unparseable reply we allow **one retry** with a more forceful instruction, then
# default to `INCORRECT` and log it (caps the loop per the lean-scope rule).
#
# **Comparison.** Ground truth label = `F1 >= 0.5`. We report the judge's accuracy,
# precision, recall, and Cohen's kappa against that label, plus the EM-rescue count
# (cases where EM=0 but judge=CORRECT and F1 is actually high) and the over-leniency
# count (judge=CORRECT but F1≈0).

# %%
def stratified_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Round-robin sample across topics so no single topic dominates the eval set."""
    rng = random.Random(seed)
    by_topic = {t: g.sample(frac=1, random_state=seed).to_dict("records") for t, g in frame.groupby("title")}
    topics = list(by_topic.keys())
    rng.shuffle(topics)
    picked = []
    idx = 0
    while len(picked) < n:
        topic = topics[idx % len(topics)]
        bucket = by_topic[topic]
        if bucket:
            picked.append(bucket.pop())
        idx += 1
        if idx > 10 * len(frame):  # safety valve, should never trigger
            break
    return pd.DataFrame(picked).reset_index(drop=True)


sample_df = stratified_sample(df, N_SAMPLE, SEED)
print(f"Sampled {len(sample_df)} questions across {sample_df['title'].nunique()} topics.")
sample_df[["title", "question"]].head(8)

# %% [markdown]
# ### 4.1 SQuAD-official normalization, Exact Match, and token-F1
#
# This is a direct port of the official SQuAD v1.1 evaluation script's normalization
# (lowercase, strip punctuation, strip articles `a`/`an`/`the`, collapse whitespace).

# %%
def normalize_answer(text: str) -> str:
    def remove_articles(t):
        return re.sub(r"\b(a|an|the)\b", " ", t)

    def white_space_fix(t):
        return " ".join(t.split())

    def remove_punc(t):
        return "".join(ch for ch in t if ch not in set(string.punctuation))

    def lower(t):
        return t.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))


def compute_em(prediction: str, gold: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(gold))


def compute_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_em_f1(prediction: str, golds: list) -> tuple:
    ems = [compute_em(prediction, g) for g in golds]
    f1s = [compute_f1(prediction, g) for g in golds]
    return max(ems), max(f1s)


# quick sanity check: the official normalization strips articles, so "the Denver
# Broncos" vs "Denver Broncos" is actually EM=1 here. The brittleness shows up on
# more superficial differences the normalization does NOT absorb, e.g. punctuation
# variants embedded in longer spans or partial-name answers.
assert compute_em("the Denver Broncos", "Denver Broncos") == 1
assert compute_f1("the Denver Broncos", "Denver Broncos") == 1.0
assert compute_em("Denver", "Denver Broncos") == 0  # partial span: EM punishes this, F1 is partial credit
assert 0 < compute_f1("Denver", "Denver Broncos") < 1
print("EM/F1 sanity checks passed.")

# %% [markdown]
# ### 4.2 Prompts and a unified "ask the model" helper
#
# For the real model we use chat-template formatting; for the heuristic fallback we
# use a transparent rule-based stand-in (longest-common-substring span extraction for
# QA, and an F1-threshold rule for judging) so the *evaluation harness itself* is
# fully exercised end-to-end even where GPU inference isn't available locally.

# %%
QA_SYSTEM_PROMPT = (
    "You are an extractive question-answering system. Answer the question using "
    "ONLY information stated in the context. Reply with the shortest exact answer "
    "span copied from the context, and nothing else - no full sentences, no explanation."
)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict grader for a question-answering benchmark. You will be given a "
    "question, one or more accepted gold answers, and a candidate answer. Decide if "
    "the candidate answer is semantically correct (matches the meaning of at least one "
    "gold answer, even if phrased differently). Reply with exactly one word: CORRECT or "
    "INCORRECT. Do not explain."
)


def build_qa_prompt(context: str, question: str) -> str:
    return f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"


def build_judge_prompt(question: str, golds: list, model_answer: str) -> str:
    gold_str = " | ".join(golds)
    return (
        f"Question: {question}\n"
        f"Accepted gold answer(s): {gold_str}\n"
        f"Candidate answer: {model_answer}\n\n"
        "Verdict (CORRECT or INCORRECT):"
    )


def generate_with_model(system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
    """Real Gemma-2-2B-it generation path (used when USE_REAL_MODEL and model loaded)."""
    messages = [
        {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"},
    ]
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(DEVICE)
    input_ids = encoded["input_ids"]
    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][input_ids.shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text.strip()


def heuristic_qa_answer(context: str, question: str) -> str:
    """Transparent rule-based stand-in for local CPU-only prototyping: picks the
    context window around the question's rarest keyword as a naive answer span.
    Deliberately simple - NOT meant to be a strong QA system, only to exercise the
    full sampling -> scoring -> judging -> agreement pipeline without a GPU."""
    stop = {"the", "a", "an", "is", "of", "in", "to", "what", "who", "when", "where", "how", "which", "did", "was", "were", "does"}
    q_words = [w.strip(string.punctuation).lower() for w in question.split()]
    q_words = [w for w in q_words if w and w not in stop]
    sentences = re.split(r"(?<=[.!?])\s+", context)
    if not sentences:
        return context[:40]
    best_sentence = max(sentences, key=lambda s: sum(w in s.lower() for w in q_words)) if q_words else sentences[0]
    # crude span extraction: return a short noun-ish chunk (capitalized run or number) from the best sentence
    caps = re.findall(r"\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*\b", best_sentence)
    nums = re.findall(r"\b\d[\d,.%]*\b", best_sentence)
    candidates = nums + caps
    if candidates:
        return max(candidates, key=len)
    return best_sentence.split()[0] if best_sentence.split() else ""


def heuristic_judge(question: str, golds: list, model_answer: str) -> str:
    """Rule-based stand-in judge: mirrors the F1-threshold rule it is meant to be
    evaluated against, with injected noise, so the agreement statistics below are
    meaningful (not trivially 1.0) on CPU-only local runs."""
    _, f1 = best_em_f1(model_answer, golds)
    rng = random.Random(hash((question, model_answer)) & 0xFFFFFFFF)
    noisy_f1 = f1 + rng.uniform(-0.2, 0.2)
    return "CORRECT" if noisy_f1 >= F1_THRESHOLD else "INCORRECT"


def ask_qa(context: str, question: str) -> str:
    if USE_REAL_MODEL and model is not None:
        try:
            return generate_with_model(QA_SYSTEM_PROMPT, build_qa_prompt(context, question), MAX_NEW_TOKENS_ANSWER)
        except Exception as e:
            if ON_KAGGLE:
                raise RuntimeError(f"ON_KAGGLE=True and QA generation failed ({e}); refusing to mask with heuristic fallback.") from e
            print(f"QA generation failed ({e}); ON_KAGGLE=False, using heuristic fallback for this item.")
    return heuristic_qa_answer(context, question)


def parse_verdict(raw_text: str):
    match = re.search(r"\b(CORRECT|INCORRECT)\b", raw_text.upper())
    return match.group(1) if match else None


def ask_judge(question: str, golds: list, model_answer: str) -> str:
    if USE_REAL_MODEL and model is not None:
        try:
            prompt = build_judge_prompt(question, golds, model_answer)
            raw = generate_with_model(JUDGE_SYSTEM_PROMPT, prompt, MAX_NEW_TOKENS_JUDGE)
            verdict = parse_verdict(raw)
            if verdict is None:
                # one retry max, per the lean-scope self-correction cap
                raw_retry = generate_with_model(
                    JUDGE_SYSTEM_PROMPT,
                    prompt + "\n(Reply with exactly one word: CORRECT or INCORRECT.)",
                    MAX_NEW_TOKENS_JUDGE,
                )
                verdict = parse_verdict(raw_retry)
            return verdict if verdict is not None else "INCORRECT"
        except Exception as e:
            if ON_KAGGLE:
                raise RuntimeError(f"ON_KAGGLE=True and judge generation failed ({e}); refusing to mask with heuristic fallback.") from e
            print(f"Judge generation failed ({e}); ON_KAGGLE=False, using heuristic fallback for this item.")
    return heuristic_judge(question, golds, model_answer)


print("Prompt builders and model/heuristic dispatchers ready.")

# %% [markdown]
# ## 5. Evaluation
#
# Run the QA arm, score with SQuAD EM/F1, run the judge arm, then compute agreement.

# %%
print(f"RESULTS PRODUCED BY: {'REAL Gemma-2-2B-it on ' + DEVICE if USE_REAL_MODEL else 'HEURISTIC PROXY (local only)'}")

results = []
for i, row in sample_df.iterrows():
    model_answer = ask_qa(row["context"], row["question"])
    em, f1 = best_em_f1(model_answer, row["gold_answers"])
    verdict = ask_judge(row["question"], row["gold_answers"], model_answer)
    results.append(
        {
            "id": row["id"],
            "title": row["title"],
            "question": row["question"],
            "gold_answers": row["gold_answers"],
            "model_answer": model_answer,
            "em": em,
            "f1": round(f1, 3),
            "judge_verdict": verdict,
        }
    )
    if (i + 1) % 10 == 0:
        print(f"  processed {i + 1}/{len(sample_df)}")

results_df = pd.DataFrame(results)
print(f"\nCompleted evaluation on {len(results_df)} items.")
results_df.head(8)

# %% [markdown]
# ### 5.1 Ground truth label and agreement statistics

# %%
results_df["gt_correct"] = (results_df["f1"] >= F1_THRESHOLD).astype(int)
results_df["judge_correct"] = (results_df["judge_verdict"] == "CORRECT").astype(int)

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

y_true = results_df["gt_correct"]
y_pred = results_df["judge_correct"]

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
kappa = cohen_kappa_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

em_agreement = accuracy_score(results_df["em"], y_pred)

print("=== LLM Judge vs. token-F1 (ground truth = F1 >= 0.5) ===")
print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"Cohen's kappa: {kappa:.3f}")
print(f"\n=== LLM Judge vs. raw EM (secondary comparison) ===")
print(f"Agreement with EM: {em_agreement:.3f}")
print("\nConfusion matrix (rows=ground truth F1>=0.5, cols=judge verdict) [0=incorrect,1=correct]:")
print(pd.DataFrame(cm, index=["GT: incorrect", "GT: correct"], columns=["Judge: incorrect", "Judge: correct"]))

# %%
fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(cm, cmap="Blues")
for r in range(2):
    for c in range(2):
        ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=14)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Judge: incorrect", "Judge: correct"])
ax.set_yticklabels(["GT: incorrect", "GT: correct"])
ax.set_title(f"Judge vs F1>=0.5 ground truth\nkappa={kappa:.2f}, acc={accuracy:.2f}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 5.2 Disagreement breakdown — where does the judge get it wrong?
#
# Two specific failure modes matter most in practice:
# - **EM-rescue**: EM=0 (string mismatch) but judge=CORRECT *and* F1 is actually high
#   -> the judge is doing its intended job of recovering EM's brittle false negatives.
# - **Over-leniency**: judge=CORRECT but F1 is low -> the judge is rubber-stamping a
#   genuinely wrong answer (the dangerous failure mode for an automated grader).

# %%
em_rescues = results_df[(results_df["em"] == 0) & (results_df["judge_correct"] == 1) & (results_df["f1"] >= F1_THRESHOLD)]
over_lenient = results_df[(results_df["judge_correct"] == 1) & (results_df["f1"] < 0.2)]
over_strict = results_df[(results_df["judge_correct"] == 0) & (results_df["f1"] >= F1_THRESHOLD)]

print(f"EM-rescue cases (EM=0, judge correctly says CORRECT, F1>=0.5): {len(em_rescues)} / {len(results_df)}")
print(f"Over-lenient cases (judge says CORRECT but F1<0.2):           {len(over_lenient)} / {len(results_df)}")
print(f"Over-strict cases (judge says INCORRECT but F1>=0.5):         {len(over_strict)} / {len(results_df)}")

print("\n--- Example EM-rescue case ---")
if len(em_rescues):
    ex = em_rescues.iloc[0]
    print(f"Q: {ex['question']}\nGold: {ex['gold_answers']}\nModel answer: {ex['model_answer']}\nEM={ex['em']} F1={ex['f1']} Judge={ex['judge_verdict']}")
else:
    print("(none in this sample)")

print("\n--- Example over-lenient case ---")
if len(over_lenient):
    ex = over_lenient.iloc[0]
    print(f"Q: {ex['question']}\nGold: {ex['gold_answers']}\nModel answer: {ex['model_answer']}\nEM={ex['em']} F1={ex['f1']} Judge={ex['judge_verdict']}")
else:
    print("(none in this sample)")

# %% [markdown]
# ## 6. Results & Actionable Insights

# %%
target_accuracy, target_kappa = 0.80, 0.55
clears_bar = accuracy >= target_accuracy and kappa >= target_kappa

print(f"Success bar: accuracy >= {target_accuracy} and kappa >= {target_kappa}")
print(f"Achieved:    accuracy = {accuracy:.3f}, kappa = {kappa:.3f}")
print(f"Bar cleared: {clears_bar}")

# %%
from IPython.display import Markdown, display

n_rescue = len(em_rescues)
n_lenient = len(over_lenient)
results_source_label = (
    f"REAL Gemma-2-2B-it on {DEVICE}" if USE_REAL_MODEL else "HEURISTIC PROXY (local-only harness validation, NOT the real model)"
)

headline = f"""
**Results produced by: {results_source_label}.**

**Headline result.** On this N={len(results_df)} stratified SQuAD-dev sample, the
judge agrees with the token-F1 ground truth (F1>=0.5 threshold) at
**accuracy={accuracy:.2f}, kappa={kappa:.2f}**, versus only **{em_agreement:.2f}**
raw agreement with brittle Exact Match. The judge recovered **{n_rescue}** case(s)
where EM said "wrong" but the answer was actually a high-F1 paraphrase, while
over-crediting **{n_lenient}** genuinely wrong answer(s).

**Decision rule a reader can apply:**
"""
display(Markdown(headline))

# %% [markdown]
# - If the judge's accuracy/kappa clear the bar (acc>=0.80, kappa>=0.55): **use the
#   LLM judge as the primary grading signal** for extractive-QA evals where answers
#   are short spans — it is materially more forgiving of legitimate paraphrases than
#   EM, without specifically being chosen as a goalpost. Keep token-F1 as a cheap,
#   deterministic **guardrail metric** to flag any item where judge and F1 disagree
#   for manual spot-checks (those disagreements are usually the most informative
#   error cases, not noise).
# - If the bar is *not* cleared: the practical ceiling here is **self-evaluation
#   bias** — the same 2B model that generated the answer is also grading it, so it
#   tends to rationalize its own output (see the over-leniency cases above). The
#   actionable fix is to use a **different, ideally larger** model as the judge (a
#   judge that did not generate the answer), or to add a one-shot calibration example
#   to the judge prompt. Either way, **never deploy a same-model judge without a
#   deterministic guardrail metric running alongside it.**

# %% [markdown]
# ## 7. Conclusion & Next Steps
#
# **Summary.** We built a self-contained LLM-as-judge evaluation: the same
# Gemma-2-2B-it model answered SQuAD-dev questions and then graded its own answers,
# and we measured how well those grades agree with the official, deterministic
# SQuAD token-F1 metric on a lean, topic-stratified N=40 sample.
#
# **Limitations (read before trusting this at face value):**
# - **N=40** is intentionally small (lean-scope budget) — agreement statistics here
#   are indicative, not a tight confidence interval. A production eval should use a
#   larger held-out sample (e.g. N=200-500) before making a deployment decision.
# - **Same model as generator and judge** is a known source of self-evaluation bias;
#   the over-leniency analysis above is a first-order check on this, not a full fix.
# - **Dev-set only** (no train/test leakage concerns since there's no training here,
#   but results may not transfer to harder or more open-ended QA formats).
#
# **Next steps:** re-run the judge arm with a different (ideally larger) model as
# grader and compare kappa; expand N if the budget allows; try a 1-shot calibration
# example in the judge prompt to see if it tightens precision on over-lenient cases.

# %% [markdown]
# ## 8. References
# - Dataset: [Stanford Question Answering Dataset (SQuAD) on Kaggle](https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset)
# - Original SQuAD paper: Rajpurkar et al., 2016, ["SQuAD: 100,000+ Questions for Machine Comprehension of Text"](https://arxiv.org/abs/1606.05250)
# - Model: [Gemma 2 model card (Kaggle Models)](https://www.kaggle.com/models/google/gemma-2)
# - Official SQuAD evaluation script (EM/F1 normalization logic ported here): https://worksheets.codalab.org/rest/bundles/0xbcd57bee090b421c982906709c8c27e1/contents/blob/
# - Cohen's kappa: [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)
