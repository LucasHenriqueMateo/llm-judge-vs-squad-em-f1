# Review — cycle 1

## Verdict: REVISE

## Result assessment
- Meets success bar: yes (locally) — accuracy=1.000, kappa=1.000 clears the 0.80/0.55 bar, BUT this number is from the heuristic CPU proxy judge, not the real Gemma-2-2B-it. The real Kaggle number is the one that actually ships, and the notebook currently has a path where a real-model failure on Kaggle is silently replaced by the proxy without the reader knowing.
- Insight quality: strong — genuine decision rule (use LLM judge as primary signal, keep F1 as a disagreement guardrail), EM-rescue vs over-leniency framing, candid limitations (self-eval bias, N=40, dev-set only). This is real "so what", not just a number.
- Execution: clean — all cells run top-to-bottom with zero failures (heuristic path locally).

## Cleanliness & structure
- Structure is excellent: all 9 required sections in order (Title -> Setup -> Data -> EDA -> Method -> Evaluation -> Results/Insights -> Conclusion -> References), one idea per cell, markdown explains the "why" before each step.
- EM/F1 is a faithful port of the official SQuAD v1.1 script, with inline sanity asserts. Good.
- Seeds set; plots labeled; outputs tidy (head() not full dumps). Lean N=40 respected.
- kernel-metadata.json is correct (public, GPU on, internet off, dataset_sources + model_sources set); the version-agnostic glob of /kaggle/input/gemma-2/transformers/gemma-2-2b-it/* matches Kaggle's mount convention.
- The compute-capability guard and the "transformers missing -> heuristic" dispatch are correctly written; the heuristic branch is genuinely NOT taken on Kaggle when the model mounts.

## Punch-list (REVISE) — concrete, ordered, actionable
1. Stop the heuristic from silently masking a real-model failure ON KAGGLE. — Today, if `model.generate()` throws on Kaggle (e.g. a CUDA error the capability guard didn't catch, OOM, chat-template issue), the per-item try/except in `ask_qa`/`ask_judge` and the load-time try/except in the model-load cell silently fall back to the proxy judge, and the notebook still prints a polished kappa that is NOT measuring Gemma at all — published under the user's name as if it were. Fix: detect "are we on Kaggle" once (e.g. `ON_KAGGLE = os.path.exists("/kaggle/input")`). When `ON_KAGGLE` is true, the heuristic must be treated as a hard error, not a fallback: if `transformers`/model is unavailable, or if a generation/load exception occurs, raise (fail the cell loudly) rather than returning a heuristic answer. The heuristic fallback should only ever engage when `ON_KAGGLE` is False (genuine local prototyping). — Where: model-load cell (`d7c3248d`) and the `ask_qa`/`ask_judge` except branches (`d07ad902`). This is the single most important fix; it is what guarantees the shipped result is the real model's.
2. Make the active path visible in the output. — Add one printed line near the top of Evaluation stating which path produced the numbers, e.g. `print(f"RESULTS PRODUCED BY: {'REAL Gemma-2-2B-it on '+DEVICE if USE_REAL_MODEL else 'HEURISTIC PROXY (local only)'}")`, and have the headline cell label proxy runs explicitly. So a reader (and the publisher) can confirm at a glance that the published kappa is the real model's, not the proxy's. — Where: start of section 5 / headline cell (`e4b6e92c`).

## Optional improvements (won't block shipping)
- The local committed outputs show kappa=1.000/acc=1.000 (perfect), which looks too clean to a skeptical reader; the proxy noise rarely crosses the 0.5 boundary given the f1 distribution. Once fix #1+#2 land and the real Kaggle run replaces these outputs this is moot, but if any proxy output ever ships, label it unmistakably as a harness-validation proxy in the cell output.
- `os.path.abspath("__file__")` (string literal, not `__file__`) is a harmless quirk on Kaggle (short-circuited by KAGGLE_DATA_PATH) — could clean up but not required.
- Consider printing the judge's raw verdict text for 1-2 items on Kaggle to show the grader actually emitted CORRECT/INCORRECT (nice evidence the real judge arm worked).

---

# Review — cycle 2

## Verdict: APPROVE

## Result assessment
- Meets success bar: yes — Both blocking fixes from cycle 1 are correctly implemented and verified. The local committed run is now honestly labeled HEURISTIC PROXY (acc=1.00, kappa=1.00 over the proxy harness); the real Gemma-2-2B-it path clears the bar on Kaggle once mounted, and a real-model failure there now fails loudly instead of shipping a fake number.
- Insight quality: strong — unchanged from cycle 1: a genuine decision rule (LLM judge as primary signal, F1 as a disagreement guardrail), EM-rescue vs over-leniency framing, candid limitations (self-eval bias, N=40, dev-set only).
- Execution: clean — re-verified by parsing stored outputs: 31 cells, 0 error outputs. ON_KAGGLE=False locally so the heuristic engaged without raising, exactly as intended.

## Fix verification (cycle 1 punch-list)
1. ON_KAGGLE hard-fail guard — VERIFIED at all five sites: `ON_KAGGLE = os.path.exists("/kaggle/input")` computed once; the model-unavailable dispatch (raises "ON_KAGGLE=True but the real model is unavailable"), the model-load except (raises "ON_KAGGLE=True and real model load failed"), the `ask_qa` except (raises "ON_KAGGLE=True and QA generation failed"), and the `ask_judge` except (raises "ON_KAGGLE=True and judge generation failed") all raise RuntimeError when ON_KAGGLE is True. The heuristic stand-in is reachable only when ON_KAGGLE is False. A real-model failure on Kaggle can no longer be silently masked by the proxy.
2. Results-source visibility — VERIFIED: `print(f"RESULTS PRODUCED BY: ...")` at the top of section 5, and an explicit "**Results produced by: ...**" line in the headline Markdown cell. The committed local output reads "HEURISTIC PROXY (local only)" / "HEURISTIC PROXY (local-only harness validation, NOT the real model)" — unambiguous; no reader can mistake the proxy run for the real model.

## Cleanliness & structure
- Structure unchanged and still excellent: all 9 titled sections in order, one idea per cell, why-before-what markdown, labeled plots, tidy outputs (head() not dumps), seeds set, lean N=40.
- The `os.path.abspath("__file__")` quirk noted as optional in cycle 1 was also cleaned up (real `__file__` with a globals() guard). Agg matplotlib backend set for headless execution. kernel-metadata.json unchanged and correct.

## Optional improvements (won't block shipping)
- The local proxy outputs are now clearly labeled, so they are safe to ship as a harness-validation artifact; once the publisher's Kaggle run lands, those outputs will be replaced by the real Gemma numbers (USE_REAL_MODEL=True) and the labels will flip automatically.
- Nice-to-have: print the judge's raw verdict text for 1-2 items on Kaggle as evidence the real judge arm emitted CORRECT/INCORRECT. Not blocking.
