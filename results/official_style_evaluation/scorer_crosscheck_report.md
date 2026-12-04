# VizWiz answer scorer cross-check

## Purpose

This report compares the project's saved answer predictions with the answer-scoring code in the released VizWiz API. It checks answer agreement only; it does not run model inference or validate answerability average precision.

## Method

The source member `PythonEvaluationTools/vqaEvaluation/vqaEval.py` was extracted from the official `API.zip` archive. The check uses that source's `VQAEval.processPunctuation` and `processDigitArticle` methods for each predicted answer, then applies its leave-one-annotator-out rule: hold out each of ten human answers, score the prediction against the other nine with `min(matches / 3, 1)`, and average the ten credits. Predictions were joined to references by image filename and required to match all 4,319 validation IDs exactly.

The script also calculates scores with Notebook 05's independent VQA-compatible normalizer on both predictions and references. Those per-example scores matched the released scorer exactly for every checked prediction set. The archive itself was not added to this repository; it is 185,601,325 bytes. The official dataset page describes the validation split and links to the API and annotations: [VizWiz VQA evaluation resources](https://vizwiz.org/tasks-and-datasets/vqa/).

## Results

| Saved prediction set | Official answer score | Examples | Per-example differences from Notebook 05 |
|---|---:|---:|---:|
| Constant `unanswerable` | 52.12% | 4,319 | 0 |
| TF-IDF question-only baseline | 52.55% | 4,319 | 0 |
| Pretrained BLIP | 19.98% | 4,319 | 0 |
| Frozen CLIP, clean rows from robustness archive | 39.82% | 4,319 | 0 |
| CLIP + LoRA, clean rows from robustness archive | 39.12% | 4,319 | 0 |
| Neural question-only, original Notebook 07 run | 19.66% | 4,319 | 0 |
| Frozen CLIP, original Notebook 07 run | 39.83% | 4,319 | 0 |
| CLIP + LoRA, original Notebook 07 run | 39.12% | 4,319 | 0 |
| Frozen CLIP, blur radius 2 | 42.19% | 4,319 | 0 |
| Frozen CLIP, brightness ×0.6 | 42.21% | 4,319 | 0 |
| Frozen CLIP, rotation 10° | 41.94% | 4,319 | 0 |
| CLIP + LoRA, blur radius 2 | 40.90% | 4,319 | 0 |
| CLIP + LoRA, brightness ×0.6 | 40.87% | 4,319 | 0 |
| CLIP + LoRA, rotation 10° | 40.26% | 4,319 | 0 |

Full precision scores and the parity counts are in `scorer_crosscheck_summary.csv`.

## Interpretation and remaining check

The scorer cross-check supports Notebook 05's VQA-compatible scores for all 14 saved prediction sets: the original eight sets and six perturbed Frozen/LoRA sets. Every set had zero per-example differences from Notebook 05. The three perturbation scores are higher than their respective clean scores, but this is not evidence that degraded images improve answering. The fixed gate abstains on more examples under perturbation, and the emitted `unanswerable` answer can receive agreement credit from the human references. Coverage drops under every corruption, while answerability calibration metrics worsen for LoRA. BLIP's score changes from 19.94% under simple lowercase/whitespace matching to 19.98% under the released scoring normalization.

The original Notebook 07 CSVs were located in the McMaster Drive and rescored. Their neural question-only, frozen CLIP, and LoRA scores are 19.66196%, 39.82635%, and 39.11785%. Each score matched Notebook 05 at every example, and the frozen value reproduces the recorded 39.8263%. The clean frozen robustness archive scores 39.81940%; that small difference comes from a separate inference artifact, not a scoring inconsistency. The three full-run CSVs also reproduce their saved answerability AP, F1, answered fraction, and development-selected thresholds; threshold decisions match every row. These CSVs remain in Drive and were not copied into the repository.

This score does not make the project's validation results an official leaderboard submission. The official test answers are not public, and the validation split was also used for later descriptive analyses.

## Reproduce

1. Mount the McMaster Drive in Colab and make the project checkout available in the runtime.
2. Run Notebook 05's official API extraction cell. It streams the archive to temporary storage and saves only `vqaEval.py` under `results/official_style_evaluation/`.
3. Run `notebooks/11_official_vizwiz_scoring_crosscheck.py` with the validation annotation and prediction paths. The robustness CSV is scored separately for clean, blur, brightness, and rotation for both Frozen and LoRA. Add `--neural-question-only-csv` and the original full-run predictions when available.
4. Review the generated `scorer_crosscheck_summary.csv`; the script stops if any model's image IDs are missing, duplicated, or extra.
