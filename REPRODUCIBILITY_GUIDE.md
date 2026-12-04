# Reproducing the VizWiz CLIP experiments

This guide records how the completed SEP 740 CLIP experiments were run and what is still needed to reproduce them exactly. It is meant to stop a future run from relying on guesses. The dataset, images, and model checkpoints stay in the McMaster Drive; this repository contains the code and selected result artifacts.

## What this guide can and cannot reproduce today

The notebooks and saved run records provide the model, main hyperparameters, training/development split rule, selected thresholds, and intended Drive layout. The main experiment was recorded on a Colab Tesla T4 with PyTorch `2.14.1+cu130`, Transformers `5.22.1`, and PEFT `0.21.2`.

The repository does not contain the dataset, trained checkpoints, full Notebook 07 prediction files, or a complete dependency lockfile. The audit manifest is now preserved at [`results/reproducibility_manifest.json`](results/reproducibility_manifest.json); the original prediction files and checkpoints remain in McMaster Drive. These materials are needed for an exact rerun. Do not treat a new split or a prediction file from the later robustness pass as the exact original Notebook 07 run.

The saved-run audit was completed in the McMaster Colab session on Dec 3, 2026. It recovered the expected 18,470 fit and 2,053 development rows from the 20,523 training annotations, confirmed 4,319 validation annotations, and reported no missing expected artifacts across the three original run folders. The downloaded manifest records the exact fit/development image IDs, source counts, the audit runtime, and SHA-256 hashes and byte sizes for eight expected files in each of the three runs. No expected files were marked missing. The dataset, checkpoints, and original prediction files remain in Drive. This verifies the checks recorded by that audit; it does not recreate the original training runtime or prove that every optimizer update was finite.

**Reproducibility status: saved artifacts audited, exact rerun not yet reproducible from this repository.** The audit checked that all three original runs share the same development IDs, that the configs report the expected split sizes, and that the expected files exist. The manifest is versioned locally at [`results/reproducibility_manifest.json`](results/reproducibility_manifest.json) and remains in McMaster Drive as well. The repository still lacks the data and checkpoints, a complete pinned environment, and evidence of how many optimizer steps were skipped. The manifest's environment is the later audit-time environment, not a complete snapshot of the original training environment.

## 1. Data and Drive layout

The notebooks expect this directory in the McMaster account's Drive:

```text
MyDrive/VQA-Project/
├── data/
│   ├── Annotations/
│   │   ├── train.json
│   │   └── val.json
│   ├── train/
│   └── val/
└── results/
    ├── question_only/
    ├── blip_pretrained/
    ├── clip_multitask_lora_v2/
    │   ├── question_only/full/
    │   ├── frozen/full/
    │   ├── lora/full/
    │   └── robustness_08/
    ├── multitask_vocabulary_experiments/
    ├── gradient_stability_analysis/
    ├── tsne_10/
    └── official_style_evaluation/
```

The official training annotations contain 20,523 image-question examples. Notebook 07 makes a stratified 90/10 fit/development split of those training rows: 18,470 fit examples and 2,053 development examples. The official validation annotations contain 4,319 examples. They are called `val.json` by the dataset and are called the held-out test split inside the main experiment notebooks.

The main training code asserts that training and validation image names do not overlap. It does not use `test.json`. The official validation labels were later examined for vocabulary screening, robustness, calibration, and t-SNE, so they are no longer an untouched test set for every project decision.

## 2. Software and hardware record

The executed Notebook 07 and Notebook 09 outputs report:

| Item | Recorded value |
|---|---|
| Runtime | Google Colab, accessed through VS Code/Colab |
| GPU | Tesla T4 |
| PyTorch | `2.14.1+cu130` |
| Transformers | `5.22.1` |
| PEFT | `0.21.2` |
| Python, scikit-learn, Pillow, NumPy, pandas | Exact training-run versions were not preserved in the checked run records |

The separate Dec 3 audit manifest records Python `3.13.16`, Tesla T4, CUDA `13.0`, PyTorch `2.14.1+cu130`, Transformers `5.24.0`, PEFT `0.22.0`, scikit-learn `1.6.1`, NumPy `2.4.6`, pandas `2.2.3`, and Pillow `11.3.0`. These are audit-session versions and differ from the Transformers and PEFT versions printed in the saved training notebook. Keep the two records distinct; neither is a complete pinned environment for the original training run.

These are observed version strings from executed notebook output, not a lockfile. Before a new run, capture `python --version`, all installed package versions, GPU name, CUDA runtime, and the notebook commit. Do not silently install newer versions and describe the run as an exact reproduction.

## 3. Split, target, and model selection

The main CLIP notebook uses seed `740` and a stratified split by the binary `answerable` label. The answer vocabulary is built from fit rows only. For an answerable question, the target is the most frequent normalized reference after removing `unanswerable`; unanswerable questions train the answerability head but not the answer-classification loss. The full answer vocabulary has 500 classes.

Checkpoints are selected by development loss. The answerability cutoff is selected on development by maximizing answerable-class F1. The saved main-run cutoffs are:

| Variant | Cutoff |
|---|---:|
| Question-only neural | 0.57 |
| Frozen image + question CLIP | 0.56 |
| CLIP + LoRA | 0.24 |

For exact repeatability, preserve the actual image IDs in the fit and development partitions and the saved `answer_vocab.json`. The seed and stratification rule describe how the split was made, but do not replace the actual split manifest when library versions are not pinned.

## 4. Main model settings

| Setting | Main experiment value |
|---|---|
| Pretrained model | `openai/clip-vit-base-patch32` |
| Variants | Neural question-only, frozen CLIP, CLIP + LoRA |
| Fusion | Concatenate image, text, image × text, and absolute image/text difference |
| Epochs | 3 |
| Batch size | 4 |
| Gradient accumulation | 4 steps |
| Head learning rate | `3e-4` |
| LoRA learning rate | `1e-4` |
| Optimizer | AdamW, weight decay `0.01` |
| Loss | Equal-weight answerability BCE and answer cross-entropy |
| LoRA | Rank 8, alpha 16, dropout 0.05; query/value projections in both encoders |
| Mixed precision | CUDA FP16 autocast with GradScaler in the saved full-run code |
| Workers | 0 |

The question-only control uses the same two heads but zeros all image-derived fusion blocks. The frozen model updates only the task heads. LoRA updates the task heads and adapters while leaving the original CLIP weights frozen.

## 5. Saved artifacts to keep together

For each main variant, keep the entire Drive folder `results/clip_multitask_lora_v2/<variant>/full/`. It should include, where produced:

- `config.json` and `answer_vocab.json` for the run settings and class mapping.
- `best_trainable.pt` for the best development-loss checkpoint.
- `threshold.json` for the development-selected answerability cutoff.
- `history.csv` for epoch losses, gradient summaries, weight updates, and runtime.
- `test_metrics.json` and `test_predictions.csv` for the held-out outputs.
- `development_predictions.csv` for the development outputs used for model selection.

The repository does not contain these full-run folders. Keep them in the McMaster Drive and do not commit the dataset, image archives, checkpoints, or credentials to GitHub. For score verification, the exact `test_predictions.csv` from Notebook 07 is the required input; the robustness archive is a separate later inference pass.

## 6. Recommended run order

1. Check out the repository branch whose notebook files you intend to reproduce, and record its commit ID.
2. Mount the McMaster Drive in Colab. Confirm `train.json`, `val.json`, and the `train/` and `val/` image folders exist.
3. Run the dependency/GPU setup cells in Notebook 06. Confirm the GPU name and package versions before training.
4. Run Notebook 06's small smoke test first. Confirm image/text batch shapes, both losses, and nonzero head gradients before starting a full run.
5. Run Notebook 07 for each of `question_only`, `frozen`, and `lora`. Reuse a completed run when its config and checkpoint are present; do not overwrite it unless deliberately repeating the experiment.
6. Preserve the generated fit/development ID manifest, config, vocabulary, checkpoint, threshold, logs, and exact prediction CSVs together.
7. Run Notebook 11's scorer cross-check on the original Notebook 07 predictions. This will check IDs and answer scores; it does not recompute answerability AP.
8. Run the saved-run diagnostics and supplementary analyses only after the main outputs are secured. They do not require retraining unless their instructions say otherwise.

The answer-scoring check can also be run from a repository checkout:

```bash
python notebooks/11_official_vizwiz_scoring_crosscheck.py \
  --annotations /content/drive/MyDrive/VQA-Project/data/Annotations/val.json \
  --api-source /content/drive/MyDrive/VQA-Project/results/official_style_evaluation/vqaEval.py \
  --question-only-csv /content/drive/MyDrive/VQA-Project/results/question_only/validation_predictions.csv \
  --blip-jsonl /content/drive/MyDrive/VQA-Project/results/blip_pretrained/predictions_blip_vqa_base.jsonl \
  --robustness-csv /content/drive/MyDrive/VQA-Project/results/clip_multitask_lora_v2/robustness_08/per_image_predictions.csv \
  --output-dir /content/drive/MyDrive/VQA-Project/results/official_style_evaluation
```

Add `--neural-question-only-csv`, `--frozen-notebook07-csv`, and `--lora-notebook07-csv` when those original full-run files are available. The script errors if IDs are duplicated, missing, or extra.

## 7. Scoring and result interpretation

The main Notebook 07 metric uses lowercase and whitespace normalization. Notebook 05 uses a VQA-compatible normalizer. The official API source normalizes each prediction and compares it to the ten stored references using leave-one-annotator-out partial credit. Across all 14 checked prediction sets, including all eight Frozen/LoRA robustness conditions and the three original Notebook 07 outputs, Notebook 05 and the released API scoring path produced identical per-example answer scores. The original full-run Frozen score is 39.82635%; the robustness archive’s separate clean pass scores 39.81940%. See [`results/official_style_evaluation/scorer_crosscheck_report.md`](results/official_style_evaluation/scorer_crosscheck_report.md) and [`notebook07_metric_reconciliation.csv`](results/official_style_evaluation/notebook07_metric_reconciliation.csv).

The official answer score is not the answerability metric. Answerability AP must use the saved answerable probabilities, with the same image IDs and label convention. Threshold-dependent F1 and fraction answered also require the saved development-selected threshold. Do not infer any of these from answer strings alone.

## 8. Remaining items for stronger reproducibility

- Keep `results/reproducibility_manifest.json` with the project records. It preserves the exact fit/development IDs, source row counts, and run-artifact checksums. It does not record checksums for the source annotation files. Since the corresponding Drive annotations and run files are not in this checkout, the recorded artifact checksums cannot be independently recomputed here.
- Capture a complete environment file, including Python, scikit-learn, NumPy, Pillow, CUDA, and all other direct dependencies.
- Keep the audited Drive folders and their configs, vocabularies, checkpoints, histories, thresholds, and prediction CSVs available; the audit found no expected files missing at the time it ran.
- Preserve the original Notebook 07 CSVs and checkpoints in McMaster Drive. Their VQA scores and answerability metrics have been rescored; keep the robustness inference pass labeled separately.
- Recover the original training runtime details where possible, especially whether any optimizer steps were skipped. The current manifest records the later audit runtime and the saved histories do not count skipped steps.
- Add the reconciled original-run and robustness-pass distinction to the final course report.

**Observed gradient caveat:** the saved Notebook 07 histories contain non-finite logged gradient norms: `inf` in the question-only and frozen runs, and `inf`/`nan` in the LoRA run. The loop unscales gradients before measuring them and clips afterward. It does not save the GradScaler scale history or count skipped optimizer steps, so the existing artifacts cannot establish how often updates were skipped. Keep this as a limitation; do not describe the training as numerically stable. The norm helper also squares float32 per-parameter norms before summing, which can itself overflow. A future diagnostic rerun should accumulate norms in float64, check and count non-finite gradients, and record the scaler value before and after each optimizer step. The existing trained checkpoints and scores are unchanged by this documentation note.

### Audit the saved Drive runs without retraining

The saved-run audit was completed in McMaster Colab on Dec 3 and its manifest was downloaded to this repository. The downloaded snapshot records source row counts, not source annotation file hashes. The current repository script is a reproducible audit implementation for a future check: after making `notebooks/12_reproducibility_audit.py` available in Colab, it reads the source annotation JSON and the three original Notebook 07 `development_predictions.csv` files. It checks that all variants used the same 2,053 development image IDs, derives the complementary 18,470 fit IDs from `train.json`, records annotation checksums and the current Python/package/GPU/CUDA versions, and reports the presence and checksums of expected run artifacts. It does not train models or modify checkpoints.

The output is `results/clip_multitask_lora_v2/reproducibility_manifest.json` in Drive. The completed audit reported no missing expected artifacts. The local manifest preserves that audit snapshot. The current repository script would add source annotation hashes if rerun, producing a richer snapshot; it has not yet been rerun against Drive from this checkout. Neither snapshot can recover original training package versions that were not saved or prove that the checkpoint was trained without skipped optimizer steps. Do not rerun the full experiments just to regenerate this manifest.
