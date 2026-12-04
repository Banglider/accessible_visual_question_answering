# VizWiz Visual Question Answering (VQA)

**McMaster University | SEP 740 — Deep Learning | Fall 2026**  
**Project P5: Accessible Visual Question Answering**  
Project status: December 4, 2026

## Overview

This project investigates how a multimodal deep learning model can answer questions about images taken by blind or low-vision users and determine whether a question can be answered from its image. The system has two related tasks:

- **Answerability prediction:** estimate the probability that an image-question pair is answerable.
- **Answer prediction:** predict an answer when the image contains sufficient evidence; otherwise return `unanswerable`.

We start with text-only and pretrained BLIP baselines, then implement supervised multitask CLIP models in PyTorch. We compare question-only, frozen image-and-question CLIP, and CLIP with Low-Rank Adaptation (LoRA). We also investigate training behavior, prediction errors and the effect of answer vocabulary size.

## Contents

- [Main findings](#main-findings)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Model architecture and evaluation](#model-architecture-and-evaluation)
- [Setup and run order](#setup-and-run-order)
- [Reproducibility guide](REPRODUCIBILITY_GUIDE.md)
- [Model card](MODEL_CARD.md)
- [Notebook-by-notebook walkthrough](#notebook-by-notebook-walkthrough)
- [Project requirements and remaining work](#project-requirements-and-remaining-work)
- [Limitations](#limitations)
- [References and contributions](#references-and-contributions)

## Main findings

- Adding images to the controlled neural question-only model increased overall VQA-style score from **19.66% to 39.83%**.
- CLIP + LoRA improved answerability average precision from **0.9372 to 0.9471** and answerable-only VQA-style score from **26.28% to 27.85%**, but did not improve overall VQA-style score (39.12% versus 39.83%).
- Increasing vocabulary size from 500 to 5000 increased answerable validation target coverage from **45.98% to 63.22%**, but exact accuracy improved only from **18.20% to 19.84%** in the separate frozen-feature experiment.
- Larger vocabularies introduce many rare classes. Better coverage does not automatically translate into better answer prediction.
- The core model comparison, saved-run diagnostics, multitask vocabulary experiment, robustness/calibration analysis, paired t-SNE analysis, saved-run audit, and systematic failure-case review are complete. The released answer scorer matches Notebook 05 on every example across 14 saved prediction sets, including all eight Frozen/LoRA robustness conditions and the original three Notebook 07 prediction files. Their saved answerability metrics and threshold decisions also reproduce.

VQA-style scores are not leaderboard submissions. The released answer scorer has been checked on archived baselines, all eight Frozen/LoRA robustness conditions, and all three original Notebook 07 prediction files from Drive. The original files reproduce the logged 19.66%, 39.83%, and 39.12% answer scores, with zero per-example differences from Notebook 05. These files remain in McMaster Drive rather than the repository.

## Dataset and preprocessing

We use the VizWiz-VQA dataset. Each labeled example contains an image identifier, a question, human reference answers and an answerability label. Ten human answers are used in the agreement calculation.

| Split | Examples | Answerable | Unanswerable |
| --- | ---: | ---: | ---: |
| Official training | 20,523 | 14,991 | 5,532 |
| Official validation | 4,319 | 2,934 | 1,385 |
| Internal fit (07/09) | 18,470 | — | — |
| Internal development (07/09) | 2,053 | — | — |

The official training data is divided into a stratified 90/10 fit/development split for the main CLIP experiments (seed 740). The vocabulary is built only from fit data. Checkpoints and answerability thresholds are selected on development. The official validation split is used as the labeled held-out evaluation set in Notebook 07; it is not the dataset's official test split.

Notebook 01b later examines official validation to screen vocabulary sizes. Therefore, it must not be described as an untouched final test for models selected after that analysis. Notebook 09 uses internal development only.

### Answer targets and vocabulary

The early text baseline selects the most frequent normalized human answer. The later CLIP model selects the most frequent non-`unanswerable` answer for officially answerable examples. This distinction matters because a question can be officially answerable even when `unanswerable` is its most frequent original reference.

A fixed answer vocabulary maps training answers to class IDs. Answers outside this vocabulary are out of vocabulary (OOV). The answer classification loss ignores OOV targets, but evaluation retains those questions. The system cannot generate arbitrary new answers; an OOV target may still receive partial reference agreement if another valid human reference is in the vocabulary.

## Model architecture and evaluation

### Multitask CLIP

```mermaid
flowchart TD
    I[Image] --> V[CLIP vision encoder]
    Q[Question] --> T[CLIP text encoder]
    V --> F[Feature fusion]
    T --> F
    F --> A[Answerability head]
    F --> B[Answer classification head]
    A --> G[Threshold gate]
    B --> G
    G --> O[Answer or unanswerable]
```

The pretrained checkpoint is `openai/clip-vit-base-patch32`. Image and text embeddings are normalized and fused by concatenating `[image, text, image * text, abs(image - text)]`. The question-only control zeros all image-derived blocks and uses the same-size heads. This fusion is not cross-attention.

The answerability head produces one logit, converted to a probability using sigmoid. The answer head produces K logits, initially K=500. At inference, the answerability threshold determines whether to abstain or return the highest-scoring answer class.

The training objective combines binary cross-entropy with logits for answerability and multiclass cross-entropy for answer prediction, with equal weights. Answer loss is calculated only for officially answerable examples with an in-vocabulary target. This is supervised downstream training, not CLIP's original contrastive pretraining objective.

LoRA adds trainable low-rank matrices to query and value attention projections in both encoders while freezing the original weights. The prediction heads remain trainable. The frozen CLIP variant trains the heads without adapting the encoders. BLIP, in contrast, is a generative model that can output text outside a fixed answer vocabulary.

### Evaluation metrics

| Metric | Meaning |
| --- | --- |
| Exact accuracy | Fraction of predictions matching the selected target exactly |
| VQA-style score | Average agreement with human references, allowing partial credit |
| Answerable / unanswerable VQA | Agreement score on each ground-truth subgroup |
| Answerability AP | Average precision using the answerable class as positive and unthresholded probabilities |
| Answerability F1 | Harmonic mean of precision and recall at the selected threshold |
| Fraction answered | Fraction accepted by the answerability gate |
| Error among answered | One minus mean VQA credit on accepted examples |
| Target coverage | Fraction of selected answer targets present in the vocabulary |
| Any-reference coverage | Fraction of examples with at least one usable reference in the vocabulary |
| Covered accuracy / macro F1 | Classification performance restricted to examples with covered targets |

The project's VQA-style scorer holds out each annotator in turn, counts matches among the other nine references, caps the count divided by three at one, and averages the ten credits. The earlier implementation uses lowercase and whitespace normalization. Notebook 05 implements additional VQA-compatible normalization (punctuation, articles, number words and contractions).

**Official scoring status:** `notebooks/11_official_vizwiz_scoring_crosscheck.py` loads the reviewed `VQAEval` class from the released API source and checks saved predictions against the official answer formula. It requires exact one-to-one image-ID alignment. Notebook 05's VQA-compatible score matched the released API's score for every example in all 14 checked prediction sets, including all eight Frozen/LoRA robustness conditions and the original three Notebook 07 runs. The scores are recorded in `results/official_style_evaluation/scorer_crosscheck_summary.csv`. Perturbed overall answer scores are higher than clean scores, but coverage drops because the fixed gate abstains more, and abstention can itself receive reference agreement. Do not interpret the score rise as improved image understanding. The original Notebook 07 full-run files were found in the McMaster Drive and rescored. Their official answer scores match Notebook 05 per example, including the frozen run at 39.82635% (39.83% rounded). The robustness archive's clean frozen score is 39.81940% because it contains a separate inference pass. The three original runs' answerability AP, F1, coverage, and thresholds also reproduce; see `notebook07_metric_reconciliation.csv`. This check covers answer agreement, not answerability AP.

### Supplementary analyses

Robustness and calibration use the same 4,319 official validation examples, with the original development-selected thresholds held fixed. They are descriptive analyses; no threshold or checkpoint was selected from these results. The risk–coverage plot is limited to examples answered at the fixed threshold, and the paired t-SNE view is qualitative rather than a performance measure.

![Answered-only risk–coverage under clean and perturbed images](results/robustness_08/outputs/risk_coverage/risk_coverage_plot.svg)

![Answerability reliability under clean and perturbed images](results/robustness_08/outputs/calibration/answerability_calibration_plot.svg)

![Paired frozen and LoRA fused representations in one t-SNE projection](results/tsne_10/paired_representation_tsne.svg)

The [systematic failure-case review](results/failure_analysis/failure_case_review.md) documents false acceptance, false abstention, answer errors, and six visually reviewed clean/corrupted pairs.

## Setup and run order

### Environment

Use Google Colab with a GPU (T4 was the intended environment for the full CLIP runs), or a compatible Python/PyTorch environment. CPU-only notebooks can be run without GPU. Install missing packages using the notebook setup cells; a typical starting environment includes:

```bash
pip install torch torchvision 'transformers>=4.46' 'peft>=0.14' 'accelerate>=1.0' scikit-learn safetensors pillow numpy pandas matplotlib tqdm joblib
```

These are starting dependency requirements rather than a verified environment lockfile. Record actual package versions and hardware for final reproducibility. Notebook 07 documents a specific torchao compatibility workaround if that error occurs; do not uninstall packages mid-training.

Download the official labeled VizWiz data and images following the dataset's access and usage terms. Do not commit the dataset, large checkpoints or credentials to GitHub. Several notebooks use `/content/drive/MyDrive/VQA-Project` as their base directory; update the path if necessary.

```text
VQA-Project/
├── data/
│   ├── Annotations/
│   │   ├── train.json
│   │   └── val.json
│   ├── train/
│   └── val/
├── notebooks/
│   └── ...
├── results/
│   ├── answer_vocabulary_experiments/
│   ├── baseline_comparison/
│   ├── official_style_evaluation/
│   ├── clip_multitask_lora_v2/
│   ├── top_k_analysis/
│   └── multitask_vocabulary_experiments/
└── README.md
```

This is the Drive layout expected by the notebooks. The dataset, images, and trained checkpoints stay in the McMaster Drive and are not part of the repository checkout.

| Notebook | Purpose | Status in available records |
| --- | --- | --- |
| 01 | Initial data exploration | Notebook is present; its early executed outputs were not independently re-audited in this update |
| 01b | Frozen-feature vocabulary screening | Completed, saved outputs inspected |
| 02 | TF-IDF question-only baseline | Prior results recorded |
| 03 | Pretrained BLIP baseline | Prior results recorded |
| 04 | Paired baseline comparison | Code available; full output not retrieved |
| 05 | Baseline scoring verification | Cross-checked against released API; see 11 for reproducible comparison |
| 06 | CLIP multitask design and smoke test | Successful smoke test reported by 07 |
| 07 | Full controlled CLIP comparison | Completed, results report available |
| 08 (diagnostics) | Learning and error analysis | Completed, results report available |
| 08 (top-K) | Fit/development vocabulary coverage | Referenced in earlier notes, but no matching notebook or outputs are present in this checkout |
| 09 | Multitask vocabulary tuning | Completed on fit/development; K=500 retained |
| 10 (gradient stability) | FP16 versus FP32 diagnostic | Completed on a small subset; not a full-run stability proof |
| 10 (t-SNE) | Paired representation visualization | Completed; descriptive only |
| 11 | Official scoring cross-check | Completed for 14 prediction sets, including all eight robustness conditions and all three original Notebook 07 runs |
| 12 | Saved-run reproducibility audit | Completed in McMaster Colab; [manifest snapshot](results/reproducibility_manifest.json) is preserved locally; [script](notebooks/12_reproducibility_audit.py) can rerun and add source annotation hashes |

For a fresh reproduction, follow [REPRODUCIBILITY_GUIDE.md](REPRODUCIBILITY_GUIDE.md): first run the Notebook 12 audit script against the saved Drive artifacts, then train Notebook 07 only when those artifacts are unavailable or a deliberate rerun is intended. The Dec 3 saved-run audit has already run; the local manifest is its snapshot. The current script is a reproducible implementation that additionally hashes source annotations, but it has not yet been rerun from this checkout. Run Notebook 11 on the original full-run predictions for final score verification. Notebook 01b is an independent exploratory branch and uses the validation split descriptively; do not use it as a new selection set. Notebook 09 is completed and its K=500 decision is recorded.

## Notebook-by-notebook walkthrough

### 01 — Initial data exploration

`01_data_exploration.ipynb`

**Goal:** understand the dataset, label distributions, reference answers and frequent-answer coverage before designing the classifier.

The original notebook was not available for inspection. Based on explicit references in later notebooks, preprocessing includes lowercasing and stripping answers, counting answer frequencies with `Counter`, selecting majority answers and examining frequent-answer coverage. Notebook 01b confirms no overlapping image IDs between official train and validation. It also records 2,056 officially answerable training examples and 486 validation examples whose original majority answer is `unanswerable`. This motivates an explicit target-selection rule. These observations are verified in 01b, not claimed as directly inspected outputs of 01.

### 01b — Answer vocabulary size experiments

`01b_answer_vocabulary_experiments.ipynb`

**Goal:** study whether increasing the number of answer classes improves coverage and prediction performance enough to justify the additional rare classes.

Procedure:

1. Load official train and validation annotations and focus on officially answerable examples. Select majority non-empty, non-`unanswerable` targets while retaining human references.
2. Rank all usable training references (37,295 unique references) to create vocabularies of 500, 1000, 2000 and 5000 classes.
3. Freeze CLIP and extract normalized image and question embeddings once; concatenate them into 1024-dimensional vectors. Feature matrices contain 14,991 training and 2,934 validation examples.
4. Train one MLP per K: `1024 → 256 → K`, ReLU, dropout 0.2, cross-entropy, AdamW, learning rate 0.001, batch size 128, 15 epochs, seed 42. Feature extraction batch size is 32. Mask classes with zero target examples at prediction time.
5. Evaluate all 2,934 answerable validation examples, including OOV cases. Compare coverage, exact accuracy, reference agreement and class sparsity.

**Coverage results (saved notebook outputs):**

| K | Train target coverage | Validation target coverage | Validation any-reference coverage | Covered training examples |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 51.22% | 45.98% | 67.59% | 7,678 |
| 1000 | 59.67% | 51.60% | 73.86% | 8,945 |
| 2000 | 68.81% | 55.90% | 78.43% | 10,315 |
| 5000 | 84.72% | 63.22% | 84.49% | 12,700 |

**Prediction results:**

| K | Exact (all) | Reference agreement | Covered exact | Covered macro F1 | Reference oracle |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 18.20% | 22.65% | 39.58% | 13.91% | 50.54% |
| 1000 | 18.51% | 22.85% | 35.87% | 11.48% | 55.82% |
| 2000 | 18.75% | 23.22% | 33.54% | 10.97% | 59.30% |
| 5000 | 19.84% | 24.29% | 31.37% | 9.43% | 63.74% |

| K | Zero targets | Fewer than 5 targets | Median support | Head parameters | Head training time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 4 | 135 (27.00%) | 7 | 390,900 | 2.34 |
| 1000 | 26 | 618 (61.80%) | 4 | 519,400 | 2.68 |
| 2000 | 132 | 1,617 (80.85%) | 2 | 776,400 | 3.13 |
| 5000 | 896 | 4,617 (92.34%) | 1 | 1,547,400 | 4.03 |

**Interpretation:** K=5000 increased validation target coverage by 17.24 percentage points but exact and reference scores by only 1.64 points each. Most added classes have very few training targets. Some classes have no positive supervision because vocabulary construction uses all usable references while classifier training uses one selected target. This long-tail distribution is a plausible explanation for the modest improvement. Covered-only accuracy is not directly comparable across K because the evaluated subset changes. Oracle agreement is a theoretical vocabulary ceiling, not trained model accuracy. Head runtime excludes feature extraction.

This experiment uses a single seed and an answer-only MLP, not the main multitask architecture. K=5000 is the exploratory winner, not a final selected vocabulary for CLIP + LoRA.

**Outputs:** `results/answer_vocabulary_experiments/` — `coverage_and_frequency.csv`, `class_frequencies.csv`, `model_comparison.csv`, `training_history.csv`, `predictions_K*.csv` and plots.

### 02 — Question-only baseline

`02_vqa_question_only_baseline_updated.ipynb`

**Goal:** measure language bias by predicting answers using only question text.

1. Load train and validation annotations; select normalized majority answers and keep all references for evaluation.
2. Build a training-only vocabulary (top 1000 in the inspected updated source); exclude OOV examples from classifier fitting, not evaluation.
3. Fit TF-IDF unigrams and bigrams (`min_df=2`) and LinearSVC (`C=1`, `max_iter=5000`, seed 740).
4. Predict every validation question, compare with an always-`unanswerable` constant baseline and inspect errors.

Earlier project records quote 52.12% overall for the constant baseline and 52.55% overall / 32.13% answerable-only for the question-only baseline. These preliminary numbers require verification from saved predictions; executed baseline outputs and exact run settings were not retrieved. In particular, the early constant-baseline number should not be treated as a verified benchmark or directly compared with later CLIP metrics until rescored consistently.

**Outputs:** `validation_metrics.csv`, `validation_predictions.csv`, `tfidf_linearsvc.joblib`.

### 03 — Pretrained BLIP baseline

`03_blip_pretrained_baseline.ipynb`

**Goal:** assess pretrained visual-language transfer without additional VizWiz training.

1. Load `Salesforce/blip-vqa-base`, its processor, validation images and questions.
2. Generate answers in inference mode (`max_new_tokens=20`); start with a pilot of 200 examples and use `EVAL_LIMIT=None` for full evaluation.
3. Save predictions incrementally in JSONL and resume by image ID if the session disconnects.
4. Compute VQA-style credit and export per-example results.

Earlier recorded scores: 19.94% overall, 25.62% answerable-only, 7.91% unanswerable-only. BLIP performs poorly at abstention in these records. This comparison cannot isolate the impact of images because BLIP and TF-IDF also differ in architecture, training and output space. The pretrained checkpoint has prior VQA training; strict dataset-level zero-shot separation has not been established.

### 04 — Baseline comparison

`04_baseline_comparison.ipynb`

**Goal:** compare the same validation examples using the same scoring procedure without rerunning inference.

1. Load saved question-only CSV and BLIP prediction records.
2. Align unique image IDs and check full coverage of the 4,319 validation examples.
3. Recompute scores for both models overall and by answerability group.
4. Analyze paired disagreements and examples where one model outperforms the other.

**Outputs:** `results/baseline_comparison/baseline_comparison_metrics.csv` and `baseline_comparison_examples.csv`. The source is available, but no executed paired comparison table was retrieved. Do not invent paired counts.

### 05 — Evaluation verification

`05_vizwiz_scoring_verification.ipynb`

**Goal:** make scoring consistent and check whether normalization affects the three early baselines.

1. Load official validation references and saved constant, TF-IDF and BLIP predictions.
2. Align prediction IDs and apply simple and VQA-compatible normalization.
3. Compare per-example agreement and summary scores; inspect changed examples.
4. Locate the official local evaluator archive for an independent cross-check.

**Outputs:** `results/official_style_evaluation/three_model_vqa_compatible_summary.csv` and `per_example_vqa_compatible_scores.csv`.

**Status:** the released API answer scorer has been cross-checked on 14 prediction sets, including all eight Frozen/LoRA robustness conditions and the original three Notebook 07 runs. See `results/official_style_evaluation/scorer_crosscheck_report.md` and `scorer_crosscheck_summary.csv`. The original runs also reproduce the recorded answerability metrics and threshold decisions; no retraining is needed for this verification.

### 06 — CLIP multitask design and LoRA smoke test

`06_clip_multitask_lora_finetuning_corrected.ipynb`

**Goal:** implement and validate the two-head architecture and controlled model variants before expensive training.

- `question_only`: frozen text encoder, no image access, two trainable heads.
- `frozen`: frozen vision and text encoders, two trainable heads.
- `lora`: frozen original encoder weights, trainable attention adapters and two trainable heads.

Set up the fit/development split, vocabulary, dataset loaders, PyTorch modules, optimizer, losses, mixed precision and evaluation. Begin with a small smoke test to confirm forward/backward passes and monitor memory. Record gradient norms and actual parameter updates, not just successful execution. Notebook 07 reports a successful LoRA smoke test; numerical smoke-test outputs were not retrieved. The corrected version is the basis for the full runs; older 06 fine-tuning drafts are not additional completed experiments.

### 07 — Full CLIP experiments

`07_vizwiz_full_clip_experiments.ipynb`

**Goal:** isolate the contributions of visual information and encoder adaptation in a controlled comparison.

All three variants use the same seed, fit/development split, K=500 vocabulary and head architecture. Fit target coverage is 52.2%; development coverage is 49.4%.

| Training setting | Value |
| --- | --- |
| Checkpoint | `openai/clip-vit-base-patch32` |
| Epochs | 3 |
| Batch size / accumulation | 4 / 4 |
| Head learning rate | 3e-4 |
| Optimizer | AdamW, weight decay 0.01 |
| Loss weights | 1 for answerability, 1 for answer classification |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| LoRA learning rate | 1e-4 |

Train each variant, monitor loss and gradients, save the development-selected checkpoint and threshold, and evaluate on all 4,319 official validation examples.

**Recorded results (from the existing Notebook 07 report):**

| Metric | Neural question-only | Frozen image + question | CLIP + LoRA |
| --- | ---: | ---: | ---: |
| Overall VQA-style | 19.66% | **39.83%** | 39.12% |
| Answerable-only VQA | 13.48% | 26.28% | **27.85%** |
| Unanswerable-only VQA | 32.75% | **68.52%** | 63.00% |
| Answerability AP | 0.8411 | 0.9372 | **0.9471** |
| Answerability F1 | 0.8218 | 0.8646 | **0.8763** |
| Selected threshold | 0.57 | 0.56 | 0.24 |
| Fraction answered | 86.64% | 71.59% | 76.43% |
| Error among answered | 89.86% | 80.08% | **77.64%** |
| Trainable parameters | 1,838,581 | 1,838,581 | 2,330,101 |
| Trainable fraction | 1.20% | 1.20% | 1.52% |
| Train loss (epoch 1 → 3) | 4.490 → 3.547 | 4.373 → 2.653 | 4.165 → 2.148 |
| Dev loss (epoch 1 → 3) | 3.949 → 3.718 | 3.558 → 2.534 | 3.101 → 2.134 |

**Interpretation:** image features increase overall score by approximately 20.2 percentage points. LoRA adds 491,520 trainable adapter parameters and improves AP and answerable-only credit, but its overall score is 0.71 points lower. The selected lower answerability threshold accepts more questions. This changes the answer/abstain trade-off and contributes to lower unanswerable-only credit. Results are descriptive, not significance tests.

Mean LoRA update norms increased across epochs (0.2461, 0.3382, 0.4201), confirming learned adapter changes. Development loss decreased through epoch three; this does not guarantee further training will improve held-out performance.

**Outputs:** `results/clip_multitask_lora_v2/{variant}/full/` — histories, `test_metrics.json`, `test_predictions.csv`, `development_predictions.csv`, selected thresholds and checkpoints. The `test` filename refers to official validation in this experiment.

### 08 — Training diagnostics and error analysis

`08_clip_training_diagnostics_error_analysis.ipynb`

**Goal:** explain model behavior using saved Notebook 07 results without retraining.

Read histories, metrics, thresholds and predictions. Plot learning curves, gradient norms, parameter updates, precision-recall and risk-coverage curves. Compare heuristic answer types and paired prediction differences. Examine representative success and failure cases.

| Model | True positive | False positive | False negative | True negative |
| --- | ---: | ---: | ---: | ---: |
| Neural question-only | 2743 | 999 | 191 | 386 |
| Frozen CLIP | 2605 | 487 | 329 | 898 |
| CLIP + LoRA | 2732 | 569 | 202 | 816 |

Positive means answerable. Frozen and LoRA predictions differ on 2,200 of 4,319 questions. LoRA has higher VQA credit on 420 examples; frozen CLIP has higher credit on 453; the remaining examples tie. LoRA is not uniformly superior.

Seven logged gradient norms are nonfinite (`inf` or `nan`). Mixed-precision overflow is a plausible explanation, but the logs do not establish the number of skipped optimizer updates. Future runs should track nonfinite gradients and skipped steps explicitly after unscaling. Recorded peak CUDA allocations are 0.660, 0.672 and 1.081 GB respectively; these are allocation-counter values, not full physical GPU memory use. A frozen first epoch of approximately 16,080 seconds compared with approximately 800 seconds in later epochs is anomalous; avoid using the naive average as a throughput estimate.

**Outputs:** `diagnostics_08/` within the CLIP results folder, including `gradient_quality_flags.csv`, `overall_metrics.csv`, `answerability_confusion.csv`, `answer_type_breakdown.csv`, `frozen_vs_lora_paired.csv` and plots.

### 08 — Fit/development top-K analysis

`08_vizwiz_top_k_analysis.ipynb` (separate notebook)

**Goal:** study vocabulary size using the exact Notebook 07 fit/development split and target normalization without accessing official validation for selection.

Recreate the stratified split (seed 740), build training-derived vocabularies for K=100, 250, 500, 750, 1000, 1500 and 2000, and compare coverage, rare-class frequencies and boundary answers. No GPU or model training is needed.

**Outputs:** `results/top_k_analysis/top_k_summary.csv` and `vocabulary_boundaries.csv`. No executed outputs were retrieved, so no numeric findings are claimed. This analysis complements 01b but uses a different split and vocabulary definition.

### 09 — Multitask vocabulary experiments

`09_multitask_vocabulary_experiments.ipynb`

**Goal:** verify whether the benefit of a larger answer vocabulary transfers to the main two-head CLIP architecture.

1. Reuse Notebook 07 checkpoint, fit/development split, seed, target normalization and training schedule. Rank selected majority fit targets rather than all references, matching 07.
2. Build independent vocabularies for K=500, 2000 and 5000. The omission of K=1000 is a compute-saving decision, not proof that it is inferior.
3. Train the three frozen multitask variants with fixed architecture and settings except the vocabulary and answer-output dimension.
4. Compare development end-to-end VQA-style score, answerable-only score, AP/F1, ungated answer accuracy, coverage and training cost. Select K by development VQA-style score, favoring smaller K for ties.
5. Optionally compare LoRA at K=500 and the selected K after reviewing the frozen results. Repeat promising configurations across seeds if resources allow.

The notebook does not load or evaluate official validation. Development scores are selection results, not independent test results. Start with the frozen comparison and save outputs before optional LoRA.

**Expected outputs:** `results/multitask_vocabulary_experiments/` — `coverage.csv`, `frozen_comparison.csv`, per-run histories and development predictions, separate checkpoints and optional `lora_comparison.csv`. Completed runs are designed to be skipped on restart. Earlier 07 results are preserved.

**Status:** completed. K=500 achieved the highest overall development score among the tested full multitask configurations and remains selected for the current architecture. These are development results, not official validation scores.

An earlier draft, `09_blip_lora_multitask_vqa.ipynb`, explores generative BLIP with LoRA and an answerability head. It is a separate optional research direction, not a required part of the current project. No completed results were retrieved. If kept in the repository, give it a distinct number or archive it after team agreement.

## Project requirements and remaining work

The course handout (pages 2, 7 and 10) requires a downloaded model trained locally with PyTorch, a task-relevant training loop, loss and gradient evidence, frozen/trainable parameter counts, checkpoint selection, a baseline, controlled component comparison, correct held-out scoring and failure/resource analysis.

| Requirement | Evidence / remaining action |
| --- | --- |
| Predict answers and answerability | Two-head CLIP with threshold gate (06/07) |
| Train downloaded weights or substantial heads locally | Frozen heads and LoRA experiments (07) |
| Question-only baseline | TF-IDF (02) and controlled neural text-only (07) |
| Controlled component experiment | Remove image features (07) |
| Modeling choice comparison | Frozen vs. LoRA (07); optional K tuning (09) |
| Training curves, gradients and weight updates | 07/08; document nonfinite gradient caveat |
| Vocabulary coverage and unseen-answer evaluation | 01b/07; 09 optional confirmation |
| Official answer scorer | Cross-checked against the released API on 14 prediction sets, including all eight Frozen/LoRA robustness conditions and all three original Notebook 07 files; not a leaderboard submission |
| Answerability AP, fraction answered, error among answered | Recorded in 07/08 |
| Difficult input conditions and failures | Completed: systematic failure counts, annotated clean examples, and six paired clean/corrupted cases in `results/failure_analysis/` |
| Hardware, training/inference runtime and memory | Existing partial measurements; audit and complete missing resource evidence |
| Reproducible setup, sources, splits and saved results | Guide and audit snapshot are present; exact rerun remains limited by Drive-only data/checkpoints, an unpinned training environment, and incomplete original runtime records |
| Member contributions and AI assistance | Complete before submission |

### Finalization checklist

- [x] Rescore all three original Notebook 07 prediction files from Drive; they reproduce the recorded VQA scores and answerability metrics. The robustness archive is a separate inference pass.
- [x] Check archived TF-IDF, BLIP, all eight Frozen/LoRA robustness conditions, and original Notebook 07 predictions against the released answer scorer with exact image-ID alignment.
- [x] Document in this README that official validation was inspected during vocabulary screening; carry that caveat into the final report.
- [x] Run Notebook 09 on fit/development and document its K=500 selection result separately.
- [ ] Verify final loss curves, gradient/weight-update evidence, checkpoints, hardware, runtime and memory measurements.
- [x] Include actual examples of correct answers, wrong answers, false acceptance and false abstention; analyze blur, brightness and rotation using real paired examples.
- [x] Complete the saved-run audit in Colab and preserve its manifest. The downloaded manifest records split IDs, counts, audit environment, and hashes for all expected run files; it does not contain source annotation hashes.
- [ ] Optionally rerun the current Notebook 12 script in Colab to save source annotation hashes and compare its richer manifest with the downloaded audit snapshot.
- [x] Complete the repository code and artifact review; keep the course report and presentation as separate submission materials.
- [ ] Add actual member contributions and disclose AI assistance accurately in each submission.

A further model family is **not required** by the handout. The existing controlled comparison and LoRA experiment already address the core modeling requirements. Prioritize verified evaluation and a clear explanation of the existing results over adding an untested model.

## Limitations

- Fixed-vocabulary classification cannot emit arbitrary OOV answers. Larger vocabularies introduce sparse classes.
- The 01b experiment is answer-only and single-seed; its results cannot directly establish the optimal K for multitask CLIP.
- The official answer scorer cross-check is complete for the archived baselines, all Frozen/LoRA robustness conditions, and the original Notebook 07 held-out files. Keep the original full-run results distinct from the later robustness inference pass.
- Official validation was inspected during vocabulary screening. Report any resulting selection exposure.
- Nonfinite gradient summaries and anomalous runtime measurements require careful interpretation.
- Some early executed outputs and the fit/development top-K analysis are not present in this checkout. The full Notebook 07 checkpoints and prediction CSVs remain in Drive. The original frozen score (39.82635%) and robustness-pass score (39.81940%) differ slightly because they are distinct saved prediction files; the original file reproduces the Notebook 07 report.

## References and contributions

### Data and pretrained model sources

- VizWiz-VQA official dataset and local evaluation resources: [VizWiz](https://vizwiz.org/).
- CLIP pretrained checkpoint: [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32).
- BLIP pretrained checkpoint: [Salesforce/blip-vqa-base](https://huggingface.co/Salesforce/blip-vqa-base).
- CLIP paper: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*.
- LoRA paper: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*.
- Course source: Deep Learning Final Project Handout, Fall 2026, especially pages 2, 7, 10 and 11.

### Internal evidence

The notebook sources, executed 01b outputs, `07_full_clip_experiments_report.md`, `08_clip_training_diagnostics_report.md`, and the project team guide provide the basis for this documentation. Keep these reports and the underlying saved prediction files available to the team.

### Team contributions and assistance

Add each group member's name and actual contribution before submission. This README was drafted with AI assistance from existing project documents and recorded results; the team must review the wording, verify the reported numbers, and disclose any additional AI assistance used in coding, analysis, reporting and presentation. Do not describe generated interpretations as measured findings.
