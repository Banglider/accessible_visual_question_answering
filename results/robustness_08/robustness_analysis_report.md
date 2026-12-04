# VizWiz robustness addendum: risk–coverage and paired abstention

## Scope and protocol

This addendum reports a supplemental, descriptive analysis of the saved per-image predictions for the 4,319 examples in the official VizWiz validation split. The frozen CLIP and CLIP+LoRA checkpoints were not retrained. Their answerability thresholds were kept at the values selected on the training-derived development split: 0.56 for frozen CLIP and 0.24 for LoRA. No threshold or checkpoint was selected using these validation results.

The answerability gate decides whether the system emits the answer head's candidate or abstains as `unanswerable`. Because a saved `vqa_score` on an abstained row scores the emitted `unanswerable` output, it cannot be reused to estimate the score of the hidden candidate answer at a different threshold. The answered-only risk–coverage curves therefore rank only examples answered at the saved threshold and stop at that model/condition's original coverage. They do not represent a full-dataset threshold sweep.

## Aggregate results

Coverage is the fraction of all 4,319 images answered at the fixed development-selected threshold. Selective risk is one minus the mean project VQA-style score among answered examples. Risk at 50% coverage is computed from the highest answerability probabilities among examples answered at the fixed threshold. The released API scorer was cross-checked on all eight Frozen/LoRA condition sets (clean, blur, brightness, and rotation), as well as the archived baselines and original Notebook 07 runs. Notebook 05 matched the official scorer on every example. The emitted-answer scores under perturbation can rise because abstention itself can earn reference agreement; read them alongside the lower coverage and calibration results.

| Model | Condition | Fixed coverage | Selective risk at fixed coverage | Selective risk at 50% coverage |
|---|---|---:|---:|---:|
| Frozen | Clean | 0.715 | 0.801 | 0.780 |
| Frozen | Blur, radius 2 | 0.677 | 0.794 | 0.774 |
| Frozen | Brightness ×0.6 | 0.667 | 0.803 | 0.779 |
| Frozen | Rotation 10° | 0.682 | 0.795 | 0.768 |
| LoRA | Clean | 0.764 | 0.776 | 0.739 |
| LoRA | Blur, radius 2 | 0.735 | 0.772 | 0.736 |
| LoRA | Brightness ×0.6 | 0.739 | 0.777 | 0.741 |
| LoRA | Rotation 10° | 0.743 | 0.777 | 0.740 |

Across the three perturbations, mean coverage changed by −4.0 percentage points for Frozen and −2.6 points for LoRA relative to each model's clean condition. Mean selective risk at 50% coverage changed by about −0.6 points for Frozen and approximately 0.0 points for LoRA. These descriptive results point primarily to more abstention under perturbation; they do not establish that perturbations improve answer quality.

## Paired abstention transitions

Each row compares the same image under clean and perturbed inputs. `To abstain` counts clean-answered → perturbed-abstained transitions; `to answer` counts the reverse. The VQA-score delta is restricted to images answered in both conditions, so both saved scores correspond to emitted candidate answers.

| Model | Condition | Coverage change | Mean answerability-probability change | To abstain | To answer | Both answered: VQA-score change (n) |
|---|---|---:|---:|---:|---:|---:|
| Frozen | Blur, radius 2 | −0.038 | −0.030 | 181 | 16 | +0.002 (2,908) |
| Frozen | Brightness ×0.6 | −0.048 | −0.038 | 225 | 18 | −0.002 (2,864) |
| Frozen | Rotation 10° | −0.033 | −0.025 | 235 | 91 | +0.004 (2,854) |
| LoRA | Blur, radius 2 | −0.030 | −0.030 | 139 | 11 | +0.000 (3,162) |
| LoRA | Brightness ×0.6 | −0.026 | −0.029 | 134 | 23 | −0.001 (3,167) |
| LoRA | Rotation 10° | −0.022 | −0.020 | 187 | 94 | −0.001 (3,114) |

Every perturbation reduced mean answerability probability and produced more clean-answered → perturbed-abstained transitions than reverse transitions. Among examples answered in both conditions, mean score changes were near zero. This is consistent with the aggregate coverage drop being driven mainly by the answerability gate. Rotation also produced notable reverse transitions, so individual responses were not uniformly affected in one direction.

## Answerability calibration under perturbations

Calibration is evaluated on all 4,319 examples using the answerability probability and the dataset's answerable label, before the fixed threshold decides whether to abstain. Brier score and log loss are proper scoring rules (lower is better). ECE is the weighted absolute gap between mean probability and observed answerable rate in ten equal-width bins; it depends on binning and is reported alongside the proper scores.

| Model | Condition | Brier score | Log loss | ECE (10 bins) |
|---|---|---:|---:|---:|
| Frozen | Clean | 0.1326 | 0.4090 | 0.0354 |
| Frozen | Blur, radius 2 | 0.1359 | 0.4178 | 0.0216 |
| Frozen | Brightness ×0.6 | 0.1342 | 0.4131 | 0.0175 |
| Frozen | Rotation 10° | 0.1339 | 0.4114 | 0.0204 |
| LoRA | Clean | 0.1248 | 0.3941 | 0.0557 |
| LoRA | Blur, radius 2 | 0.1375 | 0.4322 | 0.0827 |
| LoRA | Brightness ×0.6 | 0.1325 | 0.4168 | 0.0811 |
| LoRA | Rotation 10° | 0.1319 | 0.4138 | 0.0726 |

All three perturbations modestly worsened Frozen CLIP's Brier score and log loss, even as its binned ECE decreased. For LoRA, all three metrics worsened under every perturbation. The Frozen ECE pattern is a reminder that a lower ECE alone does not establish better calibration; the bin gaps, proper scores, and reliability plot should be read together. These are descriptive validation-set comparisons, not a basis for changing thresholds.

The [answerability reliability diagram](outputs/calibration/answerability_calibration_plot.svg) shows the observed answerable fraction against mean predicted probability in each bin. Its diagonal marks perfect calibration; points below it indicate overconfidence, and points above it indicate underconfidence in that bin.

## Paired case review

The following six cases are illustrative: one middle-ranked observed probability-drop transition for each model and perturbation, selected among examples answered on clean input and abstained on perturbed input (using the upper-middle observation when a group has an even number of transitions). They are not a random sample and cannot estimate how common each behavior is. Each selected candidate answer remained unchanged across the pair; the answerability probability crossed the fixed threshold.

| Model / condition | Image | Question | Candidate answer | Answerability probability, clean → perturbed (threshold) | Unanswerable references |
|---|---|---|---|---:|---:|
| Frozen / blur | `VizWiz_val_00001885.jpg` | What is in this box? | no | 0.617 → 0.463 (0.56) | 5/10 |
| Frozen / dimming | `VizWiz_val_00004090.jpg` | Is the label showing? And what is in this bottle? | lotion | 0.684 → 0.536 (0.56) | 4/10 |
| Frozen / rotation | `VizWiz_val_00000001.jpg` | Can you tell me what this medicine is please? | vitamins | 0.576 → 0.373 (0.56) | 2/10 |
| LoRA / blur | `VizWiz_val_00000411.jpg` | Can you tell me what this message says on my computer screen? | startup repair | 0.374 → 0.239 (0.24) | 2/10 |
| LoRA / dimming | `VizWiz_val_00003861.jpg` | What is this? | can | 0.304 → 0.197 (0.24) | 9/10 |
| LoRA / rotation | `VizWiz_val_00004080.jpg` | When does this expire? | no | 0.349 → 0.183 (0.24) | 9/10 |

In the dimmed bottle and rotated medicine examples, the clean candidate appears inconsistent with most references, so abstention may be safer. In the computer-screen blur example, `startup repair` appears plausible from the references, making it a useful counterexample where the gate may abstain too readily. The remaining cases show substantial reference ambiguity or predominantly unanswerable labels. These are qualitative observations about six selected examples, not evidence of overall abstention correctness.

## Limitations and artifact locations

- This is one descriptive evaluation of the official validation split; no confidence intervals or significance tests were computed.
- The risk–coverage analysis is answered-only because the saved score for an abstained row evaluates `unanswerable`, not the hidden candidate.
- The six paired cases were deliberately selected as middle-ranked probability-drop transitions, not randomly sampled.
- Reference answers can disagree; the unanswerable-reference count is descriptive and is not a replacement for the project's ground-truth answerability label.
- Emitted-answer VQA-style scores in every model/condition set were cross-checked against the released VizWiz answer scorer and matched per example. This validates answer scoring; it does not make the validation split a leaderboard test or make these descriptive analyses statistically conclusive.

## Conclusion and next analysis

The repeated pattern is lower coverage under every tested perturbation, while the paired VQA-style score change among examples answered in both conditions remains near zero. Calibration scores add a model-specific result: LoRA's answerability probabilities worsen on all three metrics under each corruption, while Frozen CLIP's Brier and log-loss scores worsen modestly and its binned ECE moves in the opposite direction. This supports further calibration analysis but does not justify changing thresholds from these validation results. A next step is to inspect reliability curves and, if needed, evaluate calibration methods on a separate development split before measuring them once on the held-out test set.

The six paired cases are included in [`paired_abstention_examples.csv`](paired_abstention_examples.csv), with reference answers, thresholds, predictions, and selection notes. Saved outputs are available as [per-image predictions](outputs/per_image_predictions.csv), [condition summary](outputs/condition_summary.csv), [risk–coverage summary](outputs/risk_coverage/summary.csv), [risk–coverage curve](outputs/risk_coverage/curve.csv), [paired transitions](outputs/risk_coverage/paired_transitions.csv), [full paired-example rows](outputs/risk_coverage/paired_examples_full.csv), [compact paired examples](outputs/risk_coverage/paired_examples_compact.csv), [risk–coverage plot](outputs/risk_coverage/risk_coverage_plot.svg), [calibration summary](outputs/calibration/summary.csv), [calibration bins](outputs/calibration/bins.csv), [answerability reliability plot](outputs/calibration/answerability_calibration_plot.svg), and [run protocol](outputs/protocol.json). See the [package README](README.md) for the artifact map and reproduction steps. The risk–coverage analysis is answered-only: it does not treat the saved score for an abstained row as a score for its hidden candidate.
