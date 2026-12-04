# Model card: VizWiz CLIP answerability and answer prediction

**Status:** research prototype for SEP 740 coursework; not validated for real-world assistance.

## Model summary

The system combines the pretrained `openai/clip-vit-base-patch32` image and text encoders with two task heads. One head estimates whether a question is answerable from its photo. The second chooses one answer from a fixed 500-class vocabulary. A threshold gate returns `unanswerable` when the answerability probability is below the selected cutoff. The two main image-aware variants are Frozen CLIP and CLIP + LoRA; a neural question-only model is the controlled text-only comparison.

## Intended use

- Educational and research analysis of visual question answering and abstention.
- Controlled demonstrations using non-sensitive images with a human checking every output.

Do not use this prototype as an unsupervised accessibility aid, for medication or health decisions, or anywhere a wrong answer could create physical, financial, or safety harm. It is not a replacement for a human assistant or a validated assistive technology.

## Data and evaluation

The models were trained from the VizWiz training split (20,523 image-question examples), using 18,470 fit examples and 2,053 development examples. The official validation split contains 4,319 examples. It was used as the held-out evaluation split in the main experiment, but was later inspected during vocabulary screening and supplementary robustness, calibration, and t-SNE analyses. Treat reported validation results as reused validation evidence, not as an untouched final test.

The released VizWiz answer-scoring code was cross-checked on 14 saved prediction sets, including all eight Frozen/LoRA robustness conditions. Scores matched the project scorer for every example. The original Notebook 07 VQA-style scores are 39.83% for Frozen CLIP and 39.12% for LoRA. Frozen has the higher overall score; LoRA has higher answerability AP (0.9471 versus 0.9372) and answerable-only score (27.85% versus 26.28%). Neither model is uniformly better. These are validation results, not leaderboard results.

At development-selected thresholds, Frozen answers 71.6% of clean validation examples and LoRA answers 76.4%. Under blur, dimming, and rotation, coverage fell for both. LoRA's Brier score, log loss, and ten-bin ECE worsened under each tested corruption. These perturbation results are descriptive, are based on the same validation split, and do not justify changing the thresholds.

## Known limitations and risks

- The answer head can emit only one of 500 vocabulary items; it cannot generate arbitrary answers or explain its evidence.
- Photo quality, framing, lighting, rotation, text legibility, and label disagreement can cause an incorrect answer or inappropriate abstention.
- The answerability score is a learned probability, not a guarantee of correctness. Calibration degrades under the tested corruptions, especially for LoRA.
- A low overall score for the neural question-only model contrasts with the high overall score of an always-`unanswerable` baseline. Subgroup accuracy and coverage are essential; a high aggregate can reward abstaining on everything.
- Saved training histories contain non-finite gradient norms. The records do not establish how many optimizer steps were skipped, so full-run numerical stability is unknown.
- The official validation split has already informed project analysis; no independent user study or deployment evaluation has been performed.
- Medicine-related words and images occur in the data. The system is not validated to read medication labels, dosage instructions, or expiry dates.
- The repository does not include the dataset or trained checkpoints, and the original training environment is not fully pinned. Reproduction requires access to the McMaster Drive artifacts.

## Human oversight and privacy

For demonstrations, have a person verify the image and answer before acting on it. Provide a clear abstention path and do not imply that confidence means factual correctness. Images from assistive settings may reveal faces, homes, documents, medication, or other sensitive details. Use only images permitted for the demonstration, avoid collecting or sharing identifiable photos, and delete temporary copies when they are no longer needed.

## Training and audit record

Main full runs used three epochs, batch size 4 with gradient accumulation 4, FP16 autocast with GradScaler, and a Tesla T4 Colab GPU. The later saved-run audit recorded Python 3.13.16, CUDA 13.0, PyTorch 2.14.1+cu130, Transformers 5.24.0, and PEFT 0.22.0; training notebook outputs show Transformers 5.22.1 and PEFT 0.21.2. The audit environment is not the original training environment. See [the reproducibility guide](REPRODUCIBILITY_GUIDE.md) and [the saved audit manifest](results/reproducibility_manifest.json).

## Release boundary

This card documents a coursework research prototype. Team contribution statements and AI-assistance disclosure belong in the separate course submission materials. Any public or real-world deployment would require additional safety, privacy, calibration, and user evaluation.
