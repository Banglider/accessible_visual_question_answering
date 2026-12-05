# Frozen CLIP epoch extension

We asked whether training the answer and answerability heads longer improves frozen CLIP. The original run had a budget of three epochs. The extension started from the same pretrained CLIP backbone and used the same training split, seed, and model settings, with a budget of eight epochs. Epoch 6 had the lowest development loss. The saved development thresholds were 0.56 for the original run and 0.46 for the extension.

Both comparisons use the same 4,319 images and questions from the official VizWiz validation split. The saved original predictions came from Notebook 07. The epoch 6 predictions were generated from its saved checkpoint using PyTorch on Apple Metal in float32. The original predictions used CUDA with float16 autocast, so inference precision differs between the two runs.

## Results

| Evaluation | Measure | Original | Epoch 6 | Change |
| --- | --- | ---: | ---: | ---: |
| Saved development thresholds | Official VQA accuracy | 39.83% | 40.00% | +0.17 pp |
| Saved development thresholds | Answerability average precision | 93.72% | 94.02% | +0.30 pp |
| Saved development thresholds | Questions answered | 71.59% | 75.39% | +3.80 pp |
| Equal coverage | Official VQA accuracy across all questions | 39.83% | 42.66% | +2.84 pp |
| Equal coverage | Official VQA accuracy among answered questions | 19.92% | 23.77% | +3.86 pp |

At the saved thresholds, the paired bootstrap 95% interval for the overall VQA change was −0.78 to +1.13 percentage points. At equal coverage it was +1.88 to +3.81 points. We resampled the same validation IDs for both models in each of 10,000 draws. The intervals describe uncertainty across examples for these two trained models. They do not measure variation across training seeds.

For equal coverage, each model answers its 3,092 most confident questions (71.59% of the split). The remaining questions receive the prediction `unanswerable` for overall VQA scoring. The cutoff depends on the validation predictions, so this comparison is a diagnostic. The original thresholds are the operating points for the main results. The equal coverage result suggests that the longer run gave better answers when allowed to answer equally often on this split.

[Saved threshold summary](official_comparison.json) · [Matched coverage summary](matched_coverage_comparison.json)

## Reproduce

Run the commands from the repository root. The evaluation uses the saved weights and performs inference only. It accepts a PyTorch CUDA or Apple Metal GPU. The reference run used Python 3.14.5, PyTorch 2.15.0, torchvision 0.29.2, and Transformers 5.24.0, with NumPy, pandas, Pillow, scikit-learn, and tqdm installed.

1. Use the [VizWiz VQA dataset page](https://vizwiz.org/tasks-and-datasets/vqa/) to obtain the validation JPEGs and the official API archive. Extract the archive member `PythonEvaluationTools/vqaEvaluation/vqaEval.py` for scoring. Use the checked-in `data/Annotations/val.json` or the corresponding official validation annotations.
2. Obtain the following saved files from the shared project Drive. Paths are relative to the `VQA-Project` folder. The JSON vocabulary used for inference matched the complete saved epoch 6 vocabulary text, including the order of all 500 classes.

   | Run directory | Required files |
   | --- | --- |
   | `results/clip_multitask_lora_v2/frozen/full` | `answer_vocab.json`, `threshold.json`, `test_predictions.csv` |
   | `results/clip_multitask_lora_v2/frozen/epoch_extension_8` | `best_trainable.pt`, `answer_vocab.json`, `threshold.json`, `config.json` |

3. Set the three paths below and run the evaluator and scorer. The evaluator loads the public `openai/clip-vit-base-patch32` backbone and checks image IDs, the vocabulary, and saved thresholds. The scorer checks the official API source hash and can be rerun from the output predictions without a GPU.

   ```bash
   VIZWIZ_BASE="/path/to/VQA-Project"
   VIZWIZ_IMAGES="/path/to/extracted/validation-images"
   VIZWIZ_SCORER="/path/to/vqaEval.py"
   OUTPUT_DIR="/path/to/epoch6-evaluation"

   python notebooks/15_evaluate_frozen_clip_epoch6.py \
     --base "$VIZWIZ_BASE" --annotations data/Annotations/val.json \
     --images "$VIZWIZ_IMAGES" --output "$OUTPUT_DIR"

   python notebooks/16_score_frozen_clip_epoch6.py \
     --annotations data/Annotations/val.json \
     --baseline "$VIZWIZ_BASE/results/clip_multitask_lora_v2/frozen/full/test_predictions.csv" \
     --api-source "$VIZWIZ_SCORER" --evaluation-dir "$OUTPUT_DIR"
   ```

   The two generated summaries contain the numerical results. The copies in this folder also record the vocabulary verification for the reference run. The validation images, model weights, and per-image prediction exports are kept outside Git.

### Reference input SHA-256 values

| Input | SHA-256 |
| --- | --- |
| Validation annotations | `f96a6a42da56fa067d023ec25a841df840d6c5989b1b0e7b0e6f0d269c617ab7` |
| Original frozen predictions | `23961729b82578bd6911bf7b1d27fef74e0f6f3307eeb639d804a76d10c97834` |
| Epoch 6 checkpoint | `2ee4ef223b59c49890415cae3e31f0e1afba7edb3ae9353c2e92e04a00b7eca0` |
| Verified answer vocabulary | `4b1a859fae3e164ea331f4578b5ca3bb384b2fa5df1785f63d334c5df0c7c5e9` |
