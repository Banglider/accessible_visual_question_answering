# Paired CLIP representation t-SNE

This descriptive analysis embeds the same 500 image–question examples from the
official VizWiz validation split under the saved frozen CLIP and CLIP + LoRA
models. The split is the project's held-out test set, so this visualization is
strictly exploratory and must not guide model, threshold, or project decisions.

The feature is Notebook 07's fused head input:

`[image embedding, text embedding, image × text, |image − text|]`

Each full feature vector is L2-normalized. Frozen and LoRA features are
concatenated and embedded in a single cosine-distance t-SNE fit (seed 740,
perplexity 30, 1,500 iterations). The sample is balanced at 250 examples per
answerability label. Colors show the dataset label; circles mark frozen
representations, triangles mark LoRA representations, and faint lines pair the
two representations for each example.

## Observed pattern

The plotted answerability labels overlap broadly; the projection does not show
a clean two-group separation. Many paired points move between model
representations, with some larger displacements than others. This is visual
evidence that the two saved models produce different fused representations for
some examples, but t-SNE geometry is not a quantitative change measure and the
plot does not show that one model performs better. The held-out validation
labels were used only to color this descriptive sample.

## Files

- `paired_representation_tsne.svg`: current scalable vector figure; its legend labels are clarified as ground-truth answerability labels.
- `paired_representation_tsne.png`: earlier preview export with the prior legend wording; use the SVG for reports and slides until the PNG can be regenerated.
- `paired_tsne_coordinates.csv`: 500 paired examples with their labels and
  coordinates in the shared projection.
- `paired_tsne_metadata.json`: sample, t-SNE settings, and checkpoint paths.
- `../../notebooks/10_tsne_representation_analysis.py`: inference-only script
  that recreates the analysis from the saved Drive artifacts.

## Recreate in Colab

1. Use the McMaster account that has access to `VQA-Project` and mount Drive.
2. Confirm both full-run folders contain `best_trainable.pt`,
   `answer_vocab.json`, and `config.json`:
   - `results/clip_multitask_lora_v2/frozen/full/`
   - `results/clip_multitask_lora_v2/lora/full/`
3. Confirm `data/Annotations/val.json` and the corresponding `data/val` images
   are present.
4. Make the script available in the Colab runtime (for example, upload this
   repository file), then run it. It performs inference only: it does not train,
   choose checkpoints, or tune thresholds. Outputs are written to
   `VQA-Project/results/tsne_10/` in Drive.

## Interpretation limits

- t-SNE emphasizes local neighborhoods. Distances between distant points,
  apparent cluster sizes, and the coordinate axes are not reliable measures of
  semantic separation or representation change.
- Paired lines are visual guides in one shared projection; do not treat their
  lengths as distances in the original feature space.
- Answerability colors show dataset labels, not model predictions or answer
  correctness.
- A visual pattern alone cannot establish an improvement in VQA performance.
  Read it alongside the project's reported metrics and their stated limits.
