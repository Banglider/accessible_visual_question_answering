"""Cross-check saved VizWiz answer predictions against the released API scorer.

This script evaluates answer agreement only. It does not run image inference,
compute answerability AP, or modify model outputs. The official API ZIP, its
vqaEval.py member, the validation annotations, and saved prediction artifacts
must be available locally (Google Drive paths are suitable in Colab).

Example:
    python notebooks/11_official_vizwiz_scoring_crosscheck.py \
      --annotations /content/drive/MyDrive/VQA-Project/data/Annotations/val.json \
      --api-source /content/drive/MyDrive/VQA-Project/results/official_style_evaluation/vqaEval.py \
      --question-only-csv /content/drive/MyDrive/VQA-Project/results/question_only/validation_predictions.csv \
      --blip-jsonl /content/drive/MyDrive/VQA-Project/results/blip_pretrained/predictions_blip_vqa_base.jsonl \
      --robustness-csv /content/drive/MyDrive/VQA-Project/results/clip_multitask_lora_v2/robustness_08/per_image_predictions.csv \
      --output-dir /content/drive/MyDrive/VQA-Project/results/official_style_evaluation
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Callable


OFFICIAL_MEMBER = "PythonEvaluationTools/vqaEvaluation/vqaEval.py"


class _DummyVQA:
    def getImgs(self):
        return []


def load_official_scorer(source_path: Path):
    """Load only the reviewed VQAEval class from the official source file."""
    source = source_path.read_text(encoding="utf-8")
    start = source.index("class VQAEval:")
    end = source.index("\n\nfrom .pycocoevalcap.tokenizer", start)
    class_source = source[start:end]
    namespace = {"re": re, "sys": sys}
    exec(compile(class_source, str(source_path), "exec"), namespace)
    return namespace["VQAEval"](_DummyVQA(), None)


def project_normalizer(repo: Path) -> Callable[[object], str]:
    """Use Notebook 05's exact independent normalizer for a parity check."""
    notebook = json.loads((repo / "notebooks/05_vizwiz_scoring_verification.ipynb").read_text())
    cell = next(
        "".join(c["source"])
        for c in notebook["cells"]
        if c.get("cell_type") == "code" and "def normalize_vqa" in "".join(c.get("source", []))
    )
    namespace = {"re": re}
    exec(compile(cell, "notebooks/05_vizwiz_scoring_verification.ipynb:normalizer", "exec"), namespace)
    return namespace["normalize_vqa"]


def simple_normalizer(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def scorer_score(prediction: str, answers: list[dict], normalize_prediction) -> float:
    """Official leave-one-annotator-out formula, before final percent rounding."""
    pred = normalize_prediction(prediction)
    references = [answer["answer"] for answer in answers]
    if len(references) != 10:
        raise ValueError(f"Expected 10 reference answers, got {len(references)}")
    credits = []
    for held_out in range(10):
        others = [answer for i, answer in enumerate(references) if i != held_out]
        matches = sum(pred == answer for answer in others)
        credits.append(min(matches / 3.0, 1.0))
    return mean(credits)


def notebook_score(prediction: str, answers: list[dict], normalize) -> float:
    """Notebook 05 normalizes both prediction and reference answers."""
    pred = normalize(prediction)
    refs = [normalize(answer["answer"]) for answer in answers]
    if len(refs) != 10:
        raise ValueError(f"Expected 10 reference answers, got {len(refs)}")
    return mean([
        min(sum(pred == ref for j, ref in enumerate(refs) if j != i) / 3.0, 1.0)
        for i in range(10)
    ])


def read_csv_predictions(path: Path, id_column="image", prediction_column="prediction"):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    predictions = {}
    for row in rows:
        image = row[id_column]
        if image in predictions:
            raise ValueError(f"Duplicate prediction image ID in {path}: {image}")
        predictions[image] = row[prediction_column]
    return predictions


def add_unique(predictions, image, prediction, source):
    if image in predictions:
        raise ValueError(f"Duplicate prediction image ID in {source}: {image}")
    predictions[image] = prediction


def load_models(args):
    models = {}
    if args.question_only_csv:
        models["question_only_tfidf"] = read_csv_predictions(args.question_only_csv)
    if args.blip_jsonl:
        predictions = {}
        with args.blip_jsonl.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    add_unique(predictions, row["image"], row["prediction"], args.blip_jsonl)
        models["blip"] = predictions
    if args.robustness_csv:
        with args.robustness_csv.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        conditions = []
        for row in rows:
            condition = row.get("condition")
            if condition and condition not in conditions:
                conditions.append(condition)
        for variant in ("frozen", "lora"):
            for condition in conditions:
                selected = [r for r in rows if r.get("variant") == variant and r.get("condition") == condition]
                if not selected:
                    continue
                predictions = {}
                for row in selected:
                    add_unique(predictions, row["image"], row["prediction"], args.robustness_csv)
                suffix = "clean" if condition == "clean" else condition
                models[f"{variant}_clip_{suffix}"] = predictions
    for model, path in (
        ("question_only_neural", args.neural_question_only_csv),
        ("frozen_clip_notebook07", args.frozen_notebook07_csv),
        ("lora_clip_notebook07", args.lora_notebook07_csv),
    ):
        if path:
            models[model] = read_csv_predictions(path)
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--annotations", type=Path, required=True, help="Official validation annotations JSON")
    parser.add_argument("--api-source", type=Path, required=True, help="Extracted official API vqaEval.py")
    parser.add_argument("--question-only-csv", type=Path)
    parser.add_argument("--blip-jsonl", type=Path)
    parser.add_argument("--robustness-csv", type=Path)
    parser.add_argument("--neural-question-only-csv", type=Path,
                        help="Optional Notebook 07 held-out prediction CSV")
    parser.add_argument("--frozen-notebook07-csv", type=Path,
                        help="Optional original Notebook 07 Frozen CLIP held-out prediction CSV")
    parser.add_argument("--lora-notebook07-csv", type=Path,
                        help="Optional original Notebook 07 LoRA held-out prediction CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results/official_style_evaluation"))
    args = parser.parse_args()

    official = load_official_scorer(args.api_source)
    project_norm = project_normalizer(args.repo)
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    references = {row["image"]: row["answers"] for row in annotations}
    if len(references) != len(annotations):
        raise ValueError("Duplicate image IDs in validation annotations")

    models = load_models(args)
    models["constant_unanswerable"] = {image: "unanswerable" for image in references}
    output = []
    for model, predictions in models.items():
        if len(predictions) != len(references) or set(predictions) != set(references):
            missing = len(set(references) - set(predictions))
            extra = len(set(predictions) - set(references))
            raise ValueError(f"{model}: prediction IDs mismatch (missing={missing}, extra={extra})")
        official_rows, project_rows, simple_rows = [], [], []
        for image, pred in predictions.items():
            answers = references[image]
            # Match the official API's answer path exactly.
            official_pred = official.processDigitArticle(official.processPunctuation(str(pred)))
            official_rows.append(scorer_score(official_pred, answers, str))
            project_rows.append(notebook_score(str(pred), answers, project_norm))
            simple_rows.append(notebook_score(str(pred), answers, simple_normalizer))
        mismatches = sum(abs(a - b) > 1e-12 for a, b in zip(official_rows, project_rows))
        output.append({
            "model": model,
            "examples": len(predictions),
            "official_vqa_percent": 100 * mean(official_rows),
            "official_api_rounded_percent": round(100 * mean(official_rows), 2),
            "notebook05_vqa_compatible_percent": 100 * mean(project_rows),
            "notebook05_vs_official_example_mismatches": mismatches,
            "simple_lowercase_whitespace_percent": 100 * mean(simple_rows),
            "official_source_member": OFFICIAL_MEMBER,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "scorer_crosscheck_summary.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader(); writer.writerows(output)
    print(f"Aligned and scored {len(references)} examples for {len(output)} systems.")
    print(f"Saved summary: {output_path}")
    for row in output:
        print(f"{row['model']}: {row['official_api_rounded_percent']:.2f}% "
              f"({row['notebook05_vs_official_example_mismatches']} per-example mismatches vs Notebook 05)")


if __name__ == "__main__":
    main()
