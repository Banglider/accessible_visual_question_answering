"""Recreate risk-coverage and paired-abstention artifacts from saved predictions.

This is post-processing only: it does not load model weights or run inference.
Run after Notebook 08 has written per_image_predictions.csv, with the official
VizWiz validation annotations available for the six illustrative examples.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VARIANTS = ("frozen", "lora")
CONDITIONS = ("clean", "blur_r2", "brightness_0.6", "rotation_10deg")
PERTURBATIONS = CONDITIONS[1:]
UNANSWERABLE = "unanswerable"

EXPECTED_CASES = {
    ("frozen", "blur_r2"): "VizWiz_val_00001885.jpg",
    ("frozen", "brightness_0.6"): "VizWiz_val_00004090.jpg",
    ("frozen", "rotation_10deg"): "VizWiz_val_00000001.jpg",
    ("lora", "blur_r2"): "VizWiz_val_00000411.jpg",
    ("lora", "brightness_0.6"): "VizWiz_val_00003861.jpg",
    ("lora", "rotation_10deg"): "VizWiz_val_00004080.jpg",
}

CASE_NOTES = {
    ("frozen", "blur_r2"): "Ambiguous box contents; references are split and include unanswerable.",
    ("frozen", "brightness_0.6"): "Supplement bottle label; clean candidate lotion is unsupported by the mixed references.",
    ("frozen", "rotation_10deg"): "Medicine label; references mostly say night time, while clean candidate is vitamins.",
    ("lora", "blur_r2"): "Screen repair message; clean candidate startup repair appears plausible, so this may be an over-cautious abstention.",
    ("lora", "brightness_0.6"): "What-is-this image; references overwhelmingly say unanswerable.",
    ("lora", "rotation_10deg"): "Expiry-date question; references overwhelmingly say unanswerable and the shown label does not appear to expose the date.",
}


def normalize(text: object) -> str:
    return " ".join(str(text).strip().lower().split())


def load_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "image", "variant", "condition", "answerable", "prediction",
        "predicted_answer", "answerability_probability", "predicted_answerable",
        "vqa_score", "threshold",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    if frame.duplicated(["image", "variant", "condition"]).any():
        raise ValueError("Duplicate image/model/condition prediction rows found")
    expected = set(variants_conditions())
    actual = set(zip(frame.variant, frame.condition))
    if actual != expected:
        raise ValueError(f"Unexpected model/condition groups: {sorted(actual)}")
    counts = frame.groupby(["variant", "condition"]).size()
    if set(counts.index) != expected or counts.nunique() != 1 or int(counts.iloc[0]) != 4319:
        raise ValueError("Expected eight prediction groups with 4,319 paired images each")
    expected_thresholds = {"frozen": 0.56, "lora": 0.24}
    actual_thresholds = frame.groupby("variant").threshold.agg(lambda values: set(values.astype(float)))
    for variant, threshold in expected_thresholds.items():
        if actual_thresholds[variant] != {threshold}:
            raise ValueError(f"Unexpected fixed threshold for {variant}: {actual_thresholds[variant]}")
    return frame


def variants_conditions() -> list[tuple[str, str]]:
    return [(variant, condition) for variant in VARIANTS for condition in CONDITIONS]


def make_curve_and_summary(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve_rows: list[dict] = []
    summaries: list[dict] = []

    for variant, condition in sorted(variants_conditions()):
        group = predictions[
            (predictions.variant == variant) & (predictions.condition == condition)
        ].copy()
        n_total = len(group)
        answered = group[group.predicted_answerable.astype(int) == 1].sort_values(
            "answerability_probability", ascending=False, kind="mergesort"
        ).reset_index(drop=True)
        if answered.empty:
            raise ValueError(f"No answered predictions for {variant}/{condition}")

        scores = answered.vqa_score.astype(float).to_numpy()
        labels = answered.answerable.astype(int).to_numpy()
        probabilities = answered.answerability_probability.astype(float).to_numpy()
        cumulative_risk = 1.0 - np.cumsum(scores) / np.arange(1, len(answered) + 1)
        cumulative_precision = np.cumsum(labels) / np.arange(1, len(answered) + 1)
        threshold = float(group.threshold.iloc[0])

        for index, row in answered.iterrows():
            rank = index + 1
            curve_rows.append({
                "variant": variant,
                "condition": condition,
                "rank_answered": rank,
                "n_total": n_total,
                "coverage": rank / n_total,
                "selective_vqa_risk": float(cumulative_risk[index]),
                "answerability_precision": float(cumulative_precision[index]),
                "answerability_probability": float(probabilities[index]),
                "fixed_threshold": threshold,
            })

        truth = group.answerable.astype(int).to_numpy()
        answered_mask = group.predicted_answerable.astype(int).to_numpy()
        unanswerable = truth == 0
        curve_group = curve_rows[-len(answered):]

        def at_coverage(target: float, column: str) -> float:
            rank = math.ceil(target * n_total)
            if rank > len(curve_group):
                return float("nan")
            return float(curve_group[rank - 1][column])

        summaries.append({
            "variant": variant,
            "condition": condition,
            "n_total": n_total,
            "answered_at_fixed_threshold": int(len(answered)),
            "fixed_threshold": threshold,
            "fixed_coverage": float(len(answered) / n_total),
            "risk_at_fixed_coverage": float(cumulative_risk[-1]),
            "answerability_precision_at_fixed": float(labels.mean()),
            "unanswerable_abstain_recall_at_fixed": float(
                ((truth == 0) & (answered_mask == 0)).sum() / max(int(unanswerable.sum()), 1)
            ),
            "risk_at_25pct_coverage": at_coverage(0.25, "selective_vqa_risk"),
            "answerability_precision_at_25pct_coverage": at_coverage(
                0.25, "answerability_precision"
            ),
            "risk_at_50pct_coverage": at_coverage(0.50, "selective_vqa_risk"),
            "answerability_precision_at_50pct_coverage": at_coverage(
                0.50, "answerability_precision"
            ),
        })

    return pd.DataFrame(curve_rows), pd.DataFrame(summaries)


def make_paired_transitions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for variant in VARIANTS:
        clean = predictions[
            (predictions.variant == variant) & (predictions.condition == "clean")
        ].set_index("image")
        for condition in PERTURBATIONS:
            perturbed = predictions[
                (predictions.variant == variant) & (predictions.condition == condition)
            ].set_index("image")
            if set(clean.index) != set(perturbed.index):
                raise ValueError(f"Unpaired image IDs for {variant}/{condition}")
            paired = clean.join(perturbed, lsuffix="_clean", rsuffix="_pert")
            truth = paired.answerable_clean.astype(int)
            if not (paired.answerable_clean.astype(int) == paired.answerable_pert.astype(int)).all():
                raise ValueError(f"Answerability labels differ across conditions for {variant}/{condition}")
            clean_answered = paired.predicted_answerable_clean.astype(int)
            pert_answered = paired.predicted_answerable_pert.astype(int)
            both_answered = (clean_answered == 1) & (pert_answered == 1)
            to_abstain = (clean_answered == 1) & (pert_answered == 0)
            to_answer = (clean_answered == 0) & (pert_answered == 1)
            both_abstained = (clean_answered == 0) & (pert_answered == 0)
            unanswerable = truth == 0
            answerable = truth == 1
            rows.append({
                "variant": variant,
                "condition": condition,
                "n_paired": int(len(paired)),
                "coverage_delta_pert_minus_clean": float(pert_answered.mean() - clean_answered.mean()),
                "mean_probability_delta": float(
                    (paired.answerability_probability_pert.astype(float)
                     - paired.answerability_probability_clean.astype(float)).mean()
                ),
                "mean_vqa_delta_when_both_answered": float(
                    (paired.loc[both_answered, "vqa_score_pert"].astype(float)
                     - paired.loc[both_answered, "vqa_score_clean"].astype(float)).mean()
                ),
                "both_answered_n": int(both_answered.sum()),
                "both_answered_answerable_n": int((both_answered & answerable).sum()),
                "both_answered_unanswerable_n": int((both_answered & unanswerable).sum()),
                "answered_to_abstained_n": int(to_abstain.sum()),
                "answered_to_abstained_answerable_n": int((to_abstain & answerable).sum()),
                "answered_to_abstained_unanswerable_n": int((to_abstain & unanswerable).sum()),
                "abstained_to_answered_n": int(to_answer.sum()),
                "abstained_to_answered_answerable_n": int((to_answer & answerable).sum()),
                "abstained_to_answered_unanswerable_n": int((to_answer & unanswerable).sum()),
                "both_abstained_n": int(both_abstained.sum()),
                "both_abstained_answerable_n": int((both_abstained & answerable).sum()),
                "both_abstained_unanswerable_n": int((both_abstained & unanswerable).sum()),
                "answerable_coverage_delta": float(
                    paired.loc[answerable, "predicted_answerable_pert"].astype(int).mean()
                    - paired.loc[answerable, "predicted_answerable_clean"].astype(int).mean()
                ),
                "unanswerable_abstain_recall_delta": float(
                    (1 - paired.loc[unanswerable, "predicted_answerable_pert"].astype(int).mean())
                    - (1 - paired.loc[unanswerable, "predicted_answerable_clean"].astype(int).mean())
                ),
            })
    return pd.DataFrame(rows)


def make_calibration_tables(
    predictions: pd.DataFrame, n_bins: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict] = []
    bins: list[dict] = []
    for variant, condition in sorted(variants_conditions()):
        group = predictions[
            (predictions.variant == variant) & (predictions.condition == condition)
        ]
        probability = np.clip(
            group.answerability_probability.astype(float).to_numpy(), 1e-15, 1 - 1e-15
        )
        truth = group.answerable.astype(int).to_numpy()
        brier = float(np.mean((probability - truth) ** 2))
        log_loss = float(-np.mean(
            truth * np.log(probability) + (1 - truth) * np.log(1 - probability)
        ))
        bin_ids = np.minimum((probability * n_bins).astype(int), n_bins - 1)
        ece = 0.0
        for bin_id in range(n_bins):
            mask = bin_ids == bin_id
            count = int(mask.sum())
            if count == 0:
                continue
            mean_probability = float(probability[mask].mean())
            observed_rate = float(truth[mask].mean())
            gap = abs(mean_probability - observed_rate)
            ece += count / len(group) * gap
            bins.append({
                "variant": variant,
                "condition": condition,
                "bin_lower": bin_id / n_bins,
                "bin_upper": (bin_id + 1) / n_bins,
                "n": count,
                "mean_predicted_probability": mean_probability,
                "observed_answerable_rate": observed_rate,
                "absolute_calibration_gap": gap,
            })
        summaries.append({
            "variant": variant,
            "condition": condition,
            "n": len(group),
            "brier_score": brier,
            "log_loss": log_loss,
            "ece_10_equal_width": float(ece),
        })

    summary = pd.DataFrame(summaries)
    clean = summary[summary.condition == "clean"].set_index("variant")
    for metric in ("brier_score", "log_loss", "ece_10_equal_width"):
        summary[f"{metric}_delta_vs_clean"] = [
            float(row[metric] - clean.loc[row.variant, metric])
            for _, row in summary.iterrows()
        ]
    return summary, pd.DataFrame(bins)


def make_paired_examples(
    predictions: pd.DataFrame, annotations_path: Path
) -> pd.DataFrame:
    annotations = pd.DataFrame(json.loads(annotations_path.read_text(encoding="utf-8")))
    required = {"image", "question", "answerable", "answers"}
    if required - set(annotations.columns):
        raise ValueError(f"Annotations missing columns: {sorted(required - set(annotations.columns))}")
    if len(annotations) != 4319 or annotations.image.duplicated().any():
        raise ValueError("Expected the official 4,319-image VizWiz validation annotations")

    examples: list[dict] = []
    for variant in VARIANTS:
        clean = predictions[
            (predictions.variant == variant) & (predictions.condition == "clean")
        ].set_index("image")
        for condition in PERTURBATIONS:
            perturbed = predictions[
                (predictions.variant == variant) & (predictions.condition == condition)
            ].set_index("image")
            paired = clean.join(perturbed, lsuffix="_clean", rsuffix="_pert")
            transitions = paired[
                (paired.predicted_answerable_clean.astype(int) == 1)
                & (paired.predicted_answerable_pert.astype(int) == 0)
            ].copy()
            transitions["probability_drop"] = (
                transitions.answerability_probability_clean.astype(float)
                - transitions.answerability_probability_pert.astype(float)
            )
            # Select the upper middle observed case; this yields a real example
            # when the number of transitions is even.
            ordered = transitions.sort_values("probability_drop", kind="mergesort")
            chosen = ordered.iloc[len(ordered) // 2]
            image = chosen.name
            if image != EXPECTED_CASES[(variant, condition)]:
                raise ValueError(
                    f"Selected case changed for {variant}/{condition}: {image}; "
                    "review the report's case notes before regenerating artifacts"
                )
            annotation = annotations.loc[annotations.image == image]
            if len(annotation) != 1:
                raise ValueError(f"Expected one annotation for {image}")
            ann = annotation.iloc[0]
            refs = [str(answer["answer"]) for answer in ann.answers]
            if len(refs) != 10:
                raise ValueError(f"Expected ten reference answers for {image}; found {len(refs)}")
            clean_answer = str(chosen.predicted_answer_clean)
            pert_answer = str(chosen.predicted_answer_pert)
            examples.append({
                "sample_rule": "upper-middle probability-drop transition",
                "variant": variant,
                "condition": condition,
                "image": image,
                "question": str(ann.question),
                "ground_truth_answerable": int(ann.answerable),
                "reference_answers_json": json.dumps(refs, ensure_ascii=False),
                "reference_count": len(refs),
                "unanswerable_reference_count": sum(normalize(ref) == UNANSWERABLE for ref in refs),
                "unanswerable_reference_fraction": sum(
                    normalize(ref) == UNANSWERABLE for ref in refs
                ) / len(refs),
                "clean_candidate_answer": clean_answer,
                "perturbed_candidate_answer": pert_answer,
                "candidate_answer_unchanged": normalize(clean_answer) == normalize(pert_answer),
                "clean_emitted_prediction": str(chosen.prediction_clean),
                "perturbed_emitted_prediction": str(chosen.prediction_pert),
                "clean_answerability_probability": float(chosen.answerability_probability_clean),
                "perturbed_answerability_probability": float(chosen.answerability_probability_pert),
                "fixed_threshold": float(chosen.threshold_clean),
                "probability_drop_clean_minus_perturbed": float(chosen.probability_drop),
                "clean_vqa_score": float(chosen.vqa_score_clean),
                "interpretation_note": CASE_NOTES[(variant, condition)],
            })
    return pd.DataFrame(examples)


def make_compact_examples(full: pd.DataFrame) -> pd.DataFrame:
    model_names = {"frozen": "Frozen", "lora": "LoRA"}
    condition_names = {
        "blur_r2": "Blur (radius 2)",
        "brightness_0.6": "Brightness (×0.6)",
        "rotation_10deg": "Rotation (10°)",
    }
    rows = []
    for example in full.to_dict("records"):
        rows.append({
            "sample_rule": "Upper-middle probability-drop clean-answered to perturbed-abstained transition",
            "model": model_names[example["variant"]],
            "condition": condition_names[example["condition"]],
            "image": example["image"],
            "question": example["question"],
            "reference_answers_json": example["reference_answers_json"],
            "reference_count": example["reference_count"],
            "unanswerable_reference_count": example["unanswerable_reference_count"],
            "candidate_answer": example["clean_candidate_answer"],
            "clean_probability": round(example["clean_answerability_probability"], 3),
            "perturbed_probability": round(example["perturbed_answerability_probability"], 3),
            "threshold": round(example["fixed_threshold"], 2),
            "clean_prediction": example["clean_emitted_prediction"],
            "perturbed_prediction": example["perturbed_emitted_prediction"],
                "interpretation_note": (
                    "Threshold crossing; candidate unchanged"
                    if example["candidate_answer_unchanged"]
                    else "Threshold crossing; candidate changed"
                ),
        })
    return pd.DataFrame(rows)


def save_plot(curve: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    labels = {
        "clean": "Clean",
        "blur_r2": "Blur (radius 2)",
        "brightness_0.6": "Brightness ×0.6",
        "rotation_10deg": "Rotation 10°",
    }
    for axis, variant in zip(axes, VARIANTS):
        subset = curve[curve.variant == variant]
        for condition in CONDITIONS:
            group = subset[subset.condition == condition]
            axis.plot(group.coverage, group.selective_vqa_risk, label=labels[condition])
        axis.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
        axis.set_title("Frozen CLIP" if variant == "frozen" else "CLIP + LoRA")
        axis.set_xlabel("Coverage")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[0].set_ylabel("Selective risk (1 − mean VQA-style score)")
    fig.suptitle("Answered-only risk–coverage on VizWiz validation")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_calibration_plot(bins: pd.DataFrame, output: Path) -> None:
    labels = {
        "clean": "Clean",
        "blur_r2": "Blur (radius 2)",
        "brightness_0.6": "Brightness ×0.6",
        "rotation_10deg": "Rotation 10°",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, variant in zip(axes, VARIANTS):
        subset = bins[bins.variant == variant]
        axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1,
                  label="Perfect calibration")
        for condition in CONDITIONS:
            group = subset[subset.condition == condition].sort_values("bin_lower")
            axis.plot(group.mean_predicted_probability, group.observed_answerable_rate,
                      marker="o", linewidth=1.5, label=labels[condition])
        axis.set_title("Frozen CLIP" if variant == "frozen" else "CLIP + LoRA")
        axis.set_xlabel("Mean predicted answerability probability")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.2)
        axis.legend()
    axes[0].set_ylabel("Observed answerable fraction")
    fig.suptitle("Answerability reliability by image condition (10 equal-width bins)")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_risk_coverage_svg(curve: pd.DataFrame, output: Path) -> None:
    save_two_panel_svg(
        curve, output, kind="risk", title="Answered-only risk–coverage",
        x_label="Coverage of all validation examples",
        y_label="Selective risk (1 − mean VQA-style score)",
    )


def save_calibration_svg(bins: pd.DataFrame, output: Path) -> None:
    save_two_panel_svg(
        bins, output, kind="calibration", title="Answerability reliability by condition",
        x_label="Mean predicted answerability probability",
        y_label="Observed answerable fraction",
    )


def save_two_panel_svg(
    data: pd.DataFrame, output: Path, *, kind: str, title: str,
    x_label: str, y_label: str,
) -> None:
    width, height = 1320, 660
    plot_xs = (95, 715)
    plot_y, plot_width, plot_height = 145, 500, 400
    colors = {
        "clean": "#2f78c4",
        "blur_r2": "#e6862f",
        "brightness_0.6": "#3a9b55",
        "rotation_10deg": "#ca4c4c",
    }
    labels = {
        "clean": "Clean",
        "blur_r2": "Blur (radius 2)",
        "brightness_0.6": "Brightness ×0.6",
        "rotation_10deg": "Rotation 10°",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-size="23" font-family="Arial,sans-serif" font-weight="600">{html.escape(title)}</text>',
        '<g font-family="Arial,sans-serif" fill="#222">',
    ]
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    for panel, variant in enumerate(VARIANTS):
        x0 = plot_xs[panel]
        parts.append(f'<text x="{x0 + plot_width/2}" y="78" text-anchor="middle" font-size="19" font-weight="600">{"Frozen CLIP" if variant == "frozen" else "CLIP + LoRA"}</text>')
        for idx, condition in enumerate(CONDITIONS):
            col, row = idx % 2, idx // 2
            lx, ly = x0 + 18 + col * 235, 103 + row * 22
            parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+24}" y2="{ly-4}" stroke="{colors[condition]}" stroke-width="3"/>')
            parts.append(f'<text x="{lx+31}" y="{ly}" font-size="12">{html.escape(labels[condition])}</text>')
        for tick in ticks:
            x = x0 + tick * plot_width
            y = plot_y + (1 - tick) * plot_height
            parts.append(f'<line x1="{x}" y1="{plot_y}" x2="{x}" y2="{plot_y+plot_height}" stroke="#e3e6e8"/>')
            parts.append(f'<line x1="{x0}" y1="{y}" x2="{x0+plot_width}" y2="{y}" stroke="#e3e6e8"/>')
            parts.append(f'<text x="{x}" y="{plot_y+plot_height+22}" text-anchor="middle" font-size="11">{tick:.1f}</text>')
            if panel == 0:
                parts.append(f'<text x="{x0-12}" y="{y+4}" text-anchor="end" font-size="11">{tick:.1f}</text>')
        parts.append(f'<rect x="{x0}" y="{plot_y}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#444"/>')
        if kind == "calibration":
            x1, y1 = x0, plot_y + plot_height
            x2, y2 = x0 + plot_width, plot_y
            parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#222" stroke-dasharray="6 5" stroke-width="1.5"/>')
        for condition in CONDITIONS:
            group = data[(data.variant == variant) & (data.condition == condition)].sort_values(
                "coverage" if kind == "risk" else "bin_lower"
            )
            if group.empty:
                continue
            if kind == "risk":
                stride = max(1, len(group) // 350)
                sampled = group.iloc[::stride]
                if sampled.index[-1] != group.index[-1]:
                    sampled = pd.concat([sampled, group.iloc[[-1]]])
                xs = sampled.coverage.astype(float).tolist()
                ys = sampled.selective_vqa_risk.astype(float).tolist()
            else:
                xs = group.mean_predicted_probability.astype(float).tolist()
                ys = group.observed_answerable_rate.astype(float).tolist()
            pts = " ".join(
                f'{x0 + x*plot_width:.2f},{plot_y + (1-y)*plot_height:.2f}'
                for x, y in zip(xs, ys)
            )
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors[condition]}" stroke-width="2"/>')
            if kind == "calibration":
                for x, y in zip(xs, ys):
                    parts.append(f'<circle cx="{x0+x*plot_width:.2f}" cy="{plot_y+(1-y)*plot_height:.2f}" r="3.2" fill="{colors[condition]}"/>')
        if kind == "risk":
            x = x0 + 0.5 * plot_width
            parts.append(f'<line x1="{x}" y1="{plot_y}" x2="{x}" y2="{plot_y+plot_height}" stroke="#555" stroke-dasharray="4 5" stroke-width="1"/>')
        parts.append(f'<text x="{x0+plot_width/2}" y="{plot_y+plot_height+52}" text-anchor="middle" font-size="13">{html.escape(x_label)}</text>')
    parts.append(f'<text x="22" y="{plot_y+plot_height/2}" text-anchor="middle" font-size="13" transform="rotate(-90 22 {plot_y+plot_height/2})">{html.escape(y_label)}</text>')
    parts.extend(['</g>', '</svg>'])
    output.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    predictions = load_predictions(args.predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curve, summary = make_curve_and_summary(predictions)
    transitions = make_paired_transitions(predictions)
    examples = make_paired_examples(predictions, args.annotations)
    compact_examples = make_compact_examples(examples)
    calibration_summary, calibration_bins = make_calibration_tables(predictions)
    curve.to_csv(args.output_dir / "curve.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    transitions.to_csv(args.output_dir / "paired_transitions.csv", index=False)
    examples.to_csv(args.output_dir / "paired_examples_full.csv", index=False)
    compact_examples.to_csv(args.output_dir / "paired_examples_compact.csv", index=False)
    save_plot(curve, args.output_dir / "risk_coverage_plot.png")
    save_risk_coverage_svg(curve, args.output_dir / "risk_coverage_plot.svg")
    calibration_dir = args.output_dir.parent / "calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    calibration_summary.to_csv(calibration_dir / "summary.csv", index=False)
    calibration_bins.to_csv(calibration_dir / "bins.csv", index=False)
    save_calibration_plot(calibration_bins, calibration_dir / "answerability_calibration_plot.png")
    save_calibration_svg(calibration_bins, calibration_dir / "answerability_calibration_plot.svg")
    print(summary.to_string(index=False))
    print(f"Saved analysis artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
