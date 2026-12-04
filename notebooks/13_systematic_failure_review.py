"""Summarize saved robustness predictions by answerability and answer quality.

Post-processing only: this script reads saved predictions and the six
preselected paired examples. It does not load images/checkpoints or run models.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_VARIANTS = ("frozen", "lora")
EXPECTED_CONDITIONS = ("clean", "blur_r2", "brightness_0.6", "rotation_10deg")
EXPECTED_N = 4319


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def summarize(predictions: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for row in predictions:
        key = (row["image"], row["variant"], row["condition"])
        if key in seen:
            raise ValueError(f"Duplicate image/model/condition row: {key}")
        seen.add(key)
        groups[(row["variant"], row["condition"])].append(row)

    expected = {(v, c) for v in EXPECTED_VARIANTS for c in EXPECTED_CONDITIONS}
    if set(groups) != expected:
        raise ValueError(f"Unexpected model/condition groups: {sorted(groups)}")

    out: list[dict[str, object]] = []
    for variant in EXPECTED_VARIANTS:
        for condition in EXPECTED_CONDITIONS:
            group = groups[(variant, condition)]
            if len(group) != EXPECTED_N:
                raise ValueError(f"Expected {EXPECTED_N} rows for {variant}/{condition}, got {len(group)}")

            n_answerable = sum(int(r["answerable"]) == 1 for r in group)
            n_unanswerable = len(group) - n_answerable
            correct_abstain = false_accept = false_abstain = accepted_answerable = 0
            positive_vqa = zero_vqa = 0
            accepted_scores: list[float] = []
            for row in group:
                truth = int(row["answerable"])
                accepted = int(row["predicted_answerable"])
                score = float(row["vqa_score"])
                if truth == 0 and accepted == 0:
                    correct_abstain += 1
                elif truth == 0 and accepted == 1:
                    false_accept += 1
                elif truth == 1 and accepted == 0:
                    false_abstain += 1
                elif truth == 1 and accepted == 1:
                    accepted_answerable += 1
                    accepted_scores.append(score)
                    if score > 0:
                        positive_vqa += 1
                    else:
                        zero_vqa += 1

            out.append({
                "variant": variant,
                "condition": condition,
                "n": len(group),
                "answerable_n": n_answerable,
                "unanswerable_n": n_unanswerable,
                "correct_abstain_n": correct_abstain,
                "correct_abstain_rate_of_unanswerable": pct(correct_abstain, n_unanswerable),
                "false_accept_n": false_accept,
                "false_accept_rate_of_unanswerable": pct(false_accept, n_unanswerable),
                "false_abstain_n": false_abstain,
                "false_abstain_rate_of_answerable": pct(false_abstain, n_answerable),
                "accepted_answerable_n": accepted_answerable,
                "accepted_answerable_positive_vqa_n": positive_vqa,
                "accepted_answerable_zero_vqa_n": zero_vqa,
                "accepted_answerable_mean_vqa_score": sum(accepted_scores) / len(accepted_scores) if accepted_scores else float("nan"),
            })
    return out


def make_cases(examples: list[dict[str, str]], predictions: list[dict[str, str]]) -> list[dict[str, object]]:
    lookup = {(r["image"], r["variant"], r["condition"]): r for r in predictions}
    cases: list[dict[str, object]] = []
    for ex in examples:
        variant = ex["variant"]
        image = ex["image"]
        condition = ex["condition"]
        clean = lookup[(image, variant, "clean")]
        perturbed = lookup[(image, variant, condition)]
        cases.append({
            "selection_rule": ex["sample_rule"],
            "variant": variant,
            "condition": condition,
            "image": image,
            "question": ex["question"],
            "ground_truth_answerable": int(ex["ground_truth_answerable"]),
            "reference_answers_json": ex["reference_answers_json"],
            "clean_prediction": clean["prediction"],
            "clean_candidate_answer": clean["predicted_answer"],
            "clean_probability": float(clean["answerability_probability"]),
            "clean_vqa_score": float(clean["vqa_score"]),
            "perturbed_prediction": perturbed["prediction"],
            "perturbed_candidate_answer": perturbed["predicted_answer"],
            "perturbed_probability": float(perturbed["answerability_probability"]),
            "perturbed_vqa_score": float(perturbed["vqa_score"]),
            "threshold": float(perturbed["threshold"]),
            "interpretation_note": ex["interpretation_note"],
        })
    return cases


def make_systematic_cases(
    predictions: list[dict[str, str]], annotations: list[dict[str, object]]
) -> list[dict[str, object]]:
    annotation_by_image = {str(row["image"]): row for row in annotations}
    prediction_images = {row["image"] for row in predictions}
    if len(annotation_by_image) != len(annotations) or set(annotation_by_image) != prediction_images:
        raise ValueError("Annotation image IDs must be unique and match prediction image IDs exactly")

    categories = {
        "false_acceptance": lambda y, d, s: y == 0 and d == 1,
        "false_abstention": lambda y, d, s: y == 1 and d == 0,
        "accepted_answer_zero_vqa": lambda y, d, s: y == 1 and d == 1 and s == 0,
        "accepted_answer_positive_vqa": lambda y, d, s: y == 1 and d == 1 and s > 0,
    }
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        y = int(row["answerable"])
        d = int(row["predicted_answerable"])
        score = float(row["vqa_score"])
        annotation = annotation_by_image[row["image"]]
        if int(annotation["answerable"]) != y:
            raise ValueError(f"Answerability label mismatch for {row['image']}")
        for category, include in categories.items():
            if include(y, d, score):
                groups[(row["variant"], row["condition"], category)].append(row)

    selected: list[dict[str, object]] = []
    selection_rule = "closest answerability probability to the group median; image ID breaks ties"
    for variant in EXPECTED_VARIANTS:
        for condition in EXPECTED_CONDITIONS:
            for category in categories:
                pool = groups[(variant, condition, category)]
                if not pool:
                    continue
                ordered_probabilities = sorted(float(row["answerability_probability"]) for row in pool)
                mid = len(ordered_probabilities) // 2
                median = (
                    ordered_probabilities[mid]
                    if len(ordered_probabilities) % 2
                    else (ordered_probabilities[mid - 1] + ordered_probabilities[mid]) / 2
                )
                chosen = min(
                    pool,
                    key=lambda row: (abs(float(row["answerability_probability"]) - median), row["image"]),
                )
                annotation = annotation_by_image[chosen["image"]]
                refs = [str(answer["answer"]) for answer in annotation["answers"]]
                selected.append({
                    "selection_rule": selection_rule,
                    "category": category,
                    "category_population_n": len(pool),
                    "variant": variant,
                    "condition": condition,
                    "image": chosen["image"],
                    "question": str(annotation["question"]),
                    "ground_truth_answerable": int(annotation["answerable"]),
                    "answerability_probability": float(chosen["answerability_probability"]),
                    "threshold": float(chosen["threshold"]),
                    "emitted_prediction": chosen["prediction"],
                    "candidate_answer": chosen["predicted_answer"],
                    "vqa_score": float(chosen["vqa_score"]),
                    "reference_answers_json": json.dumps(refs, ensure_ascii=False),
                })
    return selected


def decision_label(truth: int, accepted: bool) -> str:
    if truth == 0:
        return "false acceptance" if accepted else "correct abstention"
    return "accepted answer" if accepted else "false abstention"


def display_model(value: str) -> str:
    return {"frozen": "Frozen CLIP", "lora": "CLIP + LoRA"}.get(value, value)


def display_condition(value: str) -> str:
    return {
        "clean": "clean",
        "blur_r2": "blur (radius 2)",
        "brightness_0.6": "brightness ×0.6",
        "rotation_10deg": "rotation 10°",
    }.get(value, value)


def compact_references(raw: str) -> str:
    counts = Counter(" ".join(answer.lower().split()) for answer in json.loads(raw))
    common = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:3]
    return "; ".join(f"{answer} ({count}/10)" for answer, count in common)


def build_report(
    summary: list[dict[str, object]],
    cases: list[dict[str, object]],
    systematic_cases: list[dict[str, object]],
    visual_notes: list[dict[str, str]],
    paired_visual_notes: list[dict[str, str]],
) -> str:
    lines = [
        "# Systematic failure-case review",
        "",
        "## Scope and method",
        "",
        "This is a post-hoc review of the saved robustness predictions for the official VizWiz validation split. It covers 4,319 examples for each of Frozen CLIP and CLIP+LoRA, with the same saved fixed threshold applied to clean images and three deterministic image corruptions. No model was rerun, retrained, or retuned.",
        "",
        "The review separates two questions. First, did the answerability gate accept or abstain in line with the dataset's answerable/unanswerable label? Second, when an answerable question was accepted, did that answer receive any positive credit under the project's VQA-style score? A positive score can be partial credit; it does not necessarily mean a fully correct answer. A zero score means no matching support under this score.",
        "",
        "## Aggregate results",
        "",
        "False-accept rates use the number of ground-truth unanswerable examples in that condition as denominator. False-abstain rates use ground-truth answerable examples. The VQA score counts apply only to answerable examples that the gate accepted. Values are descriptive counts from this validation split.",
        "",
        "| Model | Input condition | False accepts / unanswerable (rate) | False abstains / answerable (rate) | Accepted answerable: positive VQA score | Accepted answerable: zero VQA score | Mean VQA score on accepted answerable |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {display_model(str(r['variant']))} | {display_condition(str(r['condition']))} | {r['false_accept_n']} / {r['unanswerable_n']} ({r['false_accept_rate_of_unanswerable']:.1%}) | "
            f"{r['false_abstain_n']} / {r['answerable_n']} ({r['false_abstain_rate_of_answerable']:.1%}) | "
            f"{r['accepted_answerable_positive_vqa_n']} | {r['accepted_answerable_zero_vqa_n']} | {r['accepted_answerable_mean_vqa_score']:.3f} |"
        )

    clean = {r["variant"]: r for r in summary if r["condition"] == "clean"}
    perturbed = {v: [r for r in summary if r["variant"] == v and r["condition"] != "clean"] for v in EXPECTED_VARIANTS}
    lines.extend(["", "### What stands out", ""])
    for variant in EXPECTED_VARIANTS:
        base = clean[variant]
        avg_fa = sum(float(r["false_accept_rate_of_unanswerable"]) for r in perturbed[variant]) / 3
        avg_fab = sum(float(r["false_abstain_rate_of_answerable"]) for r in perturbed[variant]) / 3
        lines.append(
            f"- **{display_model(variant)}:** on clean images, the gate falsely accepts {base['false_accept_n']} of {base['unanswerable_n']} unanswerable questions ({base['false_accept_rate_of_unanswerable']:.1%}) and falsely abstains on {base['false_abstain_n']} of {base['answerable_n']} answerable questions ({base['false_abstain_rate_of_answerable']:.1%}). Across the three corruptions, the unweighted mean of those condition-specific rates is {avg_fa:.1%} false acceptance and {avg_fab:.1%} false abstention.")
    lines.extend([
        "- Across all eight groups, zero-score answers remain common even after the gate accepts a question. This shows that answerability confidence and answer correctness are separate failure modes: the gate can make a reasonable accept/abstain decision while the answer head still produces an unsupported answer.",
        "- These are repeated measurements on the same 4,319 images across conditions, not 34,552 independent examples. Corruption comparisons are descriptive and do not establish statistical significance or real-world prevalence.",
        "",
        "## Systematically selected examples",
        "",
        "For each of the eight model/input-condition groups, one example was selected from each eligible category: false acceptance, false abstention, an accepted answer with zero VQA-style score, and an accepted answer with positive VQA-style score as a comparison. Within each category, the selected item has an answerability probability closest to that category's median; ties are broken by image filename. This deterministic rule avoids choosing examples by how striking their text looks. The categories cover the whole validation set in the summary table; these examples illustrate the categories but are not additional estimates of their frequency.",
        "",
        "| Model / input | Category | Image | Question | Emitted output | p(answerable) / threshold | VQA score | Common human references |",
        "|---|---|---|---|---|---:|---:|---|",
    ])
    for r in systematic_cases:
        question = str(r["question"]).replace("|", "\\|").replace("\n", " ")
        output = str(r["emitted_prediction"]).replace("|", "\\|")
        references = compact_references(str(r["reference_answers_json"])).replace("|", "\\|")
        lines.append(
            f"| {display_model(str(r['variant']))} / {display_condition(str(r['condition']))} | {r['category']} (n={r['category_population_n']}) | "
            f"`{r['image']}` | {question} | {output} | {r['answerability_probability']:.3f} / {r['threshold']:.2f} | {r['vqa_score']:.2f} | {references} |"
        )

    lines.extend([
        "",
        "The CSV keeps all ten reference answers for each selected item. The examples below were selected by a fixed rule; they illustrate, but do not estimate, the frequency of each failure.",
        "",
        "## Visual review of eight clean-input examples",
        "",
        "I inspected the original clean validation photos for the four clean-input categories for each model. The notes combine what is visibly present with the question, prediction, and human references. They are plausible case-level explanations, not proof of the model's internal cause.",
        "",
        "| Model | Image / category | Question | Prediction | Human references (common) | What the photo shows | Case-level interpretation |",
        "|---|---|---|---|---|---|---|",
    ])
    systematic_lookup = {(str(r["variant"]), str(r["image"])): r for r in systematic_cases if r["condition"] == "clean"}
    for note in visual_notes:
        r = systematic_lookup[(note["variant"], note["image"])]
        question = str(r["question"]).replace("|", "\\|").replace("\n", " ")
        refs = compact_references(str(r["reference_answers_json"])).replace("|", "\\|")
        observation = note["visual_observation"].replace("|", "\\|")
        interpretation = note["interpretation"].replace("|", "\\|")
        lines.append(
            f"| {display_model(note['variant'])} | `{note['image']}` / {r['category']} | {question} | {r['emitted_prediction']} | {refs} | {observation} | {interpretation} |"
        )

    lines.extend([
        "",
        "## Paired examples",
        "",
        "The six examples below were already selected by the robustness analysis: for each model and corruption, they are the upper-middle probability-drop case among images accepted when clean and abstained on after corruption. This selection makes them useful for illustrating a threshold transition, but not for estimating how frequent a failure type is. The VQA score shown belongs to the emitted prediction in each condition.",
        "The emitted output is the answer after the answerability gate. The candidate in brackets is the answer head's raw candidate before the gate. The listed VQA score is for the emitted output (including the literal `unanswerable` response when the gate abstains).",
        "",
        "| Model / corruption | Question | Ground truth | Clean emitted output [candidate] (VQA) | Corrupted emitted output [candidate] (VQA) | Gate outcome after corruption |",
        "|---|---|---|---|---|---|",
    ])
    for r in cases:
        truth = int(r["ground_truth_answerable"])
        accepted = str(r["perturbed_prediction"]).lower() != "unanswerable"
        outcome = decision_label(truth, accepted)
        lines.append(
            f"| {display_model(str(r['variant']))} / {display_condition(str(r['condition']))} | {r['question']} | {'answerable' if truth else 'unanswerable'} | "
            f"{r['clean_prediction']} [{r['clean_candidate_answer']}] ({r['clean_vqa_score']:.2f}) | {r['perturbed_prediction']} [{r['perturbed_candidate_answer']}] ({r['perturbed_vqa_score']:.2f}) | {outcome}; "
            f"p(answerable) {r['perturbed_probability']:.3f}, threshold {r['threshold']:.2f} |"
        )
    lines.extend([
        "",
        "The cases show both sides of the gate tradeoff: in some unanswerable cases, corruption moves the probability below threshold and the abstention matches the dataset label; in answerable cases, the same behavior is a false abstention. Reference answers can disagree, so the label and the human-written references are shown as distinct evidence.",
        "",
        "### What the paired photos suggest",
        "",
        "The clean and transformed views below were recreated from the original photos using the exact Pillow operations recorded in the robustness protocol (Gaussian blur radius 2, brightness multiplier 0.6, or 10° rotation on a fixed-size canvas with gray fill). These are visual illustrations of the protocol, not saved model inputs or new model runs. The interpretations describe these six cases only.",
        "",
        "| Image / corruption | Visible evidence and change | Case-level interpretation |",
        "|---|---|---|",
    ])
    paired_lookup = {(str(r["variant"]), str(r["condition"]), str(r["image"])): r for r in cases}
    for note in paired_visual_notes:
        r = paired_lookup[(note["variant"], note["condition"], note["image"])]
        observation = note["visual_observation"].replace("|", "\\|")
        interpretation = note["interpretation"].replace("|", "\\|")
        margin = float(r["clean_probability"]) - float(r["threshold"])
        perturbed_margin = float(r["perturbed_probability"]) - float(r["threshold"])
        lines.append(
            f"| `{note['image']}` / {display_condition(note['condition'])} | {observation} | {interpretation} Gate margin changes from {margin:+.3f} to {perturbed_margin:+.3f} (threshold {float(r['threshold']):.2f}). |"
        )
    lines.extend([
        "",
        "## Limitations and next step",
        "",
        "- Visual notes cover eight clean examples and these six paired transitions. They cannot establish the cause or prevalence of failures across all 4,319 images, nor measure robustness to natural image degradation beyond these fixed synthetic corruptions.",
        "- The emitted-answer VQA-style scores in all eight conditions were independently cross-checked against the released VizWiz API scorer; the per-example scores matched exactly. The review remains a descriptive analysis of this validation set, not a leaderboard evaluation.",
        "- The paired cases show that threshold crossings can arise from small confidence changes, and do not by themselves prove that a corruption made the task visually impossible. Next, continue the reproducibility audit and verify the reported evaluation pipeline and saved artifacts.",
        "",
        "## Artifacts",
        "",
        "- [`outputs/failure_summary.csv`](outputs/failure_summary.csv): counts, denominators, rates, and answer-score summaries for all eight model/condition groups.",
        "- [`outputs/paired_failure_examples.csv`](outputs/paired_failure_examples.csv): the six linked examples with references and clean/corrupted outputs.",
        "- [`outputs/systematic_failure_examples.csv`](outputs/systematic_failure_examples.csv): one deterministically selected example for each failure/answer-quality category in every model/condition group, including all ten references.",
        "- [`outputs/visual_case_notes.csv`](outputs/visual_case_notes.csv): human-authored visual observations and case-level interpretations for the eight inspected clean photos.",
        "- [`outputs/paired_visual_case_notes.csv`](outputs/paired_visual_case_notes.csv): human-authored visual observations and case-level interpretations for the six inspected clean/corrupted pairs.",
        "- [`notebooks/13_systematic_failure_review.py`](../../notebooks/13_systematic_failure_review.py): post-processing script that regenerates this report and its CSVs from saved predictions and `data/Annotations/val.json`.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/robustness_08/outputs/per_image_predictions.csv"))
    parser.add_argument("--paired-examples", type=Path, default=Path("results/robustness_08/outputs/risk_coverage/paired_examples_full.csv"))
    parser.add_argument("--annotations", type=Path, default=Path("data/Annotations/val.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/failure_analysis/outputs"))
    args = parser.parse_args()

    predictions = read_csv(args.predictions)
    paired_examples = read_csv(args.paired_examples)
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    summary = summarize(predictions)
    cases = make_cases(paired_examples, predictions)
    systematic_cases = make_systematic_cases(predictions, annotations)
    visual_notes_path = Path("results/failure_analysis/outputs/visual_case_notes.csv")
    visual_notes = read_csv(visual_notes_path) if visual_notes_path.exists() else []
    paired_visual_notes_path = Path("results/failure_analysis/outputs/paired_visual_case_notes.csv")
    paired_visual_notes = read_csv(paired_visual_notes_path) if paired_visual_notes_path.exists() else []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(args.output_dir / "failure_summary.csv", list(summary[0]), summary)
    case_fields = list(cases[0])
    write_csv(args.output_dir / "paired_failure_examples.csv", case_fields, cases)
    systematic_fields = list(systematic_cases[0])
    write_csv(args.output_dir / "systematic_failure_examples.csv", systematic_fields, systematic_cases)
    report_path = args.output_dir.parent / "failure_case_review.md"
    report_path.write_text(build_report(summary, cases, systematic_cases, visual_notes, paired_visual_notes), encoding="utf-8")
    print(f"Wrote {report_path}")
    print(f"Wrote {args.output_dir / 'failure_summary.csv'}")
    print(f"Wrote {args.output_dir / 'paired_failure_examples.csv'}")
    print(f"Wrote {args.output_dir / 'systematic_failure_examples.csv'}")


if __name__ == "__main__":
    main()
