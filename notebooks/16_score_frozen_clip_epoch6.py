"""Reproduce the official and matched coverage comparisons from saved predictions."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd


def load_predictions(path, references):
    rows = pd.read_csv(path, keep_default_na=False).sort_values('image').reset_index(drop=True)
    if not rows.image.is_unique or set(rows.image) != set(references):
        raise ValueError(f'{path}: expected one prediction for each validation image')
    if not rows.answerability_probability.between(0, 1).all():
        raise ValueError(f'{path}: invalid answerability probabilities')
    return rows


def load_score(api_source):
    folder = Path(__file__).resolve().parent
    provenance = folder.parent / 'results/official_style_evaluation/official_api_source_metadata.json'
    expected_sha = json.loads(provenance.read_text())['source_member_sha256']
    if hashlib.sha256(api_source.read_bytes()).hexdigest() != expected_sha:
        raise ValueError('The supplied scorer differs from the verified VizWiz API source.')
    api = runpy.run_path(str(folder / '11_official_vizwiz_scoring_crosscheck.py'))
    scorer = api['load_official_scorer'](api_source)

    def official_scores(images, predictions, references):
        return np.array([
            api['scorer_score'](
                scorer.processDigitArticle(scorer.processPunctuation(str(answer))),
                references[image], str,
            )
            for image, answer in zip(images, predictions)
        ])

    return official_scores


def matched_decisions(rows, accepted_count):
    ranked = rows.sort_values(['answerability_probability', 'image'], ascending=[False, True])
    selected = ranked.head(accepted_count)
    accepted = rows.image.isin(selected.image).to_numpy()
    boundary = float(selected.answerability_probability.iloc[-1])
    tied = rows.answerability_probability.eq(boundary).to_numpy()
    return accepted, boundary, bool((tied & ~accepted).any())


def paired_intervals(original, extension, accepted_masks=None):
    """Resample the same validation IDs for both models to preserve pairing."""
    rng = np.random.default_rng(740)
    draws = []
    for _ in range(100):
        ids = rng.integers(len(original), size=(100, len(original)))
        overall = (extension - original)[ids].mean(axis=1)
        if accepted_masks is None:
            draws.append(overall[:, None])
            continue
        old_accept, new_accept = accepted_masks
        old_answered = (original * old_accept)[ids].sum(axis=1) / old_accept[ids].sum(axis=1)
        new_answered = (extension * new_accept)[ids].sum(axis=1) / new_accept[ids].sum(axis=1)
        draws.append(np.column_stack([overall, new_answered - old_answered]))
    return (100 * np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)).T.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('annotations', 'baseline', 'api-source', 'evaluation-dir'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text())
    references = {row['image']: row['answers'] for row in annotations}
    if len(references) != len(annotations) or len(references) != 4319:
        raise ValueError('Expected 4,319 unique VizWiz validation IDs.')
    score = load_score(args.api_source)
    folder = args.evaluation_dir
    baseline = load_predictions(args.baseline, references)
    extension = load_predictions(folder / 'validation_predictions.csv', references)
    metadata = json.loads((folder / 'validation_metrics.json').read_text())

    fixed_scores = []
    for rows, key in ((baseline, 'original_frozen'), (extension, 'epoch_6_frozen')):
        mask = rows.answerability_probability.ge(metadata[key]['threshold'])
        expected = np.where(mask, rows.predicted_answer, 'unanswerable')
        if not mask.eq(rows.predicted_answerable).all() or not rows.prediction.eq(expected).all():
            raise ValueError(f'{key}: saved predictions do not match the saved threshold.')
        fixed_scores.append(score(rows.image, rows.prediction, references))
    old_scores, new_scores = fixed_scores
    fixed = {
        'validation_examples': len(baseline),
        'official_vqa_percent_original': float(100 * old_scores.mean()),
        'official_vqa_percent_epoch6': float(100 * new_scores.mean()),
        'official_vqa_change_percentage_points': float(100 * (new_scores - old_scores).mean()),
        'paired_bootstrap_95_percent_interval_percentage_points': paired_intervals(old_scores, new_scores)[0],
        'paired_bootstrap_resamples': 10000,
        'original_frozen': metadata['original_frozen'],
        'epoch_6_frozen': metadata['epoch_6_frozen'],
        'evaluation_device': metadata['extension_device'],
        'evaluation_precision': metadata['extension_precision'],
    }

    accepted_count = int(baseline.predicted_answerable.sum())
    if not 0 < accepted_count < len(baseline):
        raise ValueError('Expected a baseline that answers some but not all questions.')
    matched = {
        'examples': len(baseline),
        'answered_per_model': accepted_count,
        'coverage_percent': 100 * accepted_count / len(baseline),
        'method': 'Top confidence per model with image ID as deterministic tie breaker; rejected rows scored as unanswerable',
    }
    matched_scores, masks = [], []
    for rows, key in ((baseline, 'original_frozen'), (extension, 'epoch_6_frozen')):
        accepted, boundary, tied = matched_decisions(rows, accepted_count)
        scores = score(rows.image, np.where(accepted, rows.predicted_answer, 'unanswerable'), references)
        matched[key] = {
            'overall_vqa_percent': float(100 * scores.mean()),
            'answered_vqa_percent': float(100 * scores[accepted].mean()),
            'unanswerable_labeled_accepted': int((accepted & rows.answerable.eq(0).to_numpy()).sum()),
            'boundary_score': boundary,
            'confidence_tie_at_boundary_crosses_cutoff': tied,
        }
        matched_scores.append(scores)
        masks.append(accepted)
    old, new = matched['original_frozen'], matched['epoch_6_frozen']
    matched['overall_change_pp'] = new['overall_vqa_percent'] - old['overall_vqa_percent']
    matched['answered_change_pp'] = new['answered_vqa_percent'] - old['answered_vqa_percent']
    overall_ci, answered_ci = paired_intervals(*matched_scores, accepted_masks=masks)
    matched['overall_paired_bootstrap_95_percent_interval_pp'] = overall_ci
    matched['answered_paired_bootstrap_95_percent_interval_pp'] = answered_ci

    for name, summary in [('official_comparison', fixed), ('matched_coverage_comparison', matched)]:
        path = folder / f'{name}.json'
        path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(f'Saved {path}')


if __name__ == '__main__':
    main()
