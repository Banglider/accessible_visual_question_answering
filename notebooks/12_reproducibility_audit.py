"""Audit saved VizWiz CLIP runs and export their reproducibility evidence.

Run in the Colab environment after mounting the McMaster Drive. This script
does not train, download, or modify model artifacts. It reads the source
annotations and saved run folders, then writes a compact manifest alongside
the results. Development IDs come from the saved Notebook 07 prediction CSVs;
fit IDs are the remaining IDs in train.json.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path


BASE = Path('/content/drive/MyDrive/VQA-Project')
DATA = BASE / 'data'
ANNOTATIONS = DATA / 'Annotations'
RUNS = BASE / 'results/clip_multitask_lora_v2'
VARIANTS = ('question_only', 'frozen', 'lora')
EXPECTED = {
    'train_examples': 20_523,
    'development_examples': 2_053,
    'fit_examples': 18_470,
    'heldout_examples': 4_319,
}
PACKAGES = ('torch', 'transformers', 'peft', 'scikit-learn', 'numpy', 'pandas', 'Pillow')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def image_ids_from_csv(path: Path) -> list[str]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or 'image' not in reader.fieldnames:
            raise ValueError(f'{path} must have an image column; found {reader.fieldnames}')
        ids = [str(row['image']).strip() for row in reader]
    if not ids or any(not image_id for image_id in ids):
        raise ValueError(f'{path} has no rows or contains blank image IDs')
    if len(ids) != len(set(ids)):
        raise ValueError(f'{path} contains duplicate image IDs')
    return ids


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def file_record(path: Path) -> dict:
    if not path.is_file():
        return {'path': str(path.relative_to(BASE)), 'exists': False}
    return {
        'path': str(path.relative_to(BASE)),
        'exists': True,
        'bytes': path.stat().st_size,
        'sha256': sha256(path),
    }


def main() -> None:
    train_path = ANNOTATIONS / 'train.json'
    val_path = ANNOTATIONS / 'val.json'
    for path in (train_path, val_path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; mount the McMaster Drive and verify VQA-Project.')

    train_rows = read_json(train_path)
    val_rows = read_json(val_path)
    train_ids = [str(row['image']) for row in train_rows]
    val_ids = [str(row['image']) for row in val_rows]
    if len(train_ids) != len(set(train_ids)) or len(val_ids) != len(set(val_ids)):
        raise ValueError('Duplicate image IDs found in source annotations')
    if set(train_ids) & set(val_ids):
        raise ValueError('Training and official validation image IDs overlap')
    if (len(train_ids), len(val_ids)) != (EXPECTED['train_examples'], EXPECTED['heldout_examples']):
        raise ValueError(f'Unexpected split sizes: train={len(train_ids)}, val={len(val_ids)}')

    artifacts = {}
    development_sets = {}
    for variant in VARIANTS:
        run_dir = RUNS / variant / 'full'
        paths = {
            name: run_dir / name for name in (
                'config.json', 'answer_vocab.json', 'best_trainable.pt',
                'threshold.json', 'history.csv', 'test_metrics.json',
                'test_predictions.csv', 'development_predictions.csv',
            )
        }
        artifacts[variant] = {name: file_record(path) for name, path in paths.items()}
        config = read_json(paths['config.json']) if paths['config.json'].is_file() else None
        if config is not None:
            if config.get('variant') != variant:
                raise ValueError(f'{variant}: config identifies variant={config.get("variant")!r}')
            if int(config.get('fit_n', -1)) != EXPECTED['fit_examples']:
                raise ValueError(f'{variant}: unexpected fit_n in config')
            if int(config.get('dev_n', -1)) != EXPECTED['development_examples']:
                raise ValueError(f'{variant}: unexpected dev_n in config')
        dev_path = paths['development_predictions.csv']
        if dev_path.is_file():
            development_sets[variant] = image_ids_from_csv(dev_path)

    if set(development_sets) != set(VARIANTS):
        missing = sorted(set(VARIANTS) - set(development_sets))
        raise FileNotFoundError(f'Missing original development prediction CSVs for: {missing}')
    reference_dev = development_sets[VARIANTS[0]]
    if len(reference_dev) != EXPECTED['development_examples']:
        raise ValueError(f'Expected 2,053 development IDs, found {len(reference_dev)}')
    for variant, ids in development_sets.items():
        if set(ids) != set(reference_dev):
            raise ValueError(f'{variant}: development IDs differ from question_only run')
        if not set(ids).issubset(train_ids):
            raise ValueError(f'{variant}: development predictions include IDs outside train.json')

    dev_set = set(reference_dev)
    fit_ids = [image_id for image_id in train_ids if image_id not in dev_set]
    if len(fit_ids) != EXPECTED['fit_examples']:
        raise ValueError(f'Expected 18,470 fit IDs, found {len(fit_ids)}')

    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        cuda = torch.version.cuda
    except ImportError:
        gpu, cuda = None, None

    manifest = {
        'purpose': 'Audit of saved VizWiz CLIP experiments; no training performed.',
        'source_annotations': {
            'train': file_record(train_path),
            'official_validation': file_record(val_path),
            'train_examples': len(train_ids),
            'official_validation_examples': len(val_ids),
        },
        'split': {
            'recovered_from': 'image column in each original Notebook 07 development_predictions.csv',
            'development_examples': len(reference_dev),
            'fit_examples': len(fit_ids),
            'development_ids': sorted(reference_dev),
            'fit_ids': sorted(fit_ids),
            'all_three_variants_share_same_development_ids': True,
        },
        'environment': {
            'python': sys.version,
            'platform': platform.platform(),
            'gpu': gpu,
            'cuda_runtime': cuda,
            'packages': {name: package_version(name) for name in PACKAGES},
        },
        'runs': artifacts,
    }
    output = RUNS / 'reproducibility_manifest.json'
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'Wrote {output}')
    print('Recovered split sizes:', len(fit_ids), 'fit /', len(reference_dev), 'development')
    print('Compared development IDs across:', ', '.join(VARIANTS))
    missing = [f'{v}/{name}' for v, files in artifacts.items()
               for name, record in files.items() if not record['exists']]
    print('Missing saved artifacts:', missing if missing else 'none from the expected set')


if __name__ == '__main__':
    main()
