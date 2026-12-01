"""Fixed-threshold robustness evaluation for the saved VizWiz CLIP runs.

Run in the same Colab environment used by Notebook 07 after mounting Drive.
This is a supplemental evaluation of the already-used official validation
split. It does not train models, choose thresholds, or alter checkpoints.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageFile
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, CLIPModel
from peft import LoraConfig, get_peft_model


# In Colab, mount Drive before running this file:
# from google.colab import drive; drive.mount('/content/drive')
BASE = Path('/content/drive/MyDrive/VQA-Project')
DATA = BASE / 'data'
ANNOTATIONS = DATA / 'Annotations' / 'val.json'
VAL_IMAGES = DATA / 'val'
RESULTS = BASE / 'results' / 'clip_multitask_lora_v2'
OUT = RESULTS / 'robustness_08'
MODEL_ID = 'openai/clip-vit-base-patch32'
BATCH_SIZE = 16
NUM_WORKERS = 0
SEED = 740
ImageFile.LOAD_TRUNCATED_IMAGES = True


def normalize(text: object) -> str:
    return re.sub(r'\s+', ' ', str(text).strip().lower())


def vqa_score(prediction: str, answers: list[dict]) -> float:
    pred = normalize(prediction)
    refs = [normalize(a['answer']) for a in answers]
    if len(refs) != 10:
        raise ValueError(f'Expected 10 human answers, got {len(refs)}')
    return float(np.mean([
        min(sum(pred == ref for j, ref in enumerate(refs) if j != i) / 3.0, 1.0)
        for i in range(10)
    ]))


def perturb(image: Image.Image, condition: str) -> Image.Image:
    """Deterministic, documented input corruptions; clean is the control."""
    if condition == 'clean':
        return image.copy()
    if condition == 'blur_r2':
        return image.filter(ImageFilter.GaussianBlur(radius=2.0))
    if condition == 'brightness_0.6':
        return ImageEnhance.Brightness(image).enhance(0.6)
    if condition == 'rotation_10deg':
        return image.rotate(10, resample=Image.Resampling.BICUBIC,
                            expand=False, fillcolor=(127, 127, 127))
    raise ValueError(f'Unknown condition: {condition}')


class RobustnessDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, condition: str):
        self.frame = frame.reset_index(drop=True)
        self.condition = condition

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        with Image.open(VAL_IMAGES / row.image) as source:
            image = perturb(source.convert('RGB'), self.condition)
        return {'image': image, 'question': str(row.question), 'image_id': row.image}


def make_model(variant: str, n_answers: int) -> nn.Module:
    clip = CLIPModel.from_pretrained(MODEL_ID)
    projection_dim = clip.config.projection_dim
    if variant == 'lora':
        clip = get_peft_model(clip, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=['q_proj', 'v_proj'], bias='none', task_type=None,
        ))
    elif variant == 'frozen':
        for parameter in clip.parameters():
            parameter.requires_grad_(False)
    else:
        raise ValueError(variant)

    class CLIPMultiTask(nn.Module):
        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.variant = variant
            self.clip = backbone
            self.answerability_head = nn.Sequential(
                nn.LayerNorm(4 * projection_dim), nn.Linear(4 * projection_dim, 256),
                nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1),
            )
            self.answer_head = nn.Sequential(
                nn.LayerNorm(4 * projection_dim), nn.Linear(4 * projection_dim, 512),
                nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, n_answers),
            )

        def forward(self, inputs):
            outputs = self.clip(
                input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                pixel_values=inputs['pixel_values'], return_loss=False, return_dict=True,
            )
            txt = F.normalize(outputs.text_embeds.float(), dim=-1)
            img = F.normalize(outputs.image_embeds.float(), dim=-1)
            fused = torch.cat([img, txt, img * txt, torch.abs(img - txt)], dim=-1)
            return self.answerability_head(fused).squeeze(-1), self.answer_head(fused)

    return CLIPMultiTask(clip)


def collate(processor, rows: list[dict]) -> dict:
    encoded = processor(
        text=[row['question'] for row in rows],
        images=[row['image'] for row in rows],
        padding=True, truncation=True, max_length=77, return_tensors='pt',
    )
    return {'inputs': encoded, 'image_ids': [row['image_id'] for row in rows]}


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if not ANNOTATIONS.is_file() or not VAL_IMAGES.is_dir():
        raise FileNotFoundError(
            f'Missing held-out validation data. Expected {ANNOTATIONS} and {VAL_IMAGES}'
        )
    frame = pd.DataFrame(json.loads(ANNOTATIONS.read_text(encoding='utf-8')))
    if len(frame) != 4319 or not frame.image.is_unique:
        raise ValueError(f'Unexpected validation split: {len(frame)} rows')
    missing = [name for name in frame.image if not (VAL_IMAGES / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} annotated validation images are missing')

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    OUT.mkdir(parents=True, exist_ok=True)
    conditions = ['clean', 'blur_r2', 'brightness_0.6', 'rotation_10deg']
    all_records: list[dict] = []

    for variant in ['frozen', 'lora']:
        run_dir = RESULTS / variant / 'full'
        checkpoint = run_dir / 'best_trainable.pt'
        vocab_path = run_dir / 'answer_vocab.json'
        threshold_path = run_dir / 'threshold.json'
        for required in [checkpoint, vocab_path, threshold_path, run_dir / 'config.json']:
            if not required.is_file():
                raise FileNotFoundError(f'Missing saved run artifact: {required}')

        vocabulary = json.loads(vocab_path.read_text(encoding='utf-8'))
        threshold = float(json.loads(threshold_path.read_text(encoding='utf-8'))['tau'])
        model = make_model(variant, len(vocabulary))
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if ckpt.get('variant') != variant or ckpt.get('model_id') != MODEL_ID:
            raise ValueError(f'Checkpoint metadata mismatch: {checkpoint}')
        missing_keys, unexpected = model.load_state_dict(ckpt['weights'], strict=False)
        expected_missing_prefixes = ('clip.',)
        if unexpected or any(not key.startswith(expected_missing_prefixes)
                             for key in missing_keys):
            raise RuntimeError(f'Checkpoint load mismatch; missing={missing_keys}, unexpected={unexpected}')
        model.to(device).eval()

        for condition in conditions:
            dataset = RobustnessDataset(frame, condition)
            loader = DataLoader(
                dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                collate_fn=lambda rows: collate(processor, rows),
            )
            rows_out = []
            with torch.inference_mode():
                for batch in loader:
                    inputs = {key: value.to(device) for key, value in batch['inputs'].items()}
                    logits_ab, logits_ans = model(inputs)
                    probabilities = torch.sigmoid(logits_ab.float()).cpu().numpy()
                    choices = logits_ans.float().argmax(dim=-1).cpu().numpy()
                    for image_id, probability, choice in zip(
                        batch['image_ids'], probabilities, choices
                    ):
                        rows_out.append({
                            'image': image_id,
                            'answerability_probability': float(probability),
                            'predicted_answer': vocabulary[int(choice)],
                        })

            predictions = pd.DataFrame(rows_out)
            scored = frame.merge(predictions, on='image', validate='one_to_one')
            scored['predicted_answerable'] = (
                scored.answerability_probability >= threshold
            ).astype(int)
            scored['prediction'] = np.where(
                scored.predicted_answerable == 1,
                scored.predicted_answer, 'unanswerable',
            )
            scored['vqa_score'] = [
                vqa_score(pred, answers)
                for pred, answers in zip(scored.prediction, scored.answers)
            ]
            scored['variant'] = variant
            scored['condition'] = condition
            scored['threshold'] = threshold
            all_records.extend(scored[[
                'image', 'variant', 'condition', 'answerable', 'prediction',
                'predicted_answer', 'answerability_probability', 'predicted_answerable',
                'vqa_score', 'threshold',
            ]].to_dict('records'))

        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    per_image = pd.DataFrame(all_records)
    per_image.to_csv(OUT / 'per_image_predictions.csv', index=False)
    summaries = []
    for (variant, condition), group in per_image.groupby(['variant', 'condition']):
        truth = group.answerable.to_numpy()
        prob = group.answerability_probability.to_numpy()
        answered = group.predicted_answerable.to_numpy()
        summaries.append({
            'variant': variant,
            'condition': condition,
            'examples': int(len(group)),
            'vqa_style_score': float(group.vqa_score.mean()),
            'answerable_vqa_score': float(group.loc[group.answerable == 1, 'vqa_score'].mean()),
            'answerability_ap': float(average_precision_score(truth, prob)),
            'fraction_answered': float(answered.mean()),
            'unanswerable_abstain_recall': float(((truth == 0) & (answered == 0)).sum() / max((truth == 0).sum(), 1)),
            'fixed_threshold': float(group.threshold.iloc[0]),
        })
    summary = pd.DataFrame(summaries)
    clean = summary[summary.condition == 'clean'].set_index('variant')
    for column in ['vqa_style_score', 'answerable_vqa_score', 'answerability_ap',
                   'fraction_answered', 'unanswerable_abstain_recall']:
        summary[f'{column}_delta_vs_clean'] = [
            float(row[column] - clean.loc[row.variant, column])
            for _, row in summary.iterrows()
        ]
    summary.to_csv(OUT / 'condition_summary.csv', index=False)
    (OUT / 'protocol.json').write_text(json.dumps({
        'split': 'official VizWiz val.json (4,319 examples; held-out test in Notebook 07)',
        'thresholds': 'fixed from each run threshold.json; not retuned',
        'conditions': {
            'clean': 'no image change',
            'blur_r2': 'Gaussian blur radius 2.0 pixels',
            'brightness_0.6': 'brightness multiplier 0.6',
            'rotation_10deg': '10 degree rotation, fixed-size canvas, gray fill',
        },
        'seed': SEED,
        'note': 'Supplemental descriptive evaluation; no training or checkpoint selection.',
    }, indent=2), encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'\nSaved robustness outputs under: {OUT}')


if __name__ == '__main__':
    main()
