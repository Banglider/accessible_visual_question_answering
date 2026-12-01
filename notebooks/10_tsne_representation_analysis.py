"""Visualize paired CLIP representations before and after LoRA fine-tuning.

Run in the same Colab environment as Notebook 07 after mounting the McMaster
Drive. This is inference and visualization only: it does not train or select a
checkpoint. The official VizWiz validation split is used descriptively, so the
result must not be used to tune models, thresholds, or other project choices.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.manifold import TSNE
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, CLIPModel
from peft import LoraConfig, get_peft_model


# In Colab, mount Drive in a cell before running this file:
# from google.colab import drive; drive.mount('/content/drive')
BASE = Path('/content/drive/MyDrive/VQA-Project')
DATA = BASE / 'data'
EXPERIMENTS = BASE / 'results/clip_multitask_lora_v2'
OUTPUT = BASE / 'results/tsne_10'
ANNOTATIONS = DATA / 'Annotations/val.json'
IMAGES = DATA / 'val'

SEED = 740
MAX_PER_ANSWERABILITY_CLASS = 250
BATCH_SIZE = 16
MODEL_ID = 'openai/clip-vit-base-patch32'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairedImageQuestionDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_dir: Path):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        with Image.open(self.image_dir / row.image) as image:
            image = image.convert('RGB')
        return {
            'image': image,
            'image_id': str(row.image),
            'question': str(row.question),
            'answerable': int(row.answerable),
        }


class CLIPFusionEncoder(nn.Module):
    """Notebook 07's CLIP + LoRA setup, returning its exact fused head input."""

    def __init__(self, variant: str, model_id: str, config: dict, answer_count: int):
        super().__init__()
        self.variant = variant
        clip = CLIPModel.from_pretrained(model_id)
        dimension = clip.config.projection_dim
        if variant == 'lora':
            clip = get_peft_model(
                clip,
                LoraConfig(
                    r=int(config['rank']),
                    lora_alpha=int(config['alpha']),
                    lora_dropout=float(config['lora_dropout']),
                    target_modules=['q_proj', 'v_proj'],
                    bias='none',
                    task_type=None,
                ),
            )
        else:
            for parameter in clip.parameters():
                parameter.requires_grad_(False)
        self.clip = clip
        self.answerability_head = nn.Sequential(
            nn.LayerNorm(4 * dimension), nn.Linear(4 * dimension, 256),
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1),
        )
        self.answer_head = nn.Sequential(
            nn.LayerNorm(4 * dimension), nn.Linear(4 * dimension, 512),
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, answer_count),
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        output = self.clip(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            pixel_values=inputs['pixel_values'],
            return_loss=False,
            return_dict=True,
        )
        text = nn.functional.normalize(output.text_embeds.float(), dim=-1)
        image = nn.functional.normalize(output.image_embeds.float(), dim=-1)
        fused = torch.cat((image, text, image * text, torch.abs(image - text)), dim=-1)
        return fused


def load_encoder(variant: str, answer_count: int) -> CLIPFusionEncoder:
    run_dir = EXPERIMENTS / variant / 'full'
    config_path = run_dir / 'config.json'
    checkpoint_path = run_dir / 'best_trainable.pt'
    for path in (config_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; confirm the full-run checkpoint is in Drive.')

    config = json.loads(config_path.read_text())
    if config.get('variant') != variant or config.get('model_id') != MODEL_ID:
        raise ValueError(f'Unexpected {variant} checkpoint config: {config}')
    if int(config.get('answer_classes', -1)) != answer_count:
        raise ValueError('Checkpoint answer vocabulary size differs from its saved vocabulary.')

    encoder = CLIPFusionEncoder(variant, MODEL_ID, config, answer_count)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('variant') != variant or checkpoint.get('model_id') != MODEL_ID:
        raise ValueError(f'Checkpoint metadata does not match expected {variant} model.')
    weights = checkpoint['weights']
    # Only trainable weights were saved by Notebook 07. The pretrained frozen
    # CLIP weights are restored from the same named base model.
    missing, unexpected = encoder.load_state_dict(weights, strict=False)
    if unexpected:
        raise ValueError(f'Unexpected checkpoint parameters for {variant}: {unexpected[:5]}')
    required = [key for key in encoder.state_dict() if 'lora_' in key]
    if variant == 'lora' and not set(required).issubset(weights):
        raise ValueError('LoRA checkpoint is missing one or more adapter tensors.')
    if not any('answerability_head' in key for key in weights):
        raise ValueError('Saved checkpoint is missing the trained task heads.')
    print(f'Loaded {variant} epoch {checkpoint.get("epoch")} from {checkpoint_path}')
    return encoder.to(DEVICE).eval()


def sample_examples() -> pd.DataFrame:
    if not ANNOTATIONS.is_file() or not IMAGES.is_dir():
        raise FileNotFoundError(f'Expected held-out annotations and images under {DATA}')
    frame = pd.DataFrame(json.loads(ANNOTATIONS.read_text(encoding='utf-8')))
    if len(frame) != 4319 or not frame.image.is_unique:
        raise ValueError(f'Expected 4,319 unique held-out examples, found {len(frame)}')
    frame['answerable'] = frame.answerable.astype(int)
    if not set(frame.answerable.unique()).issubset({0, 1}):
        raise ValueError('Expected binary answerability labels.')

    # Balanced sampling makes both label groups visible in the figure. These
    # labels are used only to color a descriptive plot, never for model fitting.
    sampled = []
    for label, group in frame.groupby('answerable', sort=True):
        count = min(MAX_PER_ANSWERABILITY_CLASS, len(group))
        sampled.append(group.sample(n=count, random_state=SEED))
    result = pd.concat(sampled, ignore_index=True)
    result = result.sort_values('image', kind='stable').reset_index(drop=True)
    print('Descriptive sample:', len(result), '| class counts:',
          result.answerable.value_counts().sort_index().to_dict())
    return result[['image', 'question', 'answerable']]


def extract_features(
    encoder: CLIPFusionEncoder,
    processor: AutoProcessor,
    examples: pd.DataFrame,
) -> np.ndarray:
    def collate(items: list[dict]) -> dict:
        batch = processor(
            text=[item['question'] for item in items],
            images=[item['image'] for item in items],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors='pt',
        )
        batch['image_ids'] = [item['image_id'] for item in items]
        return batch

    loader = DataLoader(
        PairedImageQuestionDataset(examples, IMAGES),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    features = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: value.to(DEVICE) for key, value in batch.items()
                      if key != 'image_ids'}
            fused = encoder(inputs)
            # Normalize the full fusion vector for cosine-distance t-SNE.
            fused = nn.functional.normalize(fused.float(), dim=-1)
            features.append(fused.cpu().numpy())
    return np.concatenate(features, axis=0)


def save_joint_tsne(
    frozen: np.ndarray,
    lora: np.ndarray,
    examples: pd.DataFrame,
) -> None:
    if frozen.shape != lora.shape or frozen.shape[0] != len(examples):
        raise ValueError(f'Paired feature arrays do not align: {frozen.shape}, {lora.shape}')

    joint = np.vstack((frozen, lora))
    perplexity = min(30.0, max(5.0, (len(joint) - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init='random',
        learning_rate='auto',
        max_iter=1500,
        metric='cosine',
        random_state=SEED,
    )
    coordinates = tsne.fit_transform(joint)
    n = len(examples)
    frozen_xy, lora_xy = coordinates[:n], coordinates[n:]

    output_frame = examples[['image', 'answerable']].copy()
    output_frame['frozen_tsne_x'] = frozen_xy[:, 0]
    output_frame['frozen_tsne_y'] = frozen_xy[:, 1]
    output_frame['lora_tsne_x'] = lora_xy[:, 0]
    output_frame['lora_tsne_y'] = lora_xy[:, 1]
    output_frame.to_csv(OUTPUT / 'paired_tsne_coordinates.csv', index=False)

    colors = {0: '#d55e00', 1: '#0072b2'}
    fig, ax = plt.subplots(figsize=(11, 8))
    for index in range(n):
        ax.plot(
            [frozen_xy[index, 0], lora_xy[index, 0]],
            [frozen_xy[index, 1], lora_xy[index, 1]],
            color='#9aa0a6', alpha=0.16, linewidth=0.55, zorder=1,
        )
    labels = examples.answerable.to_numpy()
    for label, class_name in ((0, 'Unanswerable reference label'), (1, 'Answerable reference label')):
        mask = labels == label
        ax.scatter(frozen_xy[mask, 0], frozen_xy[mask, 1], s=27,
                   marker='o', c=colors[label], alpha=0.72,
                   edgecolors='white', linewidths=0.25,
                   label=f'{class_name} · frozen', zorder=2)
        ax.scatter(lora_xy[mask, 0], lora_xy[mask, 1], s=31,
                   marker='^', c=colors[label], alpha=0.84,
                   edgecolors='white', linewidths=0.25,
                   label=f'{class_name} · LoRA', zorder=3)
    ax.set_title('Paired image–question representations before and after LoRA')
    ax.set_xlabel('t-SNE dimension 1 (arbitrary units)')
    ax.set_ylabel('t-SNE dimension 2 (arbitrary units)')
    ax.legend(frameon=True, fontsize=9, ncol=2, loc='best')
    ax.text(
        0.01, 0.01,
        'Same examples and one joint t-SNE fit; lines connect each example’s two representations. '
        'Descriptive held-out sample; do not use for model selection.',
        transform=ax.transAxes, fontsize=8, color='#444', va='bottom',
    )
    ax.grid(alpha=0.12)
    fig.tight_layout()
    fig.savefig(OUTPUT / 'paired_representation_tsne.png', dpi=220, bbox_inches='tight')
    fig.savefig(OUTPUT / 'paired_representation_tsne.svg', bbox_inches='tight')
    plt.close(fig)

    metadata = {
        'seed': SEED,
        'split': 'official VizWiz val, used descriptively only',
        'sample_size': int(n),
        'answerability_counts': {
            'unanswerable': int((labels == 0).sum()),
            'answerable': int((labels == 1).sum()),
        },
        'feature': 'L2-normalized Notebook 07 fused image/text CLIP representation '
                   '[image, text, image*text, abs(image-text)]',
        'distance': 'cosine',
        'perplexity': perplexity,
        'iterations': 1500,
        'checkpoint_paths': {
            'frozen': str(EXPERIMENTS / 'frozen/full/best_trainable.pt'),
            'lora': str(EXPERIMENTS / 'lora/full/best_trainable.pt'),
        },
        'warning': 'Do not use held-out labels or this visualization to select checkpoints, '
                   'thresholds, or other model settings.',
    }
    (OUTPUT / 'paired_tsne_metadata.json').write_text(json.dumps(metadata, indent=2))
    print('Saved plot and coordinates to', OUTPUT)


def main() -> None:
    seed_everything(SEED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    vocab_path = EXPERIMENTS / 'frozen/full/answer_vocab.json'
    if not vocab_path.is_file():
        raise FileNotFoundError(f'Missing saved answer vocabulary: {vocab_path}')
    answer_vocab = json.loads(vocab_path.read_text())
    lora_vocab_path = EXPERIMENTS / 'lora/full/answer_vocab.json'
    if not lora_vocab_path.is_file() or json.loads(lora_vocab_path.read_text()) != answer_vocab:
        raise ValueError('Frozen and LoRA runs do not share the same saved answer vocabulary.')

    examples = sample_examples()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    frozen_encoder = load_encoder('frozen', len(answer_vocab))
    frozen_features = extract_features(frozen_encoder, processor, examples)
    del frozen_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lora_encoder = load_encoder('lora', len(answer_vocab))
    lora_features = extract_features(lora_encoder, processor, examples)
    del lora_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    save_joint_tsne(frozen_features, lora_features, examples)


if __name__ == '__main__':
    main()
