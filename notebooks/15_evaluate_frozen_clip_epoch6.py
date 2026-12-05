# Checkpoint-only evaluation on the official VizWiz validation split.
import argparse
import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoProcessor, CLIPModel

parser = argparse.ArgumentParser(description=__doc__ or 'Evaluate the saved epoch 6 checkpoint.')
parser.add_argument('--base', type=Path, help='Local or mounted VQA-Project folder.')
parser.add_argument('--checkpoint', type=Path, help='Override the location of the saved epoch 6 weights.')
parser.add_argument('--annotations', type=Path, help='Override the location of val.json.')
parser.add_argument('--images', type=Path, help='Override the location of the validation JPEGs.')
parser.add_argument('--output', type=Path, help='Override the comparison output directory.')
parser.add_argument('--smoke-only', action='store_true', help='Use four available images and skip scoring.')
in_colab = 'google.colab' in sys.modules
args = parser.parse_args([] if in_colab and 'ipykernel' in sys.modules else None)
if args.base is None:
    if not in_colab:
        parser.error('--base is required outside Colab')
    from google.colab import drive
    drive.mount('/content/drive')

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
    print('GPU: Apple Metal (MPS)', flush=True)
else:
    raise RuntimeError('PyTorch could not access a CUDA or Apple Metal GPU.')

INFERENCE_PRECISION = 'float16 autocast' if DEVICE.type == 'cuda' else 'float32'
ImageFile.LOAD_TRUNCATED_IMAGES = True

base = args.base or Path('/content/drive/MyDrive/VQA-Project')
runs = base / 'results/clip_multitask_lora_v2/frozen'
original_run = runs / 'full'
extended_run = runs / 'epoch_extension_8'
annotations = args.annotations or base / 'data/Annotations/val.json'
images = args.images or base / 'data/val'
output = args.output or extended_run / 'heldout_checkpoint_evaluation' / DEVICE.type
VARIANT = 'frozen'
BATCH_SIZE = 4

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

checkpoint = torch.load(args.checkpoint or extended_run / 'best_trainable.pt',
                        map_location='cpu', weights_only=True)
MODEL_ID = checkpoint['model_id']
assert checkpoint['variant'] == VARIANT and checkpoint['epoch'] == 6
assert MODEL_ID == 'openai/clip-vit-base-patch32'
answer_classes = checkpoint['weights']['answer_head.4.weight'].shape[0]
assert answer_classes == 500
if args.smoke_only:
    # A forward pass can validate the checkpoint without decoding the class IDs.
    id2answer = dict(enumerate(range(answer_classes)))
else:
    config = read_json(extended_run / 'config.json')
    assert config['variant'] == VARIANT and config['seed'] == 740
    assert config['model_id'] == MODEL_ID and config['batch_size'] == BATCH_SIZE
    vocab = read_json(extended_run / 'answer_vocab.json')
    assert len(vocab) == config['answer_classes'] == answer_classes and len(set(vocab)) == len(vocab)
    id2answer = dict(enumerate(vocab))
    threshold = float(read_json(extended_run / 'threshold.json')['tau'])
    assert threshold == 0.46
frame = pd.DataFrame(read_json(annotations))
assert len(frame) == 4319 and frame['image'].is_unique
frame['answerable'] = frame['answerable'].astype(int)
frame['answer_id'] = -100  # Inference never uses the answer class label.
if args.smoke_only:
    sample_files = {path.name for path in images.glob('*.jpg')}
    smoke_rows = frame.loc[frame.image.isin(sample_files)].head(BATCH_SIZE)
    if len(smoke_rows) != BATCH_SIZE:
        raise FileNotFoundError(f'Need at least {BATCH_SIZE} matching validation JPEGs in {images}')
else:
    missing = [image for image in frame.image if not (images / image).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing validation JPEGs in {images}: {missing[:5]}')
    smoke_rows = frame.head(BATCH_SIZE)
    assert vocab == read_json(original_run / 'answer_vocab.json'), 'The model vocabularies differ.'
    baseline_threshold = float(read_json(original_run / 'threshold.json')['tau'])
    assert baseline_threshold == 0.56
    baseline = pd.read_csv(original_run / 'test_predictions.csv', keep_default_na=False)
    assert len(baseline) == len(frame) and baseline.image.is_unique
    assert set(baseline.image) == set(frame.image)
    baseline = frame.merge(
        baseline[['image', 'predicted_answer', 'answerability_probability', 'prediction']]
            .rename(columns={'prediction': 'saved_prediction'}),
        on='image', validate='one_to_one',
    )
print('Verified the validation IDs and the epoch 6 checkpoint metadata.', flush=True)


def norm_simple(x):
    return re.sub(r'\s+', ' ', str(x).strip().lower())

class VizWizDataset(Dataset):
    def __init__(self, frame, folder, no_image=False):
        self.frame = frame.reset_index(drop=True)
        self.folder = Path(folder)
        self.no_image = no_image
    def __len__(self): return len(self.frame)
    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        image = None
        if not self.no_image:
            with Image.open(self.folder / row.image) as im:
                image = im.convert('RGB')
        return dict(image=image, question=str(row.question),
                    label_ab=int(row.answerable), label_ans=int(row.answer_id),
                    image_id=row.image)

def collate(items):
    batch = processor(
        text=[i['question'] for i in items],
        images=None if VARIANT=='question_only' else [i['image'] for i in items],
        padding=True, truncation=True, max_length=77,
        return_tensors='pt'
    )
    return dict(inputs=batch,
                y_ab=torch.tensor([i['label_ab'] for i in items],dtype=torch.float32),
                y_ans=torch.tensor([i['label_ans'] for i in items],dtype=torch.long),
                image_ids=[i['image_id'] for i in items])

class CLIPMultiTask(nn.Module):
    def __init__(self, variant, answer_count):
        super().__init__()
        self.variant = variant
        clip = CLIPModel.from_pretrained(MODEL_ID)
        self.clip = clip
        for param in self.clip.parameters():
            param.requires_grad_(False)
        d = clip.config.projection_dim
        self.answerability_head = nn.Sequential(nn.LayerNorm(4*d), nn.Linear(4*d,256),
             nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,1))
        self.answer_head = nn.Sequential(nn.LayerNorm(4*d),nn.Linear(4*d,512),
             nn.ReLU(),nn.Dropout(0.2),nn.Linear(512,answer_count))

    def train(self, mode=True):
        super().train(mode)
        if self.variant != 'lora': self.clip.eval()
        return self

    def forward(self, inputs):
        ids=inputs['input_ids']; mask=inputs['attention_mask']
        enable_backbone_grad = self.variant=='lora' and torch.is_grad_enabled()
        with torch.set_grad_enabled(enable_backbone_grad):
            if self.variant=='question_only':
                txt=self.clip.get_text_features(input_ids=ids,attention_mask=mask)
                if not torch.is_tensor(txt): txt=txt.pooler_output
                img=torch.zeros_like(txt)
            else:
                outputs=self.clip(input_ids=ids,attention_mask=mask,
                                  pixel_values=inputs['pixel_values'],
                                  return_loss=False,return_dict=True)
                txt=outputs.text_embeds
                img=outputs.image_embeds
            txt=F.normalize(txt.float(),dim=-1)
            if self.variant!='question_only': img=F.normalize(img.float(),dim=-1)
            fused=torch.cat([img,txt,img*txt,torch.abs(img-txt) if self.variant!='question_only' else torch.zeros_like(txt)],dim=-1)
        return self.answerability_head(fused).squeeze(-1),self.answer_head(fused)

def predict(dataloader):
    records=[]
    with torch.inference_mode():
        for batch in tqdm(dataloader,desc='VizWiz validation inference',leave=True):
            inputs={k:v.to(DEVICE) for k,v in batch['inputs'].items()}
            precision = torch.autocast('cuda', dtype=torch.float16) if DEVICE.type == 'cuda' else nullcontext()
            with precision:
                a_logits,ans_logits=model(inputs)
            probs=torch.sigmoid(a_logits.float()).cpu().numpy()
            choices=ans_logits.float().argmax(dim=-1).cpu().numpy()
            for image,p,choice in zip(batch['image_ids'],probs,choices):
                records.append(dict(image=image,answerability_probability=float(p),
                                    predicted_answer=id2answer[int(choice)]))
    pred=pd.DataFrame(records)
    assert pred['image'].is_unique
    return pred

def vqa_style_score(pred,answers):
    p=norm_simple(pred)
    refs=[norm_simple(a['answer']) for a in answers]
    assert len(refs)==10
    return float(np.mean([min(sum(p==ref for j,ref in enumerate(refs) if j!=i)/3.,1.) for i in range(10)]))

def score_dataset(frame, tau):
    frame=frame.copy()
    frame['predicted_answerable']=(frame.answerability_probability>=tau).astype(int)
    frame['prediction']=np.where(frame.predicted_answerable==1,frame.predicted_answer,'unanswerable')
    frame['vqa_score']=[vqa_style_score(p,a) for p,a in zip(frame.prediction,frame.answers)]
    truths=frame.answerable.to_numpy()
    probs=frame.answerability_probability.to_numpy()
    pred=frame.predicted_answerable.to_numpy()
    precision,recall,f1,_=precision_recall_fscore_support(truths,pred,average='binary',zero_division=0)
    accepted=frame.loc[frame.predicted_answerable==1]
    return frame,dict(
        examples=int(len(frame)),vqa_accuracy=float(frame.vqa_score.mean()),
        answerable_vqa=float(frame.loc[frame.answerable==1,'vqa_score'].mean()),
        unanswerable_vqa=float(frame.loc[frame.answerable==0,'vqa_score'].mean()),
        answerability_AP=float(average_precision_score(truths,probs)),
        answerable_precision=float(precision),answerable_recall=float(recall),
        answerable_f1=float(f1),
        answerability_accuracy=float((truths==pred).mean()),
        fraction_answered=float(len(accepted)/len(frame)),
        error_among_answered=float(1-accepted.vqa_score.mean()) if len(accepted) else None,
        TP_answerable=int(((truths==1)&(pred==1)).sum()),
        FP_answerable=int(((truths==0)&(pred==1)).sum()),
        FN_answerable=int(((truths==1)&(pred==0)).sum()),
        TN_answerable=int(((truths==0)&(pred==0)).sum()),threshold=float(tau))


processor = AutoProcessor.from_pretrained(MODEL_ID)
model = CLIPMultiTask(VARIANT, answer_classes)
weights = checkpoint['weights']
expected_keys = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
assert expected_keys == set(weights), 'The checkpoint head weights do not match the model.'
assert all(torch.isfinite(weight).all() for weight in weights.values()), 'Nonfinite checkpoint weights.'
model.load_state_dict(weights, strict=False)
model.to(DEVICE).eval()

def validation_loader(rows):
    return DataLoader(VizWizDataset(rows, images), batch_size=BATCH_SIZE,
                      shuffle=False, collate_fn=collate, num_workers=0,
                      pin_memory=DEVICE.type == 'cuda')

smoke = predict(validation_loader(smoke_rows))
assert len(smoke) == BATCH_SIZE and np.isfinite(smoke.answerability_probability).all()
print(f'Epoch 6 checkpoint loaded; inference worked on {len(smoke)} examples.', flush=True)
if args.smoke_only:
    assert smoke.predicted_answer.between(0, answer_classes - 1).all()
    print('Four finite answerability scores and four valid answer class IDs.')
    sys.exit(0)
extension_pred = predict(validation_loader(frame))
assert len(extension_pred) == 4319
assert np.isfinite(extension_pred.answerability_probability).all()
extended = frame.merge(extension_pred, on='image', validate='one_to_one')
assert len(extended) == len(frame)
baseline_scored, baseline_metrics = score_dataset(baseline, baseline_threshold)
assert baseline_scored.prediction.eq(baseline_scored.saved_prediction).all()
extended_scored, extended_metrics = score_dataset(extended, threshold)

summary = pd.DataFrame.from_dict(
    {'original_frozen': baseline_metrics, 'epoch_6_frozen': extended_metrics}, orient='index'
)
summary.index.name = 'model'
delta = summary.loc['epoch_6_frozen'] - summary.loc['original_frozen']
output.mkdir(parents=True, exist_ok=True)
columns = ['image', 'question', 'answerable', 'prediction', 'predicted_answer',
           'answerability_probability', 'predicted_answerable', 'vqa_score']
extended_scored[columns].to_csv(output / 'validation_predictions.csv', index=False)
summary.to_csv(output / 'validation_comparison.csv')
(output / 'validation_metrics.json').write_text(
    json.dumps({'split': 'VizWiz official val', 'scoring': 'Notebook 07 VQA formula',
                'extension_checkpoint_epoch': checkpoint['epoch'],
                'extension_device': DEVICE.type, 'extension_precision': INFERENCE_PRECISION,
                'original_frozen': baseline_metrics, 'epoch_6_frozen': extended_metrics,
                'epoch_6_minus_original': delta.to_dict()}, indent=2), encoding='utf-8')
print(summary[['examples', 'vqa_accuracy', 'answerable_vqa', 'answerability_AP',
               'answerable_f1', 'fraction_answered', 'threshold']].to_string())
print('Saved comparison:', output, flush=True)
