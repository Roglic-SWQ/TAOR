"""Offline, entity-aligned modality features for original or completed MKG-Y."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import clip
from sentence_transformers import SentenceTransformer

p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True)
p.add_argument('--output', required=True)
p.add_argument('--device', default='cpu')
a = p.parse_args()
torch.set_num_threads(8)
root = Path(__file__).resolve().parents[1]
data, out = Path(a.dataset), Path(a.output)
out.mkdir(parents=True, exist_ok=True)
mapping = {}
for line in (data/'entity2id.txt').read_text().splitlines():
    key, idx = line.rsplit(maxsplit=1)
    mapping[int(idx)] = key
assert sorted(mapping) == list(range(len(mapping)))
n = len(mapping)
info = json.loads((data/'entity_info.json').read_text())
texts = [info[mapping[i]].get('description', '').strip() for i in range(n)]
# Treat dataset disambiguation placeholders as unavailable descriptions.
mask_t = torch.tensor([bool(t) and 'disambiguation' not in t.lower() for t in texts])
model = SentenceTransformer(str(root/'Sentence-BERT/all-mpnet-base-v2'), device=a.device)
t = torch.zeros(n, model.get_sentence_embedding_dimension())
ids = mask_t.nonzero().flatten()
t[ids] = torch.from_numpy(model.encode([texts[i] for i in ids.tolist()], batch_size=32, normalize_embeddings=True, show_progress_bar=True))
torch.save(t, out/'text_features.pth')
torch.save(mask_t, out/'text_mask.pth')
print('Text encoding complete', flush=True)
del model
model, preprocess = clip.load(str(root/'CLIP/ViT-B-32.pt'), device=a.device)
model.eval()
images = json.loads((data/'image_alignment/entity_id2images.json').read_text())
v = torch.zeros(n, 512)
mask_v = torch.zeros(n, dtype=torch.bool)
errors, selected = [], {}
batch, batch_ids = [], []
def flush():
    if not batch:
        return
    with torch.inference_mode():
        features = model.encode_image(torch.stack(batch).to(a.device)).float()
        features /= features.norm(dim=1, keepdim=True).clamp_min(1e-12)
    v[batch_ids] = features.cpu()
    mask_v[batch_ids] = True
    batch.clear()
    batch_ids.clear()
    torch.save(v, out/'img_features.partial.pth')
for i in range(n):
    for rel in images.get(str(i), []):
        try:
            with Image.open(data/rel) as im:
                tensor = preprocess(im.convert('RGB'))
            batch.append(tensor)
            batch_ids.append(i)
            selected[str(i)] = rel
            break
        except Exception as e:
            errors.append({'entity_id': i, 'path': rel, 'error': str(e)})
    if len(batch) >= 32:
        flush()
    if i % 500 == 0:
        print(f'Images {i}/{n}', flush=True)
flush()
torch.save(v, out/'img_features.pth')
torch.save(mask_v, out/'image_mask.pth')
np.save(out/'entity_ids.npy', np.arange(n))
summary = dict(dataset=str(data.resolve()), image_encoder='CLIP ViT-B/32', text_encoder='all-mpnet-base-v2', image_shape=list(v.shape), text_shape=list(t.shape), image_available=int(mask_v.sum()), text_available=int(mask_t.sum()), image_policy='first readable image in entity_id2images index', normalization='L2', missing_policy='zero vector plus explicit availability mask', selected_images=selected, image_errors=errors)
(out/'encoding_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print('Encoding complete', flush=True)
