"""Build a compact completed MKG-Y package, reusing verified unchanged features."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
GRAPH_FILES = ['entity2id.txt', 'relation2id.txt', 'train.txt', 'valid.txt', 'test.txt']
CORE_FILES = set(GRAPH_FILES + ['img_features.pth', 'text_features.pth', 'to_skip.pickle'])


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def entity_keys(path):
    rows = [line.rsplit(maxsplit=1) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    mapping = {int(i): key for key, i in rows}
    assert len(mapping) == len(rows) and sorted(mapping) == list(range(len(rows)))
    return [mapping[i] for i in range(len(rows))]


def descriptions(dataset, keys):
    info = read_json(dataset / 'entity_info.json')
    return [info[key].get('description', '').strip() for key in keys]


def valid_text(text):
    # Identical to encode_mkgy_modalities.py, including placeholder handling.
    return bool(text) and 'disambiguation' not in text.lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/MKG-Y-completed-20261123')
    parser.add_argument('--base-dataset', type=Path, default=ROOT / 'datasets/MKG-Y')
    parser.add_argument('--base-features', type=Path, default=ROOT / 'datasets/MKG-Y-embeddings-clip-mpnet')
    parser.add_argument('--base-package', type=Path, default=ROOT / 'datasets/mkg-y-pth')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/mkg-y-completed-pth')
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(8)
    args.output = args.output.resolve()
    args.report_dir = args.report_dir.resolve()
    if args.output.exists() or args.report_dir.exists():
        raise FileExistsError('Output/report directories must be new; existing data will not be overwritten')

    for name in GRAPH_FILES:
        assert (args.dataset / name).read_bytes() == (args.base_dataset / name).read_bytes(), name
        assert (args.dataset / name).read_bytes() == (args.base_package / name).read_bytes(), name
    metadata_paths = [args.dataset / 'entity_info.json',
                      args.dataset / 'image_alignment/entity_id2images.json',
                      args.dataset / 'dataset_summary.json',
                      args.base_dataset / 'entity_info.json',
                      args.base_features / 'encoding_summary.json']
    snapshots = {str(path): sha256(path) for path in metadata_paths}
    summary = read_json(args.dataset / 'dataset_summary.json')
    cache = read_json(args.base_features / 'encoding_summary.json')
    assert cache['image_encoder'] == 'CLIP ViT-B/32'
    assert cache['text_encoder'] == 'all-mpnet-base-v2'
    assert cache['normalization'] == 'L2'
    keys = entity_keys(args.dataset / 'entity2id.txt')
    n = len(keys)
    assert np.array_equal(np.load(args.base_features / 'entity_ids.npy'), np.arange(n))
    image_base = torch.load(args.base_features / 'img_features.pth', map_location='cpu', weights_only=True)
    text_base = torch.load(args.base_features / 'text_features.pth', map_location='cpu', weights_only=True)
    image_base_mask = torch.load(args.base_features / 'image_mask.pth', map_location='cpu', weights_only=True)
    text_base_mask = torch.load(args.base_features / 'text_mask.pth', map_location='cpu', weights_only=True)
    assert image_base.shape == (n, 512) and text_base.shape == (n, 768)
    for name in ['img_features.pth', 'text_features.pth']:
        assert sha256(args.base_features / name) == sha256(args.base_package / name), name
    expected_base_mask = torch.tensor([valid_text(t) for t in descriptions(args.base_dataset, keys)])
    assert torch.equal(expected_base_mask, text_base_mask)
    assert set(map(int, cache['selected_images'])) == set(image_base_mask.nonzero().flatten().tolist())

    args.report_dir.mkdir(parents=True)
    args.output.mkdir(parents=True)
    shutil.copy2(Path(__file__), args.report_dir / 'preparation_script.py')
    shutil.copy2(args.dataset / 'dataset_summary.json', args.report_dir / 'source_dataset_summary.json')
    print('Source graph matches original dataset and baseline feature package', flush=True)

    base_texts = descriptions(args.base_dataset, keys)
    texts = descriptions(args.dataset, keys)
    text_mask = torch.tensor([valid_text(t) for t in texts])
    text_reuse = text_mask & text_base_mask & torch.tensor([a == b for a, b in zip(texts, base_texts)])
    text_features = torch.zeros_like(text_base)
    text_features[text_reuse] = text_base[text_reuse]
    text_ids = (text_mask & ~text_reuse).nonzero().flatten()
    print(f'Text: reuse {int(text_reuse.sum())}, encode {len(text_ids)}, missing {int((~text_mask).sum())}', flush=True)
    if len(text_ids):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(ROOT / 'Sentence-BERT/all-mpnet-base-v2'), device=args.device)
        assert model.get_sentence_embedding_dimension() == text_base.shape[1]
        text_features[text_ids] = torch.from_numpy(model.encode(
            [texts[i] for i in text_ids.tolist()], batch_size=32,
            normalize_embeddings=True, show_progress_bar=True,
        ))
        del model
    torch.save(text_features, args.output / 'text_features.pth')
    print('Text encoding complete', flush=True)

    image_index = read_json(args.dataset / 'image_alignment/entity_id2images.json')
    image_features = torch.zeros_like(image_base)
    image_mask = torch.zeros(n, dtype=torch.bool)
    image_reuse = torch.zeros(n, dtype=torch.bool)
    selected, errors, image_ids, pending_paths = {}, [], [], []
    for i in range(n):
        for rel in image_index.get(str(i), []):
            path = args.dataset / rel
            cached_rel = cache['selected_images'].get(str(i))
            if bool(image_base_mask[i]) and rel == cached_rel:
                if sha256(path) == sha256(args.base_dataset / cached_rel):
                    image_features[i] = image_base[i]
                    image_mask[i] = image_reuse[i] = True
                    selected[str(i)] = rel
                    break
            try:
                with Image.open(path) as image:
                    image.convert('RGB').load()
                image_ids.append(i)
                pending_paths.append(path)
                image_mask[i] = True
                selected[str(i)] = rel
                break
            except Exception as exc:
                errors.append({'entity_id': i, 'path': rel, 'error': str(exc)})
        if i % 2000 == 0:
            print(f'Image cache verified: {i}/{n}', flush=True)
    print(f'Image: reuse {int(image_reuse.sum())}, encode {len(image_ids)}, missing {int((~image_mask).sum())}', flush=True)
    if image_ids:
        import clip
        model, preprocess = clip.load(str(ROOT / 'CLIP/ViT-B-32.pt'), device=args.device)
        model.eval()
        for start in range(0, len(image_ids), 32):
            batch = []
            for path in pending_paths[start:start + 32]:
                with Image.open(path) as image:
                    batch.append(preprocess(image.convert('RGB')))
            with torch.inference_mode():
                encoded = model.encode_image(torch.stack(batch).to(args.device)).float()
                encoded /= encoded.norm(dim=1, keepdim=True).clamp_min(1e-12)
            image_features[image_ids[start:start + 32]] = encoded.cpu()
            print(f'New image features: {min(start + 32, len(image_ids))}/{len(image_ids)}', flush=True)
        del model
    torch.save(image_features, args.output / 'img_features.pth')
    for name in GRAPH_FILES:
        shutil.copy2(args.dataset / name, args.output / name)
    shutil.copy2(args.base_package / 'to_skip.pickle', args.output / 'to_skip.pickle')

    for features, mask, base, reuse in [(text_features, text_mask, text_base, text_reuse),
                                         (image_features, image_mask, image_base, image_reuse)]:
        assert torch.isfinite(features).all()
        assert torch.equal(features[reuse], base[reuse])
        assert (features[~mask] == 0).all()
        assert torch.allclose(features[mask].norm(dim=1), torch.ones(int(mask.sum())), atol=1e-5)
    assert int(image_mask.sum()) == summary['completed_image_entities']
    assert int(text_mask.sum()) == summary['completed_text_entities']
    assert {f.name for f in args.output.iterdir()} == CORE_FILES
    for path, before in snapshots.items():
        assert sha256(Path(path)) == before, f'Source changed while encoding: {path}'

    torch.save(text_mask, args.report_dir / 'text_mask.pth')
    torch.save(image_mask, args.report_dir / 'image_mask.pth')
    report = {
        'status': 'passed', 'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'dataset': str(args.dataset.resolve()), 'output': str(args.output),
        'image_encoder': 'CLIP ViT-B/32', 'text_encoder': 'all-mpnet-base-v2',
        'image_shape': list(image_features.shape), 'text_shape': list(text_features.shape),
        'text_available': int(text_mask.sum()), 'image_available': int(image_mask.sum()),
        'text_missing': int((~text_mask).sum()), 'image_missing': int((~image_mask).sum()),
        'text_reused': int(text_reuse.sum()), 'image_reused': int(image_reuse.sum()),
        'text_encoded_ids': text_ids.tolist(), 'image_encoded_ids': image_ids,
        'normalization': 'L2', 'missing_policy': 'zero vector',
        'image_policy': 'first readable image in entity_id2images index; unchanged cached images verified by SHA256',
        'unchanged_feature_rows_bitwise_identical': True,
        'source_metadata_sha256': snapshots,
        'source_graph_identical_to_baseline': True,
        'output_sha256': {name: sha256(args.output / name) for name in sorted(CORE_FILES)},
        'image_errors': errors, 'selected_images': selected,
        'encoder_assets': {
            'CLIP/ViT-B-32.pt': sha256(ROOT / 'CLIP/ViT-B-32.pt'),
            **{str(path.relative_to(ROOT)): sha256(path)
               for path in sorted((ROOT / 'Sentence-BERT/all-mpnet-base-v2').rglob('*'))
               if path.is_file()},
        },
    }
    write_json(args.report_dir / 'encoding_report.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ['selected_images', 'encoder_assets', 'source_metadata_sha256', 'output_sha256', 'text_encoded_ids', 'image_encoded_ids']}, ensure_ascii=False, indent=2), flush=True)
    print('Completed compact dataset: exactly 8 files', flush=True)


if __name__ == '__main__':
    main()
