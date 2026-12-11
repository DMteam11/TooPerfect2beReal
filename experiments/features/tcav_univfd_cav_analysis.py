"""Analyze UnivFD CAV stability and visualize skin CAVs through input optimization."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, laplace
from skimage.color import rgb2gray
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.tcav_activations import digest
from experiments.features.tcav_compare import write_csv
from experiments.features.tcav_univfd import (
    CAV_KEYS, OUTPUT, PILOT_MANIFEST, WEIGHTS, capture_blocks, center_crop,
    mask_chunks, pilot_inputs, pooled_features, render_edits,
)
from models.univfd import CLIP_MEAN, CLIP_STD, UnivFDDetector

OUT = OUTPUT / 'cav_analysis'
SUBSETS = ('ffhq', 'wiki', 'stylegan', 'text2img')
SEED = 20261205


def grid(path, titles, arrays):
    font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 15)
    panel = Image.new('RGB', (224 * len(arrays), 254), 'white')
    draw = ImageDraw.Draw(panel)
    for i, (title, image) in enumerate(zip(titles, arrays)):
        draw.text((224 * i + 5, 6), title, font=font, fill='black')
        panel.paste(Image.fromarray(image), (224 * i, 30))
    panel.save(path)


def samples_and_masks():
    _, _, samples, _, rows = pilot_inputs()
    chosen = [next(row for row in rows if row['subset'] == subset) for subset in SUBSETS]
    chosen_ids = {r['sample_id'] for r in chosen}
    masks = {}
    for group, weights, statuses in mask_chunks(argparse.Namespace(output=OUTPUT)):
        for row, alpha, status in zip(group, weights, statuses):
            if row['sample_id'] in chosen_ids:
                if status != 'ok':
                    raise ValueError(f"Selected sample does not have a valid mask: {row['sample_id']}")
                masks[row['sample_id']] = alpha
    return samples, chosen, masks


def optimize(args, mode):
    torch.set_num_threads(args.threads)
    model = UnivFDDetector(WEIGHTS, 'cpu')
    with np.load(OUTPUT / 'pilot.npz', allow_pickle=False) as archive:
        info = json.loads(str(archive['provenance']))
        if info['weights_id'] != model.weights_id:
            raise ValueError('CAV weights do not match model')
        vectors = archive['vectors']
    block = info['block']
    rng = np.random.default_rng(SEED)
    random = rng.standard_normal(1024)
    random /= np.linalg.norm(random)
    selections = [('patch +', 'patch', vectors[CAV_KEYS.index(('patch', 'skin'))], 1),
                  ('patch -', 'patch', vectors[CAV_KEYS.index(('patch', 'skin'))], -1),
                  ('CLS +', 'cls', vectors[CAV_KEYS.index(('cls', 'skin'))], 1),
                  ('CLS -', 'cls', vectors[CAV_KEYS.index(('cls', 'skin'))], -1),
                  ('patch random +', 'patch', random, 1)]
    samples, chosen, masks = samples_and_masks()
    if mode == 'face':
        selected = [(row['sample_id'], row['subset'], center_crop(load_rgb_image(samples[row['sample_id']].path)),
                     center_crop(masks[row['sample_id']][0])) for row in chosen]
        steps, lr = 80, .02
    else:
        selected = []
        for seed in (42, 123, 2026):
            generator = torch.Generator().manual_seed(seed)
            pixels = torch.clamp(.5 + .1 * torch.randn((224, 224, 3), generator=generator), 0, 1)
            selected.append((f'seed_{seed}', 'noise', (pixels.numpy() * 255).round().astype(np.uint8),
                             np.ones((224, 224), dtype=np.float32)))
        steps, lr = 160, .03
    mean = torch.tensor(CLIP_MEAN)[None, :, None, None]
    std = torch.tensor(CLIP_STD)[None, :, None, None]
    outputs = []
    OUT.mkdir(parents=True, exist_ok=True)
    with capture_blocks(model, (block,)) as captured:
        class StopAfterBlock(Exception):
            pass

        def stop_after_block(_module, _inputs, _output):
            raise StopAfterBlock

        block_layer = model.clip_model.visual.transformer.resblocks[block]
        for sid, subset, rgb, alpha in selected:
            original = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None] / 255
            original = original.repeat(len(selections), 1, 1, 1)
            alpha_t = torch.from_numpy(alpha.astype(np.float32))[None, None]
            directions = torch.tensor(np.stack([s[2] for s in selections]), dtype=torch.float32)
            signs = torch.tensor([s[3] for s in selections], dtype=torch.float32)
            token_indices = torch.tensor([0 if s[1] == 'patch' else 1 for s in selections])

            def evaluate(images):
                logit = model.forward_logits((images - mean) / std)
                pooled = pooled_features(captured[block])
                acts = pooled[torch.arange(len(selections)), token_indices]
                return logit, (acts * directions).sum(dim=1)

            def project(images):
                # The optimization target only depends on this intermediate block.
                handle = block_layer.register_forward_hook(stop_after_block)
                try:
                    try:
                        model.forward_logits((images - mean) / std)
                    except StopAfterBlock:
                        pass
                finally:
                    handle.remove()
                pooled = pooled_features(captured[block])
                acts = pooled[torch.arange(len(selections)), token_indices]
                return (acts * directions).sum(dim=1)

            with torch.no_grad():
                initial_logits, initial_projection = evaluate(original)
                initial_logits, initial_projection = initial_logits.clone(), initial_projection.clone()
                if not torch.allclose(project(original), initial_projection, atol=1e-6, rtol=1e-6):
                    raise ValueError('Intermediate and full forward projection disagree')
            delta = torch.zeros_like(original, requires_grad=True)
            optimizer = torch.optim.Adam([delta], lr=lr)
            for step in range(steps):
                optimizer.zero_grad()
                images = (original + alpha_t * delta).clamp(0, 1)
                projection = project(images)
                difference = images - original
                tv = (difference[:, :, :, 1:] - difference[:, :, :, :-1]).square().mean()
                tv += (difference[:, :, 1:, :] - difference[:, :, :-1, :]).square().mean()
                if mode == 'face':
                    penalty = 2 * difference.square().mean() + 4 * tv
                else:
                    image_tv = (images[:, :, :, 1:] - images[:, :, :, :-1]).square().mean()
                    image_tv += (images[:, :, 1:, :] - images[:, :, :-1, :]).square().mean()
                    penalty = .1 * (images - .5).square().mean() + .5 * image_tv
                loss = -(signs * projection).mean() + penalty
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    if mode == 'face':
                        delta.clamp_(-.08, .08)
                    else:
                        delta.copy_((original + delta).clamp(0, 1) - original)
                if (step + 1) % 20 == 0:
                    print(f'{mode} {sid}: {step + 1}/{steps}', flush=True)
            with torch.no_grad():
                arrays = ((original + alpha_t * delta).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
                quantized = torch.from_numpy(arrays.copy()).permute(0, 3, 1, 2).float() / 255
                logits, projection = evaluate(quantized)
            if mode == 'face':
                rgb256 = load_rgb_image(samples[sid].path)
                smooth = center_crop(render_edits(rgb256, masks[sid], ('strong',))['skin_strong'])
                tiles = [rgb, smooth, *arrays]
                titles = ['original', 'skin filter', *(x[0] for x in selections)]
                interior = binary_erosion(alpha > .9)
                before = laplace(rgb2gray(rgb))[interior].var()
            else:
                tiles, titles = [rgb, *arrays], ['initial', *(x[0] for x in selections)]
                before, interior = None, None
            grid(OUT / f'{mode}_{sid}_comparison.png', titles, tiles)
            for i, ((direction, token, _, sign), image) in enumerate(zip(selections, arrays)):
                Image.fromarray(image).save(OUT / f'{mode}_{sid}_{i}.png')
                ratio = float(laplace(rgb2gray(image))[interior].var() / before) if mode == 'face' and before > 0 else ''
                outputs.append({'sample_id': sid, 'subset': subset, 'direction': direction, 'token': token,
                                'sign': sign, 'projection_before': float(initial_projection[i]),
                                'projection_after': float(projection[i]),
                                'projection_change': float(projection[i]-initial_projection[i]),
                                'logit_before': float(initial_logits[i]), 'logit_after': float(logits[i]),
                                'laplacian_ratio': ratio, 'max_rgb_delta': int(np.abs(image.astype(int)-rgb).max())})
    write_csv(OUT / f'{mode}_measurements.csv', outputs)
    provenance = {'block': block, 'model': model.weights_id, 'pilot_sha256': digest(OUTPUT / 'pilot.npz'),
                  'script_sha256': digest(Path(__file__)), 'steps': steps, 'lr': lr,
                  'directions': 'skin patch, skin CLS, and a fixed random patch vector', 'random_seed': SEED,
                  'image_domain': '224x224 RGB, after UnivFD center crop', 'samples': [s[0] for s in selected],
                  'mask': 'skin alpha' if mode == 'face' else 'whole image',
                  'pixel_bound': .08 if mode == 'face' else '0..1',
                  'penalty': '2*delta L2 + 4*delta TV' if mode == 'face' else '0.1*image distance to .5 + 0.5*image TV',
                  'batch_reduction': 'mean of 5 signed projections', 'outputs': '8-bit PNG; measured after quantization'}
    (OUT / f'{mode}_run.json').write_text(json.dumps(provenance, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('face', 'noise'))
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    optimize(args, args.mode)


if __name__ == '__main__':
    main()
