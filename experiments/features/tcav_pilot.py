"""Pilot paired skin-smoothing CAVs for CNNDetection layer3.

Run from the project root: PYTHONPATH=. python -m experiments.features.tcav_pilot
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2gray
import torch
import torch.nn.functional as F

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.skin import compute_skin_roi, measure_skin
from experiments.occlusion.roi import CONFIG_PATH, load_config
from models.cnndetection import CNNDetection

OUTPUT = Path('results/tcav_layer3_pilot')
MANIFEST = Path('data/pilot_manifest.csv')
WEIGHTS = Path('weights/blur_jpg_prob0.5.pth')
EXCLUSION_AUDIT = Path('data_prep/audit/140k_overlap_v2/decisions.csv')
METHODS = ('bilateral', 'frequency')
STRENGTHS = ('original', 'light', 'medium', 'strong')
SEED = 42
EPOCHS = 800
L2 = 0.01


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_fingerprint(samples):
    files = [MANIFEST, WEIGHTS, CONFIG_PATH, EXCLUSION_AUDIT, Path(__file__),
             Path('experiments/features/face_skin.py'),
             Path('experiments/features/skin.py'),
             Path('experiments/occlusion/roi.py')]
    return {
        'files': {str(path): sha256(path) for path in files},
        'images': {sample.sample_id: sha256(sample.path) for sample in samples},
        'torch_version': torch.__version__,
        'opencv_version': cv2.__version__,
    }


def extract():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = OUTPUT / 'activations'
    cache.mkdir(exist_ok=True)
    pilot_samples = load_manifest(MANIFEST, 'pilot')
    with EXCLUSION_AUDIT.open(newline='', encoding='utf-8-sig') as stream:
        excluded = [row for row in csv.DictReader(stream) if row['primary_keep'] == '0']
    excluded_ids = {row['sample_id'] for row in excluded}
    excluded_paths = {(MANIFEST.parent / row['path']).resolve() for row in excluded}
    overlap = [sample.sample_id for sample in pilot_samples
               if sample.sample_id in excluded_ids or sample.path in excluded_paths]
    if overlap:
        raise ValueError(f'Pilot manifest contains excluded test samples: {overlap}')
    samples = [sample for sample in pilot_samples if sample.label == 0]
    fingerprint = cache_fingerprint(samples)
    fingerprint_path = OUTPUT / 'cache_fingerprint.json'
    if fingerprint_path.exists():
        if json.loads(fingerprint_path.read_text()) != fingerprint:
            raise ValueError('Activation cache inputs changed; use a fresh output directory')
    elif any(cache.glob('*.npz')):
        raise ValueError('Activation cache has no fingerprint; use a fresh output directory')
    else:
        fingerprint_path.write_text(json.dumps(fingerprint, indent=2) + '\n')
    with MANIFEST.open(newline='', encoding='utf-8-sig') as stream:
        rows = {r['sample_id']: r for r in csv.DictReader(stream)}
    identity_keys = [rows[s.sample_id]['identity_key'] for s in samples]
    if not all(identity_keys) or len(set(identity_keys)) != len(identity_keys):
        raise ValueError('Pilot identities missing or duplicated; group splitting needs updating')
    model = CNNDetection(weights_path=WEIGHTS, device='cpu')
    captured = {}
    def hook(_module, _inputs, output):
        captured['layer3'] = output.mean(dim=(-2, -1)).detach().cpu().numpy()[0]
    handle = model.model.layer3.register_forward_hook(hook)
    segmenter = FaceSkinSegmenter()
    config = load_config(CONFIG_PATH)
    def activation(image):
        with torch.no_grad():
            model.forward_logits(model.preprocess_tensor(image))
        return captured['layer3'].copy()
    failures_path = OUTPUT / 'extraction_failures.json'
    failures = json.loads(failures_path.read_text()) if failures_path.exists() else []
    failed_ids = {item['sample_id'] for item in failures}
    for index, sample in enumerate(samples, 1):
        target = cache / (sample.sample_id + '.npz')
        if target.exists() or sample.sample_id in failed_ids:
            continue
        rgb = load_rgb_image(sample.path)
        roi = compute_skin_roi(rgb, sample.sample_id, config)
        if roi.roi_failed:
            failures.append({'sample_id': sample.sample_id, 'reason': roi.failure_reason})
            failures_path.write_text(json.dumps(failures, indent=2))
            continue
        skin = segmenter.visible_skin(rgb)
        metrics, forehead = measure_skin(rgb, roi, skin)
        if metrics['forehead_laplacian_variance'] is None:
            failures.append({'sample_id': sample.sample_id, 'reason': 'insufficient_forehead'})
            failures_path.write_text(json.dumps(failures, indent=2))
            continue
        mask = (roi.masks['cheeks'] & skin) | forehead
        alpha = np.clip((distance_transform_edt(mask) - 1) / 6, 0, 1)
        if np.count_nonzero(alpha > .9) < 300:
            failures.append({'sample_id': sample.sample_id, 'reason': 'insufficient_skin'})
            failures_path.write_text(json.dumps(failures, indent=2))
            continue
        lum = rgb2gray(rgb).astype(np.float32)
        deltas = {
            'bilateral': (cv2.bilateralFilter(lum, 13, .045, 3) - lum,
                          cv2.bilateralFilter(lum, 17, .09, 5) - lum),
            'frequency': (-(gaussian_filter(lum, .5) - gaussian_filter(lum, 2.5)),
                          -(gaussian_filter(lum, .5) - gaussian_filter(lum, 3.5))),
        }
        values = {'original': activation(rgb), 'mask_pixels': int(mask.sum())}
        for method, (previous, strong) in deltas.items():
            for name, delta, amount in [('light', previous, .35), ('medium', previous, .65), ('strong', strong, 1.0)]:
                edited = np.clip(np.rint(rgb + (255 * amount * alpha * delta)[..., None]), 0, 255).astype(np.uint8)
                if not np.array_equal(rgb[~mask], edited[~mask]):
                    raise ValueError('pixels outside mask changed')
                values[f'{method}_{name}'] = activation(edited)
        np.savez_compressed(target, **values)
        print(f'extracted {index}/{len(samples)} {sample.sample_id}', flush=True)
    handle.remove()
    failures_path.write_text(json.dumps(failures, indent=2))
    return samples, rows


def fit(data, train_indices, seed, progress=False):
    original = data[train_indices, 0]
    strong = data[train_indices, 3]
    x = np.concatenate([original, strong])
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.maximum(scale, 1e-4)
    x = torch.tensor((x-center)/scale, dtype=torch.float32)
    y = torch.cat((torch.zeros(len(original)), torch.ones(len(strong))))
    torch.manual_seed(seed)
    w = torch.nn.Parameter(torch.zeros(x.shape[1]))
    b = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([w, b], lr=.01)
    history = []
    for epoch in range(EPOCHS + 1):
        optimizer.zero_grad()
        bce = F.binary_cross_entropy_with_logits(x @ w + b, y)
        penalty = .5 * L2 * w.square().sum()
        loss = bce + penalty
        if epoch % 10 == 0:
            history.append((epoch, float(bce.detach()), float(loss.detach())))
        if epoch < EPOCHS:
            loss.backward()
            optimizer.step()
    raw_w = w.detach().numpy() / scale
    raw_b = float(b.detach()) - float(np.dot(raw_w, center))
    cav = raw_w / np.linalg.norm(raw_w)
    if progress:
        print('fit complete, final bce', history[-1][1], flush=True)
    return cav, raw_w, raw_b, history


def graph(histories, name, output):
    W,H=900,560
    canvas=Image.new('RGB',(W,H),'white')
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.load_default(size=16)
    title=ImageFont.load_default(size=21)
    draw.text((25,15),name,fill='black',font=title)
    left,top,right,bottom=75,65,870,490
    draw.line((left,top,left,bottom,right,bottom),fill='black',width=2)
    max_y=max(p[2] for hist in histories.values() for p in hist)*1.05
    for i in range(6):
        y=bottom-(bottom-top)*i/5
        draw.line((left,y,right,y),fill='#dddddd')
        draw.text((8,y-8),f'{max_y*i/5:.2f}',fill='black',font=font)
    for i in range(5):
        x=left+(right-left)*i/4
        draw.text((x-12,bottom+8),str(EPOCHS*i//4),fill='black',font=font)
    colors={'bilateral':'#1469b8','frequency':'#d55828'}
    for method,hist in histories.items():
        points=[(left+(right-left)*e/EPOCHS,bottom-(bottom-top)*bce/max_y) for e,bce,_ in hist]
        draw.line(points, fill=colors[method],width=3)
    draw.text((left,520),'epoch  |  cross-entropy (training)',fill='black',font=font)
    draw.text((530,520),'bilateral',fill=colors['bilateral'],font=font)
    draw.text((690,520),'frequency',fill=colors['frequency'],font=font)
    canvas.save(output)


def analyze(samples, rows):
    eligible = [s for s in samples if (OUTPUT/'activations'/f'{s.sample_id}.npz').exists()]
    # Keep exact and near-duplicate pHashes in the same split (Hamming distance <= 4).
    groups = list(range(len(eligible)))
    def root(i):
        while groups[i] != i:
            i = groups[i]
        return i
    for i, s in enumerate(eligible):
        for j in range(i):
            if (int(rows[s.sample_id]['phash'],16) ^ int(rows[eligible[j].sample_id]['phash'],16)).bit_count() <= 4:
                groups[root(i)] = root(j)
    clustered = {}
    for i in range(len(eligible)):
        clustered.setdefault(root(i), []).append(i)
    rng=np.random.default_rng(SEED)
    group_list=list(clustered.values())
    rng.shuffle(group_list)
    holdout=[]
    for group in group_list:
        if len(holdout) < round(.2*len(eligible)):
            holdout.extend(group)
    holdout=np.array(sorted(holdout),dtype=int)
    train=np.array(sorted(set(range(len(eligible)))-set(holdout)),dtype=int)
    split_rows=[]
    for i,s in enumerate(eligible):
        split_rows.append({'sample_id':s.sample_id,'source':s.source,'identity_key':rows[s.sample_id]['identity_key'],'phash':rows[s.sample_id]['phash'],'split':'heldout' if i in set(holdout) else 'train'})
    with (OUTPUT/'split.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(split_rows[0]));writer.writeheader();writer.writerows(split_rows)
    histories={}
    report={'seed':SEED,'layer':'layer3 spatial mean (1024 dimensions)','train_pairs':len(train),'heldout_pairs':len(holdout),'total_pilot_real':len(samples),'eligible':len(eligible),'near_duplicate_threshold_bits':4,'near_duplicate_groups':sum(len(g)>1 for g in clustered.values()),'source_counts':{split:{source:sum(x['split']==split and x['source']==source for x in split_rows) for source in sorted({s.source for s in eligible})} for split in ('train','heldout')},'methods':{}}
    all_projections=[]
    for method in METHODS:
        data=[]
        for s in eligible:
            with np.load(OUTPUT/'activations'/f'{s.sample_id}.npz') as z:
                data.append(np.stack([z['original'],z[f'{method}_light'],z[f'{method}_medium'],z[f'{method}_strong']]))
        data=np.stack(data)
        cav,w,b,history=fit(data,train,SEED,True)
        histories[method]=history
        np.savez(OUTPUT/f'{method}_cav.npz',cav=cav,lr_weights=w,lr_intercept=b)
        values=data[holdout] @ cav
        changes=values-values[:,[0]]
        logits=data[holdout][:,[0,3],:] @ w+b
        truth=np.tile(np.array([0,1]),(len(holdout),1))
        accuracy=float(np.mean((logits>=0)==truth))
        boot=[]
        for n in range(12):
            indices=rng.choice(train,size=len(train),replace=True)
            v,_,_,_=fit(data,indices,SEED+n+1)
            boot.append(float(v @ cav))
        result={'heldout_strong_accuracy':accuracy,'heldout_strong_pair_rank_fraction':float(np.mean(changes[:,3]>0)),'heldout_positive_fractions':{name:float(np.mean(changes[:,i]>0)) for i,name in enumerate(STRENGTHS[1:],1)},'heldout_median_projection_change':{name:float(np.median(changes[:,i])) for i,name in enumerate(STRENGTHS[1:],1)},'heldout_monotonic_fraction':float(np.mean((np.diff(values,axis=1)>0).all(axis=1))),'bootstrap_cav_cosines':boot,'bootstrap_cosine_median':float(np.median(boot)),'train_bce_final':history[-1][1]}
        report['methods'][method]=result
        for row_index,sample_index in enumerate(holdout):
            all_projections.append({'method':method,'sample_id':eligible[sample_index].sample_id,'source':eligible[sample_index].source,**{f'{name}_delta':float(changes[row_index,k]) for k,name in enumerate(STRENGTHS)}})
    with (OUTPUT/'heldout_projections.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_projections[0]));writer.writeheader();writer.writerows(all_projections)
    with (OUTPUT/'training_loss.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['method','epoch','bce','regularized_loss'])
        for method,hist in histories.items():
            for epoch,bce,loss in hist:writer.writerow([method,epoch,bce,loss])
    graph(histories,'Layer3 logistic regression - training loss',OUTPUT/'training_loss.png')
    report['manifest_sha256']=sha256(MANIFEST)
    report['weights_sha256']=sha256(WEIGHTS)
    report['training']={'epochs':EPOCHS,'optimizer':'Adam','learning_rate':.01,'l2':L2,'scaling':'per-feature train mean/std with std floor 1e-4','bootstrap_runs':12,'training_groups':'original vs strong from same identities'}
    (OUTPUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


def main():
    torch.set_num_threads(2)
    samples,rows=extract()
    analyze(samples,rows)


if __name__ == '__main__':
    main()
