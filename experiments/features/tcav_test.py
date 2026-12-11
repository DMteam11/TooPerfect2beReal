"""Measure frozen skin-smoothing CAVs on the formal CNNDetection test split."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.tcav_activations import digest, read_rows
from experiments.features.tcav_compare import DOMAINS
from experiments.features.tcav_final_report import OUTPUT as CAV_DIR
from models.cnndetection import CNNDetection

MANIFEST = Path("data/test_manifest.csv")
WEIGHTS = Path("weights/blur_jpg_prob0.5.pth")
OUTPUT = Path("results/tcav_test")
LAYERS = {"layer1": 256, "layer2": 512, "layer3": 1024}


def frozen_inputs(cav_dir):
    index = json.loads((cav_dir / "cav_index.json").read_text())
    for name, key in (("split.csv", "split_sha256"),
                      ("extraction_inputs.json", "activation_inputs_sha256")):
        if digest(cav_dir / name) != index[key]:
            raise ValueError(f"Frozen CAV input digest mismatch: {name}")
    return index


def test_inputs(manifest, cav_dir, weights):
    frozen = frozen_inputs(cav_dir)
    if digest(manifest) != frozen["formal_manifest_expected_sha256"]:
        raise ValueError("Manifest differs from the frozen formal test manifest")
    samples = load_manifest(manifest, "test", require_generator=True)
    if len(samples) != frozen["formal_manifest_expected_rows"]:
        raise ValueError("Formal test sample count differs from the frozen count")

    extraction = json.loads((cav_dir / "extraction_inputs.json").read_text())
    if digest(weights) != extraction["files"][str(WEIGHTS)]:
        raise ValueError("CNNDetection weights differ from the concept extraction weights")

    rows = read_rows(manifest)
    train = [row for row in read_rows(cav_dir / "split.csv")
             if any(row[f"train_{domain}"] == "True" for domain in DOMAINS)]
    for key in ("sample_id", "identity_key", "pair_id"):
        overlap = ({row[key] for row in train} & {row[key] for row in rows}) - {""}
        if overlap:
            raise ValueError(f"Concept training and formal test overlap by {key}: {sorted(overlap)[:5]}")
    test_hashes = {int(row["phash"], 16) for row in rows}
    training_hashes = {int(row["phash"], 16) for row in train}
    if any((train_hash ^ test_hash).bit_count() <= 4
           for train_hash in training_hashes for test_hash in test_hashes):
        raise ValueError("Concept training and formal test have a pHash near duplicate")
    return samples, rows


def image_batches(samples, model, batch_size, image_digests):
    pending = defaultdict(list)
    for index, sample in enumerate(samples):
        image_digests.update(bytes.fromhex(digest(sample.path)))
        tensor = model.preprocess_tensor(load_rgb_image(sample.path))
        batch = pending[tensor.shape]
        batch.append((index, tensor))
        if len(batch) == batch_size:
            yield zip(*batch)
            batch.clear()
    for batch in pending.values():
        if batch:
            yield zip(*batch)


def extract_gradients(samples, model, batch_size):
    """Save each channel gradient for the unit-L2 spatial lift of a pooled CAV."""
    model.model.requires_grad_(False)
    captured = {}

    def capture(name):
        def hook(_module, _inputs, output):
            if name == "layer1":
                # The head needs a graph only from the first measured activation.
                output = output.detach().requires_grad_(True)
            captured[name] = output
            return output
        return hook

    result = {name: np.empty((len(samples), channels), dtype=np.float32)
              for name, channels in LAYERS.items()}
    logits = np.empty(len(samples), dtype=np.float32)
    image_digests = hashlib.sha256()
    completed = 0
    start = monotonic()
    with ExitStack() as hooks, torch.enable_grad():
        for name in LAYERS:
            handle = getattr(model.model, name).register_forward_hook(capture(name))
            hooks.callback(handle.remove)
        for indices, tensors in image_batches(samples, model, batch_size, image_digests):
            batch_logits = model.forward_logits(torch.cat(tensors))
            activations = tuple(captured[name] for name in LAYERS)
            gradients = torch.autograd.grad(batch_logits.sum(), activations)
            for name, gradient in zip(LAYERS, gradients):
                height, width = gradient.shape[-2:]
                reduced = gradient.sum(dim=(-2, -1)) / math.sqrt(height * width)
                result[name][list(indices)] = reduced.cpu().numpy()
            logits[list(indices)] = batch_logits.detach().cpu().numpy()
            captured.clear()
            completed += len(indices)
            if completed == len(samples) or completed % (20 * batch_size) == 0:
                print(f"Test gradients {completed}/{len(samples)} ({monotonic() - start:.1f}s)", flush=True)
    if any(not np.isfinite(array).all() for array in (*result.values(), logits)):
        raise ValueError("Non-finite test logits or gradients")
    return result, logits, image_digests.hexdigest()


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def collect(args, samples):
    model = CNNDetection(weights_path=args.weights, device=args.device)
    gradients, logits, image_digest = extract_gradients(samples, model, args.batch_size)
    provenance = {
        "split": "test",
        "manifest_sha256": digest(args.manifest),
        "ordered_image_digest_sha256": image_digest,
        "weights_id": model.weights_id,
        "target": "fake logit",
        "lift": "uniform spatial broadcast of unit channel CAV divided by sqrt(H*W)",
        "torch": str(torch.__version__),
        "device": str(model.device),
        "threads": torch.get_num_threads(),
        "batch_size": args.batch_size,
    }
    save_npz(args.output / "gradients.npz", sample_ids=np.array([s.sample_id for s in samples]),
             fake_logit=logits, provenance=json.dumps(provenance), **gradients)
    print(f"Saved gradients for {len(samples)} test samples to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gradients", "score", "all"), nargs="?", default="all")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--cav-dir", type=Path, default=CAV_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("--threads and --batch-size must be positive")
    torch.set_num_threads(args.threads)
    samples, rows = test_inputs(args.manifest, args.cav_dir, args.weights)
    if args.stage in ("gradients", "all"):
        collect(args, samples)
    if args.stage == "all":
        from experiments.features.tcav_test_controls import (
            PERMUTATIONS, SEED, control_inputs, fit_background, fit_null,
        )

        args.permutations, args.seed = PERMUTATIONS, SEED
        for method in ("frequency", "bilateral"):
            control_rows, skin, mask_sizes, extraction, provenance = control_inputs(args, method)
            fit_null(args, control_rows, skin, provenance)
            fit_background(args, control_rows, skin, mask_sizes, extraction, provenance)
    if args.stage in ("score", "all"):
        from experiments.features.tcav_test_report import score

        score(args, samples, rows)


if __name__ == "__main__":
    main()
