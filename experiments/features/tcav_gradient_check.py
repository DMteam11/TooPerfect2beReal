"""Check uniform spatial CAV lifting against finite differences on pilot holdouts."""
import json
import math

import numpy as np
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.tcav_activations import MANIFEST, WEIGHTS, read_rows
from experiments.features.tcav_final_report import OUTPUT
from models.cnndetection import CNNDetection


def main():
    torch.set_num_threads(2)
    model = CNNDetection(weights_path=WEIGHTS, device="cpu")
    rows = [r for r in read_rows(OUTPUT / "split.csv") if r["split"] == "heldout" and r["eligible"] == "True"]
    picked = [next(r for r in rows if r["label"] == label) for label in ("0", "1")]
    samples = {sample.sample_id: sample for sample in load_manifest(MANIFEST, "pilot")}
    results = []
    for row in picked:
        sample = samples[row["sample_id"]]
        tensor = model.preprocess_tensor(load_rgb_image(sample.path))
        for layer in ("layer1", "layer2", "layer3"):
            cav = np.load(OUTPUT / f"{layer}_mixed_frequency_cav.npz")["cav"]
            captured = {}

            def capture(_module, _inputs, output):
                captured["map"] = output

            module = getattr(model.model, layer)
            handle = module.register_forward_hook(capture)
            logit = model.forward_logits(tensor)
            activation = captured["map"]
            gradient = torch.autograd.grad(logit.sum(), activation)[0]
            direction = torch.tensor(cav)[None, :, None, None] / math.sqrt(activation.shape[-2] * activation.shape[-1])
            derivative = float((gradient * direction).sum())
            handle.remove()
            record = {"sample_id": sample.sample_id, "label": sample.label, "layer": layer,
                      "analytical": derivative, "central_differences": []}
            for epsilon in (.01, .003):
                outputs = []
                for sign in (-1, 1):
                    def perturb(_module, _inputs, output):
                        return output + sign * epsilon * direction
                    handle = module.register_forward_hook(perturb)
                    with torch.inference_mode():
                        outputs.append(float(model.forward_logits(tensor).item()))
                    handle.remove()
                estimate = (outputs[1] - outputs[0]) / (2 * epsilon)
                record["central_differences"].append({"epsilon": epsilon, "estimate": estimate,
                                                       "absolute_error": abs(estimate - derivative)})
            record["passed"] = min(item["absolute_error"] for item in record["central_differences"]) <= .001 + .03 * abs(derivative)
            results.append(record)
    path = OUTPUT / "gradient_check.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    if not all(record["passed"] for record in results):
        raise ValueError("Finite difference validation failed")


if __name__ == "__main__":
    main()
