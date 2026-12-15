"""LIME on the common center of the image, with a signed coefficient per superpixel."""

import math

import numpy as np


def explain_lime(model, image, *, samples, segments, seed, batch_size):
    import torch
    from lime.lime_image import LimeImageExplainer
    from skimage.segmentation import slic

    height, width = image.shape[:2]
    crop_h, crop_w = min(224, height), min(224, width)
    top, left = int(round((height - crop_h) / 2)), int(round((width - crop_w) / 2))
    bottom, right = top + crop_h, left + crop_w
    crop = image[top:bottom, left:right].copy()
    prediction_range = [1.0, 0.0]
    original_score = model.score_fake(image)
    original_logit = None

    def predict(patches):
        nonlocal original_logit
        tensors = []
        for patch in patches:
            frame = image.copy()
            frame[top:bottom, left:right] = patch
            tensors.append(model.preprocess_tensor(frame))
        with torch.no_grad():
            logits = model.forward_logits(torch.cat(tensors))
            probabilities = logits.sigmoid().cpu().numpy().astype(np.float64)
        if original_logit is None:
            # LIME sends the intact input as the first row.
            original_logit = float(logits[0])
            if not math.isclose(float(probabilities[0]), original_score,
                                rel_tol=2e-4, abs_tol=2e-5):
                raise ValueError("LIME batch probability does not match score_fake")
        prediction_range[0] = min(prediction_range[0], float(probabilities.min()))
        prediction_range[1] = max(prediction_range[1], float(probabilities.max()))
        return np.column_stack((1 - probabilities, probabilities))

    explainer = LimeImageExplainer(random_state=seed, feature_selection="none")
    explanation = explainer.explain_instance(
        crop, predict, labels=(1,), top_labels=None, num_samples=samples,
        batch_size=batch_size, random_seed=seed,
        segmentation_fn=lambda rgb: slic(rgb, n_segments=segments, compactness=10,
                                         start_label=0, channel_axis=-1),
    )
    weights = dict(explanation.local_exp[1])
    raw = np.zeros((height, width), dtype=np.float32)
    segments_map = np.full((height, width), -1, dtype=np.int32)
    segments_map[top:bottom, left:right] = explanation.segments
    for region, weight in weights.items():
        raw[segments_map == region] = weight
    metrics = {
        "fake_logit": original_logit, "score_fake": original_score,
        "surrogate_r2": float(explanation.score),
        "surrogate_local_score": float(np.asarray(explanation.local_pred).reshape(-1)[0]),
        "observed_score_min": prediction_range[0], "observed_score_max": prediction_range[1],
        "superpixel_count": len(weights), "input_left": left, "input_top": top,
        "input_right": right, "input_bottom": bottom,
    }
    if not np.isfinite(raw).all() or not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("LIME produced non-finite output")
    return raw, segments_map, weights, metrics
