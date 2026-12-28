"""Signed input attribution for a fake logit."""

import numpy as np
from PIL import Image, ImageFilter


BASELINE_PIXELS = {"black": 0, "gray": 128}
BLUR_RADIUS = 12
CROP_SIZE = 224


def baseline_image(image, baseline):
    if baseline == "blur":
        blurred = Image.fromarray(image).filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
        return np.array(blurred)
    return np.full_like(image, BASELINE_PIXELS[baseline])


def integrated_gradients(model, image, *, baseline, steps, batch_size):
    """Integrate gradients along the straight path in preprocessed input space."""
    import torch

    nodes, coefficients = np.polynomial.legendre.leggauss(steps)
    inputs = model.preprocess_tensor(image).detach()
    reference = model.preprocess_tensor(baseline_image(image, baseline)).detach()
    displacement = inputs - reference
    alphas = inputs.new_tensor((nodes + 1) / 2)
    weights = inputs.new_tensor(coefficients / 2)
    average_gradient = torch.zeros_like(inputs)
    with torch.no_grad():
        input_logit = model.forward_logits(inputs)[0]
        baseline_logit = model.forward_logits(reference)[0]
    with torch.enable_grad():
        for start in range(0, steps, batch_size):
            end = start + batch_size
            points = (reference + alphas[start:end, None, None, None] * displacement)
            points.requires_grad_()
            logits = model.forward_logits(points)
            gradients, = torch.autograd.grad(logits.sum(), points)
            average_gradient += (
                gradients * weights[start:end, None, None, None]
            ).sum(dim=0, keepdim=True)

    attribution = (displacement * average_gradient)[0]
    if not torch.isfinite(attribution).all().item():
        raise ValueError("Integrated Gradients produced non-finite attribution")
    logit_delta = float(input_logit - baseline_logit)
    attributed_delta = float(attribution.sum(dtype=torch.float64))
    if not np.isfinite([float(input_logit), float(baseline_logit), logit_delta]).all():
        raise ValueError("Integrated Gradients needs finite endpoint logits")
    return attribution.detach(), {
        "fake_logit": float(input_logit),
        "score_fake": float(input_logit.sigmoid()),
        "baseline_logit": float(baseline_logit),
        "logit_delta": logit_delta,
        "attribution_sum": attributed_delta,
        "completeness_residual": attributed_delta - logit_delta,
    }


def project_attribution(model_name, attribution, image_shape):
    """Map the signed channel sum to the original RGB frame for display and ROI."""
    import torch
    from torch.nn.functional import interpolate

    height, width = image_shape[:2]
    signed = attribution.sum(dim=0)
    if model_name != "univfd":
        result = interpolate(
            signed[None, None], size=(height, width), mode="bilinear", align_corners=False
        )[0, 0]
        return result.cpu().numpy(), (0, 0, width, height)

    if signed.shape != (CROP_SIZE, CROP_SIZE):
        raise ValueError("UnivFD IG expects a 224 × 224 model input")
    # Match torchvision CenterCrop's rounding and left/top padding for small inputs.
    top = int(round((height - CROP_SIZE) / 2)) if height >= CROP_SIZE else -((CROP_SIZE - height) // 2)
    left = int(round((width - CROP_SIZE) / 2)) if width >= CROP_SIZE else -((CROP_SIZE - width) // 2)
    y0, y1 = max(0, top), min(height, top + CROP_SIZE)
    x0, x1 = max(0, left), min(width, left + CROP_SIZE)
    result = torch.zeros((height, width), dtype=signed.dtype, device=signed.device)
    result[y0:y1, x0:x1] = signed[y0-top:y1-top, x0-left:x1-left]
    return result.cpu().numpy(), (x0, y0, x1, y1)
