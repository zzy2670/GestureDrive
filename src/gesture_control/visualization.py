"""Layer 4 Grad-CAM and signed kernel grids for the GestureDrive classifier."""
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from .inference import IMAGE_NORMALIZE


def gradcam(classifier, crop: Image.Image, label: int) -> Image.Image:
    """Overlay the positive contribution to one native logit on a 224px crop."""
    device = next(classifier.parameters()).device
    features = []
    handle = classifier.layer4.register_forward_hook(lambda m, x, y: features.append(y))
    try:
        with torch.enable_grad():
            x = IMAGE_NORMALIZE(TF.to_tensor(crop)).to(device).requires_grad_()
            score = classifier(x[None])[0, label]
            activation = features[0]
            grad, = torch.autograd.grad(score, activation)
            cam = (activation.detach() * grad.mean((2, 3), keepdim=True)).sum(1).relu()
    finally:
        handle.remove()
    cam = torch.nn.functional.interpolate(cam[None], size=crop.size[::-1],
                                          mode="bilinear", align_corners=False)[0, 0]
    a = (cam / cam.max().clamp_min(1e-10)).cpu().numpy()[..., None]
    # Leave zero-response pixels unchanged.
    color = np.stack([np.interp(a[..., 0], [0, .35, .7, 1], channel)
                      for channel in [(35, 0, 255, 255), (65, 205, 178, 35),
                                      (203, 230, 15, 20)]], axis=-1)
    return Image.fromarray((np.asarray(crop) * (1 - .65*a) + color * .65*a).astype("uint8"))


def kernels(layer) -> Image.Image:
    """First 64 output channels. Use RGB at the stem and strongest input plane elsewhere."""
    weights = layer.weight.detach().cpu().numpy()[:64]
    if weights.shape[1] == 3:
        tiles = weights.transpose(0, 2, 3, 1)
    else:
        strongest = np.abs(weights).sum((2, 3)).argmax(1)
        tiles = np.repeat(weights[np.arange(len(weights)), strongest, :, :, None], 3, axis=-1)
    grid = Image.new("RGB", (800, 800), "#101820")
    for i, tile in enumerate(tiles):
        normalized = 127.5 + 127.5 * tile / max(abs(tile).max(), 1e-12)
        patch = Image.fromarray(normalized.astype("uint8")).resize((96, 96), Image.Resampling.NEAREST)
        grid.paste(patch, (100*(i % 8)+2, 100*(i // 8)+2))
    return grid
