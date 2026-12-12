from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize


class ClipReID:
    """Inference with the official CLIP-ReID ViT-B/16, stride-16 pedestrian weights."""

    def __init__(self, weights: Path, device: str, batch_size: int = 16):
        from open_clip.transformer import QuickGELU, VisionTransformer
        from ultralytics.utils.torch_utils import select_device

        self.device = select_device(device, verbose=False)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if batch_size < 1:
            raise ValueError("ReID batch size must be positive")
        self.batch_size = batch_size

        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        state = {}
        for name, value in checkpoint.get("state_dict", checkpoint).items():
            name = name.removeprefix("module.")
            if name.startswith("image_encoder."):
                state[name.removeprefix("image_encoder.")] = value
        if not state:
            raise ValueError(f"{weights}: expected CLIP-ReID image_encoder weights")
        visual = VisionTransformer(image_size=(256, 128), patch_size=16, width=768,
                                   layers=12, heads=12, mlp_ratio=4, output_dim=512,
                                   act_layer=QuickGELU)
        visual.load_state_dict(state, strict=True)
        self.visual = visual.eval().to(device=self.device, dtype=self.dtype)
        # The authors' 'before' descriptor concatenates CLS and its projection.
        self.projection = self.visual.proj.detach()
        self.visual.proj = None

    @torch.inference_mode()
    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        features = np.zeros((len(boxes), 1280), dtype=np.float32)
        valid = []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
                continue
            left, top = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
            right, bottom = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
            if right > left and bottom > top:
                valid.append((i, left, top, right, bottom))

        for start in range(0, len(valid), self.batch_size):
            chunk = valid[start:start + self.batch_size]
            crops = []
            for _, left, top, right, bottom in chunk:
                # Convert directly into contiguous RGB storage before Pillow resizes the crop.
                rgb = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2RGB)
                crop = Image.fromarray(rgb).resize((128, 256), Image.Resampling.BILINEAR)
                crops.append(np.asarray(crop))
            batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
            batch = batch.to(device=self.device, dtype=self.dtype).div_(127.5).sub_(1)
            cls = self.visual(batch)
            descriptor = torch.cat((cls, cls @ self.projection), dim=1).float()
            features[[item[0] for item in chunk]] = normalize(descriptor, dim=1).cpu().numpy()
        return features
