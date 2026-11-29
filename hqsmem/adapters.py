import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel


class DinoV2AppearanceEncoder:
    def __init__(self, device, model_name="facebook/dinov2-small",
                 longest_edge=518, patch_size=14):
        self.device = torch.device(device)
        self.longest_edge = int(longest_edge)
        self.patch_size = int(patch_size)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device
        ).view(1, 3, 1, 1)
        self.feature_map = None

    @torch.inference_mode()
    def encode(self, image):
        image = torch.as_tensor(
            np.asarray(image).copy(), device=self.device
        ).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        height, width = image.shape[-2:]
        scale = self.longest_edge / max(height, width)
        resized_height = max(1, round(height * scale))
        resized_width = max(1, round(width * scale))
        image = F.interpolate(
            image,
            size=(resized_height, resized_width),
            mode="bicubic",
            align_corners=False,
        )
        pad_height = (-resized_height) % self.patch_size
        pad_width = (-resized_width) % self.patch_size
        image = F.pad(image, (0, pad_width, 0, pad_height))
        image = (image - self.mean) / self.std
        patch_tokens = self.model(pixel_values=image).last_hidden_state[:, 1:, :]
        grid_height = image.shape[-2] // self.patch_size
        grid_width = image.shape[-1] // self.patch_size
        self.feature_map = patch_tokens[0].reshape(
            grid_height, grid_width, -1
        ).permute(2, 0, 1)
        self.original_size = (height, width)
        return self.feature_map

    @torch.inference_mode()
    def pool(self, mask):
        if self.feature_map is None:
            raise RuntimeError("encode() must be called before pooling descriptors")
        mask = torch.as_tensor(
            np.asarray(mask, dtype=np.float32),
            device="cpu",
        )[None, None]
        weights = F.interpolate(
            mask,
            size=self.feature_map.shape[-2:],
            mode="area",
        )[0, 0].to(self.device)
        if not torch.any(weights > 0):
            return None
        descriptor = (
            self.feature_map * weights.unsqueeze(0)
        ).sum(dim=(1, 2)) / weights.sum()
        norm = torch.linalg.vector_norm(descriptor)
        if not torch.isfinite(norm) or norm.item() == 0:
            return None
        return (descriptor / norm).detach().cpu().numpy()

    def pool_candidates(self, candidates):
        return [self.pool(candidate) for candidate in candidates]


class HQSamSegmenter:
    def __init__(self, checkpoint, device, model_type="vit_tiny", sam_hq_path=None):
        sam_hq_path = sam_hq_path or os.environ.get("HQSMEM_SAM_HQ_PATH")
        if not sam_hq_path:
            raise RuntimeError(
                "Set HQSMEM_SAM_HQ_PATH to the official sam-hq source directory"
            )
        sys.path.insert(0, sam_hq_path)
        from segment_anything import SamPredictor, sam_model_registry

        self.device = torch.device(device)
        self.model = sam_model_registry[model_type](checkpoint=checkpoint)
        self.model.to(device=self.device).eval()
        self.predictor = SamPredictor(self.model)
        self.image_shape = None

    def set_image(self, image):
        self.predictor.set_image(np.asarray(image))
        self.image_shape = image.shape[:2]

    @torch.inference_mode()
    def predict_candidates(self, coarse_mask, box):
        if self.image_shape is None:
            raise RuntimeError("set_image() must be called before candidate prediction")
        masks, scores, logits = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            box=np.asarray(box, dtype=np.float32),
            mask_input=None,
            multimask_output=True,
        )
        return [np.asarray(mask, dtype=bool) for mask in masks]
