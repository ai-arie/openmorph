"""Replacement for the CHAMMI-75 repo's benchmarks/models.py (b84a4ec), installed as the module
`models` before a benchmark script runs (openmorph.eval.step). Same interface: get_model(...) returns
an object with get_model() -> (model, transform), get_patch_info(), to(), __call__(images) -> np array,
feature_file.

Models
  "MorphEm"      released MorphEm (CaicedoLab/MorphEm). Weights from ckpts/ref_morphem/model.safetensors
                 loaded into our ViT (identical parameter names, checked: no missing keys), instead of
                 AutoModel.from_pretrained(trust_remote_code=True), so no downloaded code runs.
                 Transform and forward are copied from the repo's MorphEm class: SaturationNoiseInjector,
                 PerImageNormalize, Resize(224, antialias); per channel the final-norm CLS token
                 (= forward_features()["x_norm_clstoken"]), concatenated over channels, fp32.
  "openmorph"    one of our checkpoints (teacher backbone), same transform and forward as MorphEm.
                 model_path = ckpts/<run>/ckpt_*.pth
  "meta_vitl"    Meta's channel_adaptive_dino_vitl16 (D-028), loaded with the dinov2 repo's own code
                 (venvs/refs/dinov2). Same per-channel CLS-token bag of channels and the same transform
                 as MorphEm, so the only difference is the backbone.

The saturation noise is random (torch global RNG); openmorph.eval.step seeds it (seed 0).
"""
from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import v2

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
DINOV2_REPO = os.path.join(os.path.dirname(ROOT), "venvs", "refs", "dinov2")


class Model(ABC):  # same abstract interface as the repo (IDR0017 imports it)
    @abstractmethod
    def __call__(self, patches): ...
    @abstractmethod
    def to(self, device): ...
    @abstractmethod
    def get_model(self): ...
    @abstractmethod
    def get_patch_info(self): ...


# ---- copied verbatim from the repo's models.py (MIT, CaicedoLab) -------------------------------
class SaturationNoiseInjector(nn.Module):
    def __init__(self, low=200, high=255):
        super().__init__()
        self.low = low
        self.high = high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel = x[0]
        noise = torch.empty_like(channel).uniform_(self.low, self.high)
        mask = (channel == 255).float()
        noise_masked = noise * mask
        channel[channel == 255] = 0
        channel = channel + noise_masked
        x[0] = channel
        return x


class PerImageNormalize(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps
        self.instance_norm = nn.InstanceNorm2d(num_features=1, affine=False, track_running_stats=False, eps=self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, _, _ = x.shape
        if self.instance_norm.num_features != C:
            self.instance_norm = nn.InstanceNorm2d(num_features=C, affine=False, track_running_stats=False, eps=self.eps)
        return self.instance_norm(x)
# -------------------------------------------------------------------------------------------------


class _BagOfChannels(Model):
    feature_file = "pretrained_features.npy"
    patch = 16

    def __init__(self, backbone, device):
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = backbone.to(self.device).eval()
        self.transform = torchvision.transforms.Compose(
            [SaturationNoiseInjector(), PerImageNormalize(), v2.Resize(size=(224, 224), antialias=True)])

    def get_model(self):
        return self.model, self.transform

    def get_patch_info(self):
        return self.patch, self.patch

    def to(self, device):
        self.model = self.model.to(device)
        self.device = device
        return self

    def cls(self, x):
        return self.model(x)

    def __call__(self, images):
        with torch.no_grad():
            images = images.to(self.device)
            feats = [self.cls(images[:, c, :, :].unsqueeze(1).float()).cpu().numpy() for c in range(images.shape[1])]
        return np.concatenate(feats, axis=1)


class MorphEm(_BagOfChannels):
    feature_file = "pretrained_huggingface_morphem_features.npy"

    def __init__(self, device=None, weights=os.path.join(ROOT, "ckpts", "ref_morphem", "model.safetensors")):
        from safetensors.torch import load_file
        from openmorph.models.vit import build_vit
        m = build_vit("vit_small")
        sd = {k: v for k, v in load_file(weights).items() if not k.startswith("head.")}
        m.load_state_dict(sd, strict=True)
        super().__init__(m, device)


class OpenMorph(_BagOfChannels):
    feature_file = "pretrained_openmorph_features.npy"

    def __init__(self, device=None, model_path=None, arch="vit_small"):
        from openmorph.models.vit import build_vit
        part = "teacher"   # D-042: "<ckpt>#student" evaluates the student backbone (diagnostic only)
        # D-064: "<ckpt>#layerN" = CLS token after block N (1-12) with the final LayerNorm (diagnostic only)
        self.layer = None
        if "#layer" in model_path:
            model_path, n = model_path.rsplit("#layer", 1)
            self.layer = int(n)
        if model_path.endswith("#student"):
            model_path, part = model_path[: -len("#student")], "student"
        sd = torch.load(model_path, map_location="cpu", weights_only=False)
        t = {k[len("backbone."):]: v for k, v in sd[part].items() if k.startswith("backbone.")}
        m = build_vit(sd.get("meta", {}).get("config", {}).get("arch", arch))
        m.load_state_dict(t, strict=True)
        super().__init__(m, device)

    def cls(self, x):
        if self.layer is None:
            return self.model(x)
        m = self.model
        B, _, w, h = x.shape
        x = m.patch_embed(x)
        x = torch.cat((m.cls_token.expand(B, -1, -1), x), dim=1)
        x = x + m.interpolate_pos_encoding(x, w, h)
        for blk in m.blocks[: self.layer]:
            x = blk(x)
        return m.norm(x)[:, 0]


class MetaViTL(_BagOfChannels):
    feature_file = "pretrained_meta_vitl_features.npy"

    def __init__(self, device=None, model_path=os.path.join(ROOT, "ckpts", "ref_meta_vitl", "channel_adaptive_dino_vitl16.pth")):
        sys.path.insert(0, DINOV2_REPO)
        from dinov2.hub.cell_dino.backbones import channel_adaptive_dino_vitl16
        m = channel_adaptive_dino_vitl16(pretrained=False)
        sd = torch.load(model_path, map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=True)
        # ViT-L is ~14x the compute of ViT-S: TF32 matmuls (10-bit mantissa inputs, fp32 accumulation),
        # much closer to fp32 than bf16, ~2-3x faster on A100. MorphEm / our ViT-S stay in strict fp32.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        super().__init__(m, device)

    def cls(self, x):
        return self.model.forward_features(x)["x_norm_clstoken"]


class HFExport(_BagOfChannels):
    """D-085: an exported release folder (config.json + model.safetensors + MorphEm's vision_transformer.py) loaded
    exactly as MorphEm's model card does: AutoModel.from_pretrained(folder, trust_remote_code=True), per channel
    forward_features()["x_norm_clstoken"]. Runs MorphEm's Hugging Face code (LayerNorm eps 1e-5, where training and
    our "MorphEm"/"openmorph" wrappers use 1e-6). transformers 4.x comes from venvs/hf_transformers_eval (not part of
    the eval venv). Diagnostic for the release only."""
    feature_file = "pretrained_hf_export_features.npy"

    def __init__(self, device=None, model_path=None):
        sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "venvs", "hf_transformers_eval"))
        from transformers import AutoModel
        m = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        super().__init__(m, device)

    def cls(self, x):
        return self.model.forward_features(x)["x_norm_clstoken"]


def get_model(model_name=None, device=None, model_path=None, model_size="small", model_type="conc"):
    if model_name == "MorphEm":
        return MorphEm(device=device)
    if model_name == "openmorph":
        return OpenMorph(device=device, model_path=model_path)
    if model_name == "hf_export":
        return HFExport(device=device, model_path=model_path)
    if model_name == "meta_vitl":
        return MetaViTL(device=device, **({"model_path": model_path} if model_path else {}))
    raise ValueError(f"model {model_name!r} not available here (MorphEm, openmorph, meta_vitl, hf_export)")
