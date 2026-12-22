"""Production Inference Engine for AIML-FIS.

Loads a real trained PyTorch checkpoint (auto GPU/CPU), runs optional multi-scale
test-time augmentation (TTA), computes pixel probability map, tri-map, refined
binary mask, bounding boxes, multi-task authenticity & manipulation-type scores,
energy-based out-of-distribution (OOD) / uncertainty flags, dedicated forensic
signal diagnostics (ELA, double-JPEG, FFT, SRM, noise, DCT, CFA), and
Explainable AI attributions (Grad-CAM, Grad-CAM++, Transformer Attention).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import ExifTags, Image

from ml.datasets.dataset import preprocess_image_tensor
from ml.explainability.xai import compute_gradcam_pp, extract_attention_map, render_xai_overlay
from ml.forensics.features import extract_forensic_bundle
from ml.inference.postprocess import (
    assess_whole_image_warning,
    build_trimap_and_mask,
    compute_confidence_map,
    refine_probability_map,
    render_heatmap_rgb,
    render_overlay_rgb,
    render_trimap_rgb,
)
from ml.models.hybrid_model import MANIPULATION_CLASSES, create_model


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_exif_summary(pil_img: Image.Image) -> Dict[str, str]:
    info: Dict[str, str] = {}
    try:
        exif = pil_img.getexif()
        if not exif:
            return {"status": "No EXIF metadata present (common after web/social-media export)"}
        for tag_id, val in exif.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag in {"Make", "Model", "Software", "DateTime", "DateTimeOriginal", "Orientation", "ExifImageWidth", "ExifImageHeight"}:
                info[tag] = str(val)[:120]
    except Exception:
        return {"status": "EXIF unreadable"}
    return info or {"status": "No standard camera EXIF tags found"}


@dataclass
class InferenceOutput:
    model_arch: str
    model_backbone: str
    model_version: str
    device: str
    inference_ms: float
    original_rgb: np.ndarray
    prob_map: np.ndarray
    binary_mask: np.ndarray
    trimap: np.ndarray
    confidence_map: np.ndarray
    heatmap_rgb: np.ndarray
    overlay_rgb: np.ndarray
    trimap_rgb: np.ndarray
    ela_rgb: np.ndarray
    fft_rgb: np.ndarray
    srm_rgb: np.ndarray
    noise_rgb: np.ndarray
    dct_rgb: np.ndarray
    cfa_rgb: np.ndarray
    gradcam_overlay_rgb: np.ndarray
    gradcam_pp_map: np.ndarray
    attention_map: Optional[np.ndarray]
    regions: List[Dict]
    metadata: Dict
    authenticity_label: str
    authenticity_confidence: float
    manipulation_type: str
    type_confidence: float
    type_probabilities: Dict[str, float]
    ood_flag: bool
    ood_energy_score: float
    manipulated_percent: float
    uncertain_percent: float
    authentic_percent: float
    threshold_used: float
    whole_image_warning: bool
    forensic_stats: Dict[str, float]
    exif_summary: Dict[str, str]


class ForensicInferenceEngine:
    """Thread-safe lazy loader & runner for real AIML-FIS PyTorch checkpoints."""

    def __init__(self, checkpoint_path: str | Path, device: Optional[str] = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: Optional[torch.nn.Module] = None
        self.arch: str = ""
        self.backbone: str = ""
        self.img_size: int = 256
        self.optimal_threshold: float = 0.5
        self.version: str = "unloaded"
        self.ckpt_sha256: str = ""
        self.load()

    def load(self) -> None:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {self.checkpoint_path}. "
                "Run training first (python -m ml.training.experiments) — mock predictions are disabled."
            )
        raw_bytes = self.checkpoint_path.read_bytes()
        self.ckpt_sha256 = hashlib.sha256(raw_bytes).hexdigest()[:16]
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.arch = str(ckpt.get("arch", "aimlfis_hybrid"))
        self.backbone = str(ckpt.get("backbone", "resnet18"))
        self.img_size = int(ckpt.get("img_size", 256))
        self.optimal_threshold = float(ckpt.get("optimal_threshold", 0.5))
        ep = ckpt.get("epoch", 0)
        self.version = f"{self.arch}-{self.backbone}-ep{ep}-{self.ckpt_sha256[:8]}"

        self.model = create_model(self.arch, backbone_name=self.backbone, pretrained=False, img_size=self.img_size)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def _forward_tta(self, rgb: np.ndarray, use_tta: bool = True) -> Tuple[np.ndarray, Dict[str, torch.Tensor]]:
        assert self.model is not None
        h, w = rgb.shape[:2]
        t_orig = preprocess_image_tensor(rgb, img_size=self.img_size).unsqueeze(0).to(self.device)
        out_orig = self.model(t_orig, capture_attn=True) if self.arch.startswith("aimlfis") or self.arch == "hybrid" else self.model(t_orig)
        prob_acc = torch.sigmoid(out_orig["mask_logits"])
        count = 1.0

        if use_tta:
            # Horizontal flip TTA
            rgb_hf = np.fliplr(rgb).copy()
            t_hf = preprocess_image_tensor(rgb_hf, img_size=self.img_size).unsqueeze(0).to(self.device)
            p_hf = torch.sigmoid(self.model(t_hf)["mask_logits"])
            prob_acc = prob_acc + torch.flip(p_hf, dims=[3])
            count += 1.0

            # Subtle multi-scale TTA (resize factor 1.125 -> nearest valid multiple)
            ms_size = max(128, int(round(self.img_size * 1.125 / 32.0)) * 32)
            # Only apply multi-scale to convolutional/hybrid architectures (fixed-window Swin/ViT stay native)
            if not self.backbone.startswith(("swin", "vit")):
                t_ms = preprocess_image_tensor(rgb, img_size=ms_size).unsqueeze(0).to(self.device)
                p_ms = torch.sigmoid(self.model(t_ms)["mask_logits"])
                p_ms = F.interpolate(p_ms, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
                prob_acc = prob_acc + p_ms
                count += 1.0

        avg_prob = (prob_acc / count)[0, 0].cpu().numpy()
        full_prob = cv2.resize(avg_prob, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.clip(full_prob, 0.0, 1.0), out_orig

    def _colorize(self, arr: np.ndarray, size: Tuple[int, int], cmap: int) -> np.ndarray:
        h, w = size
        u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        rs = cv2.resize(u8, (w, h), interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(cv2.applyColorMap(rs, cmap), cv2.COLOR_BGR2RGB)

    def analyze(
        self,
        pil_img: Image.Image,
        threshold: Optional[float] = None,
        use_tta: bool = True,
        compute_xai: bool = True,
    ) -> InferenceOutput:
        assert self.model is not None
        t0 = time.perf_counter()

        exif = extract_exif_summary(pil_img)
        rgb = np.array(pil_img.convert("RGB"))
        orig_h, orig_w = rgb.shape[:2]

        # Cap working visualization size at 1024px longest side for responsive UI/storage
        if max(orig_h, orig_w) > 1024:
            scale = 1024.0 / float(max(orig_h, orig_w))
            work_rgb = cv2.resize(rgb, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        else:
            work_rgb = rgb

        wh, ww = work_rgb.shape[:2]
        raw_prob, outputs = self._forward_tta(work_rgb, use_tta=use_tta)
        refined_prob = refine_probability_map(raw_prob, rgb_guide=work_rgb)

        th = float(threshold if threshold is not None else self.optimal_threshold)
        binary_mask, trimap, regions = build_trimap_and_mask(refined_prob, threshold=th)
        conf_map = compute_confidence_map(refined_prob)

        manip_pct = 100.0 * float((trimap == 2).mean())
        uncert_pct = 100.0 * float((trimap == 1).mean())
        auth_pct = max(0.0, 100.0 - manip_pct - uncert_pct)

        mean_p = float(refined_prob.mean())
        p95_p = float(np.percentile(refined_prob, 95))
        whole_warn = assess_whole_image_warning(manip_pct / 100.0, mean_p, p95_p)

        # Multi-task authenticity & manipulation-type predictions + OOD energy check
        ood_energy = 0.0
        ood_flag = False
        if "auth_logits" in outputs:
            auth_logits = outputs["auth_logits"][0].float()
            auth_probs = torch.softmax(auth_logits, dim=0).cpu().numpy()
            p_manip = float(auth_probs[1])
            ood_energy = float(-torch.logsumexp(auth_logits, dim=0).item())
            # High energy indicates out-of-distribution input relative to training logits
            ood_flag = ood_energy > -0.35
        else:
            p_manip = float(np.clip(0.5 * p95_p + 0.5 * min(1.0, manip_pct / 12.0), 0.0, 1.0))

        # Calibrated 3-way authenticity verdict ("uncertain" band prevents overconfident errors)
        if ood_flag and 0.30 <= p_manip <= 0.70:
            auth_label = "uncertain"
            auth_conf = 1.0 - abs(p_manip - 0.5) * 2.0
        elif p_manip >= 0.62 or (manip_pct >= 2.0 and p_manip >= 0.45):
            auth_label = "manipulated"
            auth_conf = max(p_manip, min(0.99, manip_pct / 25.0 + 0.4))
        elif p_manip <= 0.38 and manip_pct < 1.0:
            auth_label = "authentic"
            auth_conf = 1.0 - p_manip
        else:
            auth_label = "uncertain"
            auth_conf = float(max(0.5, 1.0 - 2.0 * abs(p_manip - 0.5)))

        # Manipulation category with unknown/open-set abstention
        type_probs_dict: Dict[str, float] = {}
        if "type_logits" in outputs:
            tp = torch.softmax(outputs["type_logits"][0].float(), dim=0).cpu().numpy()
            for name, val in zip(MANIPULATION_CLASSES, tp):
                type_probs_dict[name] = round(float(val), 4)
            top_idx = int(np.argmax(tp))
            top_name = MANIPULATION_CLASSES[top_idx]
            top_val = float(tp[top_idx])
            if auth_label == "authentic":
                manip_type = "authentic"
                type_conf = float(type_probs_dict.get("authentic", 1.0 - p_manip))
            elif top_val < 0.35 or (top_name == "authentic" and auth_label == "manipulated"):
                # Avoid forcing uncertain/OOD manipulations into a known class
                non_auth = {k: v for k, v in type_probs_dict.items() if k != "authentic"}
                best_non_auth = max(non_auth.items(), key=lambda kv: kv[1])
                if best_non_auth[1] >= 0.35:
                    manip_type, type_conf = best_non_auth
                else:
                    manip_type = "unknown_other"
                    type_conf = best_non_auth[1]
            else:
                manip_type = top_name
                type_conf = top_val
        else:
            manip_type = "authentic" if auth_label == "authentic" else "unknown_other"
            type_conf = auth_conf
            type_probs_dict = {manip_type: round(type_conf, 4)}

        # Dedicated forensic signal bundle (ELA, DCT, FFT, SRM, noise, CFA)
        fb = extract_forensic_bundle(work_rgb, max_dim=512)
        fstats = fb.summary_stats()

        # Render localization visuals
        heatmap_rgb = render_heatmap_rgb(refined_prob, colormap=cv2.COLORMAP_INFERNO)
        overlay_rgb = render_overlay_rgb(work_rgb, refined_prob, binary_mask, regions, alpha=0.52)
        trimap_rgb = render_trimap_rgb(trimap)

        ela_rgb = self._colorize(fb.ela_q90, (wh, ww), cv2.COLORMAP_MAGMA)
        fft_rgb = self._colorize(fb.fft_spectrum, (wh, ww), cv2.COLORMAP_PLASMA)
        srm_rgb = self._colorize(fb.srm_residual, (wh, ww), cv2.COLORMAP_TURBO)
        noise_rgb = self._colorize(fb.noise_inconsistency, (wh, ww), cv2.COLORMAP_INFERNO)
        dct_rgb = self._colorize(fb.dct_highfreq, (wh, ww), cv2.COLORMAP_CIVIDS if hasattr(cv2, "COLORMAP_CIVIDS") else cv2.COLORMAP_CIVIDIS)
        cfa_rgb = self._colorize(fb.cfa_inconsistency, (wh, ww), cv2.COLORMAP_OCEAN)

        # Explainable AI (clearly distinct from segmentation mask!)
        attn_map = extract_attention_map(outputs, (wh, ww))
        if compute_xai:
            t_xai = preprocess_image_tensor(work_rgb, img_size=self.img_size).unsqueeze(0).to(self.device)
            _, cam_pp = compute_gradcam_pp(self.model, t_xai, target_size=(wh, ww))
            gradcam_overlay = render_xai_overlay(work_rgb, cam_pp, alpha=0.48)
        else:
            cam_pp = np.zeros((wh, ww), dtype=np.float32)
            gradcam_overlay = work_rgb.copy()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return InferenceOutput(
            model_arch=self.arch,
            model_backbone=self.backbone,
            model_version=self.version,
            device=str(self.device),
            inference_ms=round(elapsed_ms, 1),
            original_rgb=work_rgb,
            prob_map=refined_prob,
            binary_mask=(binary_mask * 255).astype(np.uint8),
            trimap=trimap,
            confidence_map=conf_map,
            heatmap_rgb=heatmap_rgb,
            overlay_rgb=overlay_rgb,
            trimap_rgb=trimap_rgb,
            ela_rgb=ela_rgb,
            fft_rgb=fft_rgb,
            srm_rgb=srm_rgb,
            noise_rgb=noise_rgb,
            dct_rgb=dct_rgb,
            cfa_rgb=cfa_rgb,
            gradcam_overlay_rgb=gradcam_overlay,
            gradcam_pp_map=cam_pp,
            attention_map=attn_map,
            regions=[r.to_dict() for r in regions],
            metadata={
                "original_width": orig_w,
                "original_height": orig_h,
                "analysis_width": ww,
                "analysis_height": wh,
                "mode": pil_img.mode,
                "format": pil_img.format or "UNKNOWN",
                "mean_prob": round(mean_p, 4),
                "p95_prob": round(p95_p, 4),
                "max_prob": round(float(refined_prob.max()), 4),
                "mean_pixel_confidence": round(float(conf_map.mean()), 4),
                "use_tta": use_tta,
            },
            authenticity_label=auth_label,
            authenticity_confidence=round(float(auth_conf), 4),
            manipulation_type=manip_type,
            type_confidence=round(float(type_conf), 4),
            type_probabilities=type_probs_dict,
            ood_flag=ood_flag,
            ood_energy_score=round(ood_energy, 4),
            manipulated_percent=round(manip_pct, 3),
            uncertain_percent=round(uncert_pct, 3),
            authentic_percent=round(auth_pct, 3),
            threshold_used=round(th, 3),
            whole_image_warning=whole_warn,
            forensic_stats=fstats,
            exif_summary=exif,
        )
