"""
DIFFER identity encoder for EE499 (inference only).

Same code path as the validated standalone research wrapper (identity_ai lab, differ_reid/encoder.py; not needed at runtime),
which reproduced the official checkpoint's results. Official source: third_party/DIFFER_inference (unmodified
copies, see SOURCE.md). Output: feat_bio = CLS token of the identity ("bio") branch, 1024-d, L2-normalised.

  RGB -> Resize(224, 224) -> ToTensor -> Normalize(ImageNet) -> Eva.forward (eval) -> feat_bio -> L2
  camera embedding: one fixed id (cam_id 0) for every camera, as in the validated tests
  (the PRCC camera ids A/B/C do not correspond to EE499 cameras; measured effect <= 0.007).

Adaptations (unchanged from the validated wrapper): model file loaded directly (no model/__init__),
pretrained=False + strict checkpoint load, repo PRCC yml verified against the released training config,
NOBIO_INDEX set to the released value. Here additionally: the checkpoint's SHA-256 is verified at load.
"""
import hashlib
import importlib.util
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIFFER_DIR = os.path.join(PROJECT_ROOT, "third_party", "DIFFER_inference")
EXPECTED_SHA256 = "1baeb2c7bcc291acbc5eb1d9e2bd20a1510d8f3a337fd746f15329fcc42f9cb5"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _check_against_released(cfg, released_yml):
    import yaml
    rel = yaml.safe_load(open(released_yml))
    checks = {
        "MODEL.TYPE": (cfg.MODEL.TYPE, rel["MODEL"]["TYPE"]), "MODEL.NAME": (cfg.MODEL.NAME, rel["MODEL"]["NAME"]),
        "MODEL.LAST_LAYER": (cfg.MODEL.LAST_LAYER, rel["MODEL"]["LAST_LAYER"]),
        "MODEL.CLIP_DIM": (cfg.MODEL.CLIP_DIM, rel["MODEL"]["CLIP_DIM"]),
        "MODEL.CLIP_LOSS_TYPE": (cfg.MODEL.CLIP_LOSS_TYPE, rel["MODEL"]["CLIP_LOSS_TYPE"]),
        "MODEL.NONBIO_HEAD": (cfg.MODEL.NONBIO_HEAD, rel["MODEL"]["NONBIO_HEAD"]),
        "MODEL.LOSS_TYPE": (list(cfg.MODEL.LOSS_TYPE), list(rel["MODEL"]["LOSS_TYPE"])),
        "DATA.IMG_HEIGHT": (cfg.DATA.IMG_HEIGHT, rel["DATA"]["IMG_HEIGHT"]),
        "DATA.IMG_WIDTH": (cfg.DATA.IMG_WIDTH, rel["DATA"]["IMG_WIDTH"]),
        "DATA.PIXEL_MEAN": (list(cfg.DATA.PIXEL_MEAN), list(rel["DATA"]["PIXEL_MEAN"])),
        "DATA.PIXEL_STD": (list(cfg.DATA.PIXEL_STD), list(rel["DATA"]["PIXEL_STD"])),
        "nonBio_num": (len(cfg.DATA.NOBIO_INDEX), len(rel["DATA"]["NOBIO_INDEX"])),
        "TEST.FEAT_NORM": (cfg.TEST.FEAT_NORM, rel["TEST"]["FEAT_NORM"])}
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise RuntimeError(f"DIFFER config differs from the released PRCC training config: {bad}")


class DIFFEREncoder:
    def __init__(self, weights_path, device=None, cam_id=0, fp16=False, verify_sha=True):
        t0 = time.perf_counter()
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"DIFFER checkpoint not found: {weights_path}")
        digest = sha256(weights_path) if verify_sha else None
        if verify_sha and digest != EXPECTED_SHA256:
            raise RuntimeError(f"DIFFER checkpoint SHA-256 mismatch: {digest}")
        for name in [m for m in sys.modules if m == "config" or m.startswith("config.")]:
            del sys.modules[name]  # avoid picking up any other repo's top-level 'config' package
        sys.path.insert(0, DIFFER_DIR)
        try:
            from config import cfg as default_cfg
        finally:
            sys.path.remove(DIFFER_DIR)
        cfg = default_cfg.clone()
        cfg.merge_from_file(os.path.join(DIFFER_DIR, "configs", "prcc", "eva02_l_bio.yml"))
        cfg.merge_from_list(["DATA.NOBIO_INDEX", "(2, 3)"])   # released PRCC run (2 non-bio caption types)
        cfg.freeze()
        _check_against_released(cfg, os.path.join(DIFFER_DIR, "released_prcc_training_config.yml"))
        spec = importlib.util.spec_from_file_location("ee499_differ_eva_meta_bio", os.path.join(DIFFER_DIR, "model", "eva_meta_bio.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model = mod.eva02_large_patch14_clip_224_bio(pretrained=False, config=cfg, num_classes=state["head.weight"].shape[0],
                                                      camera_num=state["camera_embed"].shape[0])
        model.load_state_dict(state, strict=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = bool(fp16 and self.device == "cuda")
        self.model = model.to(self.device).eval()
        if self.fp16:
            self.model = self.model.half()
        self.cam_id = cam_id
        self.tf = transforms.Compose([transforms.Resize((cfg.DATA.IMG_HEIGHT, cfg.DATA.IMG_WIDTH)), transforms.ToTensor(),
                                      transforms.Normalize(mean=cfg.DATA.PIXEL_MEAN, std=cfg.DATA.PIXEL_STD)])
        self.calls, self.crops_embedded, self.total_ms, self.last_latency_ms = 0, 0, 0.0, None
        self.info = {"model": "DIFFER EVA02-CLIP-L/14 bio (CVPR 2025), PRCC checkpoint", "weights": weights_path,
                     "sha256": digest, "embedding_dim": int(model.embed_dim), "device": self.device, "fp16": self.fp16,
                     "cam_id": cam_id, "params": int(sum(p.numel() for p in self.model.parameters())),
                     "load_time_s": round(time.perf_counter() - t0, 2), "torch": torch.__version__}

    @torch.inference_mode()
    def embed(self, crops_bgr):
        """list of BGR uint8 crops -> (N, 1024) float32, rows unit-norm."""
        x = torch.stack([self.tf(Image.fromarray(np.ascontiguousarray(c[:, :, ::-1]))) for c in crops_bgr]).to(self.device)
        if self.fp16:
            x = x.half()
        cam = torch.full((x.shape[0],), self.cam_id, dtype=torch.long, device=self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        f = self.model(x, cam_label=cam)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.last_latency_ms = 1000 * (time.perf_counter() - t0)
        self.calls += 1
        self.crops_embedded += len(crops_bgr)
        self.total_ms += self.last_latency_ms
        return F.normalize(f.float(), dim=1).cpu().numpy()
