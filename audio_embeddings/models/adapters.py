"""Model-specific official checkpoint loading and waveform preprocessing."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
import numpy as np
from ..data.device import resolve_device


class AudioModel:
    name = "base"
    sample_rate = 16000
    window_seconds = 10
    pooling = "mean of non-overlapping 10-second window embeddings; zero-pad final window"

    def __init__(self, checkpoint: Path, device: str, source: Path | None = None):
        self.checkpoint = checkpoint.resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {self.checkpoint}")
        self.device = device
        self.source = source.resolve() if source else None

    def encode(self, batch: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def encode_tensor(self, batch, encoder=None):
        raise NotImplementedError(f"{self.name} adapter does not support fine-tuning")


class BeatsModel(AudioModel):
    name, sample_rate = "beats", 16000

    def __init__(self, checkpoint: Path, device: str, source: Path | None = None):
        source = source or Path(__file__).resolve().parent.parent / "models_src" / "BEATs"
        super().__init__(checkpoint, device, source)
        if self.source:
            sys.path.insert(0, str(self.source))
        try:
            import torch
            from BEATs import BEATs, BEATsConfig
        except ImportError as exc:
            raise RuntimeError("BEATs requires the vendored official source and torch/torchaudio") from exc
        self.torch = torch
        state = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
        self.checkpoint_config = state["cfg"]
        self.model = BEATs(BEATsConfig(self.checkpoint_config))
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()

    def encode_tensor(self, batch, encoder=None):
        torch = self.torch
        values = batch if torch.is_tensor(batch) else torch.as_tensor(batch, dtype=torch.float32, device=self.device)
        values = values.to(self.device, dtype=torch.float32)
        mask = torch.zeros_like(values, dtype=torch.bool)
        model = encoder if encoder is not None else self.model
        features = model.extract_features(values, padding_mask=mask)[0]
        return features.mean(dim=1)

    def encode(self, batch: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            return self.encode_tensor(batch).cpu().numpy()


class ClapModel(AudioModel):
    name, sample_rate = "clap", 48000

    def __init__(self, checkpoint: Path, device: str, source: Path | None = None):
        super().__init__(checkpoint, device, source)
        try:
            import laion_clap
        except ImportError as exc:
            raise RuntimeError("CLAP requires laion-clap; install it in the audio environment") from exc
        self.model = laion_clap.CLAP_Module(enable_fusion=False, device=device)
        self.model.load_ckpt(ckpt=str(self.checkpoint))

    def encode(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.get_audio_embedding_from_data(x=batch, use_tensor=False), dtype=np.float32)


class PannsModel(AudioModel):
    name, sample_rate = "panns", 32000

    def __init__(self, checkpoint: Path, device: str, source: Path | None = None):
        super().__init__(checkpoint, device, source)
        try:
            module = importlib.import_module("panns_inference")
        except ImportError as exc:
            raise RuntimeError("PANNs requires panns-inference; install it in the audio environment") from exc
        self.model = module.AudioTagging(checkpoint_path=str(self.checkpoint), device=device)

    def encode(self, batch: np.ndarray) -> np.ndarray:
        _, embedding = self.model.inference(batch)
        return np.asarray(embedding, dtype=np.float32)


SSAST_FRAME_SHIFT_SECONDS = 0.01
SSAST_DEFAULT_WINDOW_SECONDS = 10.24
SSAST_AUDIOSET_NORM = (-4.2677393, 4.5689974)


# Official SSAST patch layouts: (fshape, tshape) and the official fine-tuning strides.
# Frame checkpoints (e.g. SSAST-Base-Frame-400) use 128x2 patches, patch checkpoints
# (e.g. SSAST-Base-Patch-400) 16x16 patches with stride 10 in both axes.
SSAST_LAYOUTS = {"frame": {"shape": (128, 2), "fstride": 128, "tstride": 2},
                 "patch": {"shape": (16, 16), "fstride": 10, "tstride": 10}}


def ssast_frontend(preprocessing: dict | None = None, layout: str | None = None) -> dict:
    """Resolve SSAST frontend settings from ``preprocessing``.

    The defaults are the original fixed setup (10.24 s, 1024 frames, time
    stride 2, AudioSet normalization, no DC removal). Dataset recipes from the
    SSAST paper override them, e.g. Speech Commands: 1 s windows, 128 frames,
    time stride 1 and the Speech Commands normalization statistics.

    ``patch_layout`` (``frame`` or ``patch``) comes from ``preprocessing``, else from
    ``layout`` (detected from the checkpoint), else ``frame``. Only the patch layout adds
    ``patch_layout`` and ``patch_fstride`` to the result, so frame settings are unchanged.
    """
    preprocessing = preprocessing or {}
    patch_layout = str(preprocessing.get("patch_layout", layout or "frame"))
    if patch_layout not in SSAST_LAYOUTS:
        raise ValueError(f"SSAST patch_layout must be one of {', '.join(SSAST_LAYOUTS)}")
    defaults = SSAST_LAYOUTS[patch_layout]
    window_seconds = float(preprocessing.get("window_seconds", SSAST_DEFAULT_WINDOW_SECONDS))
    input_frames = int(preprocessing.get("input_frames", round(window_seconds / SSAST_FRAME_SHIFT_SECONDS)))
    tstride = int(preprocessing.get("patch_tstride", defaults["tstride"]))
    fstride = int(preprocessing.get("patch_fstride", defaults["fstride"]))
    norm_mean = float(preprocessing.get("norm_mean", SSAST_AUDIOSET_NORM[0]))
    norm_std = float(preprocessing.get("norm_std", SSAST_AUDIOSET_NORM[1]))
    remove_dc = bool(preprocessing.get("remove_dc", False))
    fshape, tshape = defaults["shape"]
    if window_seconds <= 0:
        raise ValueError("SSAST window_seconds must be positive")
    if patch_layout == "frame" and tstride not in (1, 2):
        raise ValueError("SSAST patch_tstride must be 1 or 2 (frame patches are 2 frames wide)")
    if patch_layout == "frame" and fstride != 128:
        raise ValueError("SSAST frame patches span all 128 mel bins; patch_fstride must be 128")
    if patch_layout == "patch" and not (1 <= tstride <= tshape and 1 <= fstride <= fshape):
        raise ValueError(f"SSAST patch strides must be between 1 and {fshape} (patches are {fshape}x{tshape})")
    if input_frames < tshape:
        raise ValueError(f"SSAST input_frames must be at least {tshape}")
    if norm_std <= 0:
        raise ValueError("SSAST norm_std must be positive")
    frontend = {"window_seconds": window_seconds, "input_frames": input_frames, "patch_tstride": tstride,
                "norm_mean": norm_mean, "norm_std": norm_std, "remove_dc": remove_dc}
    if patch_layout != "frame":
        frontend.update({"patch_layout": patch_layout, "patch_fstride": fstride})
    return frontend


def _load_ssast_checkpoint(path: Path, torch) -> tuple[dict, str]:
    """Load an official SSAST checkpoint and return it with its patch layout (``frame``/``patch``).

    Fails with a clear message when the file is not a checkpoint at all, e.g. an HTML page
    saved by a failed Dropbox/OneDrive download (``torch.load`` reports "Unsupported operand 60").
    """
    with open(path, "rb") as handle:
        head = handle.read(64)
    if head.lstrip()[:1] == b"<":
        raise ValueError(f"{path} is an HTML/XML page, not a PyTorch checkpoint: the download failed. "
                         "Download it again with the direct ?dl=1 link and check its size (base models are ~350 MB)")
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("SSAST checkpoint must contain a state-dict mapping")
    weight = state.get("module.v.patch_embed.proj.weight")
    if weight is None:
        raise ValueError(f"{path} has no module.v.patch_embed.proj.weight; it is not an official SSAST checkpoint")
    shape = tuple(int(size) for size in weight.shape[2:])
    for name, layout in SSAST_LAYOUTS.items():
        if shape == layout["shape"]:
            return state, name
    raise ValueError(f"unsupported SSAST patch shape {shape}; expected one of "
                     ", ".join(f"{name} {layout['shape']}" for name, layout in SSAST_LAYOUTS.items()))


class SsastModel(AudioModel):
    """Frozen official SSAST encoder using the repository's ASTModel."""
    name, sample_rate = "ssast", 16000
    window_seconds = SSAST_DEFAULT_WINDOW_SECONDS
    pooling = "official 128-bin Kaldi fbank; 1024 frames; average CLS and distillation tokens"
    norm_mean, norm_std = SSAST_AUDIOSET_NORM

    def __init__(self, checkpoint: Path, device: str, source: Path | None = None,
                 preprocessing: dict | None = None):
        source = source or Path(__file__).resolve().parent.parent / "models_src" / "SSAST" / "src"
        super().__init__(checkpoint, device, source)
        import torch
        checkpoint_state, detected_layout = _load_ssast_checkpoint(self.checkpoint, torch)
        frontend = ssast_frontend(preprocessing, layout=detected_layout)
        layout = frontend.get("patch_layout", "frame")
        if layout != detected_layout:
            raise ValueError(f"preprocessing.patch_layout is {layout!r} but {self.checkpoint.name} "
                             f"is a {detected_layout}-based SSAST checkpoint")
        self.frontend = frontend
        self.window_seconds = frontend["window_seconds"]
        self.input_frames = frontend["input_frames"]
        self.norm_mean, self.norm_std = frontend["norm_mean"], frontend["norm_std"]
        self.remove_dc = frontend["remove_dc"]
        if layout == "patch":
            self.pooling = (f"official 128-bin Kaldi fbank; {self.input_frames} frames; 16x16 patches, "
                            f"stride {frontend['patch_fstride']}x{frontend['patch_tstride']}; "
                            "average CLS and distillation tokens")
        elif (self.input_frames, frontend["patch_tstride"]) != (1024, 2):
            self.pooling = (f"official 128-bin Kaldi fbank; {self.input_frames} frames; time stride "
                            f"{frontend['patch_tstride']}; average CLS and distillation tokens")
        model_dir = self.source / "models" if (self.source / "models").is_dir() else self.source
        sys.path.insert(0, str(model_dir.parent))
        try:
            from models.ast_models import ASTModel
            import torchaudio
        except ImportError as exc:
            raise RuntimeError("SSAST requires its vendored official source, torch, torchaudio, and timm==0.4.5") from exc
        self.torch, self.torchaudio = torch, torchaudio
        # Official base model in the checkpoint's patch layout (frame 128x2 or patch 16x16).
        # Loading is delegated to ASTModel so official checkpoint key handling is retained;
        # it cuts or interpolates the pretrained positional embedding to input_tdim, as in
        # the paper's per-dataset fine-tuning recipes.
        fshape, tshape = SSAST_LAYOUTS[layout]["shape"]
        fstride = frontend.get("patch_fstride", SSAST_LAYOUTS[layout]["fstride"])
        self.model = ASTModel(label_dim=527, fshape=fshape, tshape=tshape, fstride=fstride,
                              tstride=frontend["patch_tstride"], input_fdim=128,
                              input_tdim=self.input_frames,
                              model_size="base", pretrain_stage=False,
                              load_pretrained_mdl_path=str(self.checkpoint))
        visual_state = self.model.v.state_dict()
        missing = []
        shape_mismatches = []
        for key, value in visual_state.items():
            source_key = f"module.v.{key}"
            source_value = checkpoint_state.get(source_key)
            if source_value is None:
                missing.append(source_key)
            elif key != "pos_embed" and tuple(source_value.shape) != tuple(value.shape):
                shape_mismatches.append((source_key, tuple(source_value.shape), tuple(value.shape)))
        if missing or shape_mismatches:
            raise ValueError(
                "SSAST checkpoint does not cover the expected official encoder weights: "
                f"missing={missing[:8]}, shape_mismatches={shape_mismatches[:8]}"
            )
        self.model.to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def featurize(self, batch):
        torch = self.torch
        features = []
        for waveform in batch:
            audio = torch.as_tensor(waveform, dtype=torch.float32).detach().cpu()
            if self.remove_dc:
                audio = audio - audio.mean()
            fbank = self.torchaudio.compliance.kaldi.fbank(
                audio.unsqueeze(0), htk_compat=True, sample_frequency=self.sample_rate,
                use_energy=False, window_type="hanning", num_mel_bins=128,
                dither=0.0, frame_shift=10)
            frames = self.input_frames
            if fbank.shape[0] < frames:
                fbank = torch.nn.functional.pad(fbank, (0, 0, 0, frames - fbank.shape[0]))
            else:
                fbank = fbank[:frames]
            features.append((fbank - self.norm_mean) / (self.norm_std * 2))
        return torch.stack(features).to(self.device)

    def encode_tensor(self, batch, encoder=None):
        if self.torch.is_tensor(batch) and batch.ndim == 3:
            x = batch
        elif self.torch.is_tensor(batch):
            x = self.featurize(batch.detach().cpu())
        else:
            x = self.featurize(batch)
        # Official ASTModel's visual transformer returns the token sequence;
        # use the pretrained CLS/distillation token representation before its
        # downstream classification head.
        model = encoder if encoder is not None else self.model
        v = model.v
        patches = v.patch_embed(x.transpose(1, 2).unsqueeze(1))
        batch_size = patches.shape[0]
        if model.cls_token_num == 2:
            cls = v.cls_token.expand(batch_size, -1, -1)
            dist = v.dist_token.expand(batch_size, -1, -1)
            tokens = self.torch.cat((cls, dist, patches), dim=1)
        else:
            tokens = self.torch.cat((v.cls_token.expand(batch_size, -1, -1), patches), dim=1)
        tokens = v.pos_drop(tokens + v.pos_embed)
        for block in v.blocks:
            tokens = block(tokens)
        tokens = v.norm(tokens)
        return tokens[:, :model.cls_token_num].mean(dim=1).float()

    def encode(self, batch: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            return self.encode_tensor(batch).cpu().numpy()


MODELS = {"beats": BeatsModel, "clap": ClapModel, "panns": PannsModel,
          "ssast": SsastModel}


def create_model(name: str, checkpoint: Path, device: str, source: Path | None = None,
                 preprocessing: dict | None = None) -> AudioModel:
    """``preprocessing`` configures the SSAST frontend (see ``ssast_frontend``)."""
    if name not in MODELS:
        raise ValueError(f"unsupported model: {name}")
    resolved = resolve_device(device)
    if name == "ssast":
        return MODELS[name](checkpoint, str(resolved), source, preprocessing)
    return MODELS[name](checkpoint, str(resolved), source)
