"""Shared pieces every script needs: device choice, dataset construction,
retrieval, and the checkpoint-selection rule."""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config as cfg
from .dataset import SensorDataset
from .model import build_model


def device():
    """The best available accelerator, unless cfg.DEVICE pins one."""
    if cfg.DEVICE != "auto":
        return torch.device(cfg.DEVICE)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dataset(files, split):
    """split: 'train' (first 80% of each class), 'test' (last 20%), 'all'."""
    flag = {"train": True, "test": False, "all": "all"}[split]
    paths = [str(f) for f in (files if isinstance(files, (list, tuple)) else [files])]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "recordings not found:\n  " + "\n  ".join(missing)
            + "\n\nSet SOURCE_FILES / CALIBRATION / TARGET_FILE in config.py to "
              "your own recordings, or to the ones you received from us. "
              "README.md describes the expected CSV layout.")
    return SensorDataset(file_list=paths, window_size=cfg.WINDOW_SIZE,
                         normalize=cfg.NORMALIZE, train=flag,
                         label_set_size=cfg.REFERENCE_SET_SIZE)


def load_state(model, ckpt):
    """Load a stage checkpoint into `model`, failing loudly on any mismatch."""
    obj = torch.load(ckpt, map_location="cpu")
    try:
        model.load_state_dict(obj.get("state_dict", obj))
    except RuntimeError as exc:
        raise RuntimeError(
            f"{ckpt} does not match the configured architecture. Check "
            f"NUM_SUMMARY in config.py (currently {cfg.NUM_SUMMARY}).") from exc
    return model


def load_model(ckpt, num_summary=None):
    """Build the released architecture and load a checkpoint into it."""
    model = build_model(num_summary=num_summary or cfg.NUM_SUMMARY)
    load_state(model, ckpt)
    model.eval()
    return model


def select_checkpoint(run_dir, stage_epochs):
    """Pick the checkpoint a stage hands on.

    cfg.SELECT == "last" is the released rule: the final epoch of the run. The
    cosine schedule is set to the run length, so that epoch is also the annealed
    one and no target data is consulted.
    """
    if cfg.SELECT != "last":
        raise ValueError(f"unsupported SELECT={cfg.SELECT!r}; only 'last' is implemented")
    run_dir = Path(run_dir)
    last = run_dir / f"periodic-epoch={stage_epochs - 1}.ckpt"
    if last.exists():
        return last
    cands = sorted(run_dir.glob("periodic-epoch=*.ckpt"),
                   key=lambda p: int(p.stem.split("=")[1]))
    if not cands:
        raise FileNotFoundError(f"no periodic checkpoints under {run_dir}")
    return cands[-1]


@torch.no_grad()
def capsules(model, ds, file_index=0):
    """Summary capsules for one recording, built from unlabelled windows."""
    sensor, joint = ds.label_batch_set([file_index], 300)
    return model.get_capsules(sensor[:, :, :, :2].float(), joint.float())


@torch.no_grad()
def embed(model, ds, capsule=None, per_file=None):
    """Action embeddings and last-frame labels for a whole dataset."""
    emb, lab = [], []
    for batch in DataLoader(ds, batch_size=64, shuffle=False):
        sensor = batch["sensor"][:, :, :2].float()
        if capsule is not None:
            caps = capsule.expand(sensor.size(0), -1, -1).contiguous()
        else:
            idx = batch["idx"].reshape(-1).tolist()
            caps = torch.cat([per_file[i] for i in idx], 0)
        e, _ = model.inference_with_capsules(sensor, caps)
        emb.append(e.reshape(sensor.size(0), -1))
        lab.append(batch["label"][:, -1].long())
    return F.normalize(torch.cat(emb), dim=-1), torch.cat(lab)


def smooth(pred, window, n_codes=64):
    """Majority vote over a sliding window of predictions."""
    if window <= 1:
        return pred
    onehot = F.one_hot(pred, n_codes).float()
    cum = torch.cumsum(torch.cat([torch.zeros(1, n_codes), onehot]), 0)
    out = pred.clone()
    half = window // 2
    for i in range(len(pred)):
        a, b = max(0, i - half), min(len(pred), i + half + 1)
        out[i] = (cum[b] - cum[a]).argmax()
    return out


def build_keys(model, seed=0, src=None):
    """Gesture-only retrieval keys and class prototypes from the source wearers.

    Each source window is conditioned on its own wearer's capsules. Pass `src`
    to reuse an already-loaded source dataset across several key draws.
    """
    src = src if src is not None else dataset(cfg.SOURCE_FILES, "train")
    per_file = [capsules(model, src, i) for i in range(src.num_files)]
    gen = torch.Generator().manual_seed(seed)
    take = torch.randperm(len(src), generator=gen)[: cfg.KEY_WINDOWS].tolist()
    emb, lab = embed(model, Subset(src, take), per_file=per_file)
    keep = lab != cfg.REST_CODE
    emb, lab = emb[keep], lab[keep]
    codes = sorted(lab.unique().tolist())
    proto = F.normalize(
        torch.stack([emb[lab == c].mean(0) for c in codes]), dim=-1)
    return codes, proto


def predict(model, query_ds, capsule, codes, proto):
    """Smoothed class codes for every window of `query_ds`."""
    emb, lab = embed(model, query_ds, capsule=capsule)
    raw = torch.tensor(codes)[(emb @ proto.T).argmax(1)]
    return smooth(raw, cfg.SMOOTH_WINDOW), lab


def seed_everything(seed):
    """Fix the Python, NumPy and torch seeds."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
