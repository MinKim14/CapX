"""The two training stages, plus the optional gate head.

Stage 1 reads no label. Stage 2 reads SOURCE labels only. Neither stage ever
touches the target wearer's recordings.
"""
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

import config as cfg
from .dataset import PairedFileBatchSampler, make_paired_set_collate
from .model import build_model
from .runtime import dataset, device, load_state, seed_everything


def _loader(ds, neighbor_span, augment):
    if augment in ("static", "epoch"):
        ds.apply_augmentation()
    sampler = PairedFileBatchSampler(ds, batch_size=cfg.BATCH_PER_WEARER * 2,
                                     wearers=2)
    collate = make_paired_set_collate(ds, set_size=cfg.REFERENCE_SET_SIZE,
                                      aug=(augment != "none"),
                                      neighbor=neighbor_span)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=0)


class _ReAugment(L.Callback):
    """Redraw the synthetic-wearer affine once per epoch."""
    def on_train_epoch_start(self, trainer, module):
        trainer.train_dataloader.dataset.apply_augmentation()


class _FreezeExceptGate(L.Callback):
    """Keep every parameter but the gate head fixed, so retrieval is unchanged."""
    def on_train_start(self, trainer, module):
        for name, p in module.named_parameters():
            p.requires_grad = name.startswith("phase_block")


def _from_checkpoint(ckpt):
    """A fresh model initialised from the previous stage's checkpoint."""
    return load_state(build_model(num_summary=cfg.NUM_SUMMARY), ckpt)


def _fit(model, ds, run_dir, epochs, spec, callbacks=()):
    model.lr_tmax = epochs
    model.base_lr = cfg.LR
    model.lr_min = cfg.LR_MIN
    model.set_paired_mode(
        spec.get("align_weight", 0.0),
        align_mode=spec.get("align_mode", "label"),
        neighbor_synthwearer=spec.get("neighbor_synthwearer", False),
        capsule_use_weight=spec.get("capsule_use_weight", 0.0),
        phase_weight=spec.get("phase_weight", 0.0),
    )
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ModelCheckpoint(dirpath=run_dir, filename="periodic-epoch={epoch}",
                           auto_insert_metric_name=False, save_top_k=-1,
                           every_n_epochs=1, save_on_train_epoch_end=True)
    trainer = L.Trainer(
        max_epochs=epochs, accelerator=device().type, devices=1,
        logger=False, enable_checkpointing=True,
        callbacks=[ckpt, *callbacks], log_every_n_steps=50,
    )
    trainer.fit(model, _loader(ds, spec.get("neighbor_span", 0),
                               spec.get("augment", "none")))
    return run_dir


def pretrain(run_dir=None):
    """Stage 1: label-free pretraining on the source wearers."""
    seed_everything(cfg.SEED)
    run_dir = run_dir or cfg.RUN_ROOT / "stage1_pretrain"
    model = build_model(num_summary=cfg.NUM_SUMMARY)
    ds = dataset(cfg.SOURCE_FILES, "train")
    return _fit(model, ds, run_dir, cfg.PRETRAIN["max_epochs"], cfg.PRETRAIN,
                callbacks=[_ReAugment()])


def transfer(init_ckpt, run_dir=None):
    """Stage 2: labelled transfer, using source labels only."""
    seed_everything(cfg.SEED)
    run_dir = run_dir or cfg.RUN_ROOT / "stage2_transfer"
    model = _from_checkpoint(init_ckpt)
    ds = dataset(cfg.SOURCE_FILES, "train")
    return _fit(model, ds, run_dir, cfg.TRANSFER["max_epochs"], cfg.TRANSFER,
                callbacks=[_ReAugment()])


def phase_head(init_ckpt, run_dir=None):
    """Stage 3: the rest/gesture gate, with everything else frozen."""
    seed_everything(cfg.SEED)
    run_dir = run_dir or cfg.RUN_ROOT / "stage3_gate"
    model = _from_checkpoint(init_ckpt)
    ds = dataset(cfg.SOURCE_FILES, "train")
    spec = dict(cfg.TRANSFER, **cfg.PHASE_HEAD)
    return _fit(model, ds, run_dir, cfg.PHASE_HEAD["max_epochs"], spec,
                callbacks=[_ReAugment(), _FreezeExceptGate()])
