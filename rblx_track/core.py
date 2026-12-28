# This script was written by Claude Opus 5.5.
"""Shared types of rblx_track: one frame's input (FrameInput), one frame's output (Tracks), the tracker interface
(BaseTracker) and the registry that maps a tracker name to its class and default config."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONFIGS = Path(__file__).parent / "configs"

# identical-avatar "temp" IDs (2026-12-03, twins.py): a temp piece is shown as TEMP_BASE + its frame-to-frame id, so
# temp IDs never collide with remembered identities; label_of() turns it into "temp <n>".
TEMP_BASE = 10 ** 9


def label_of(i):
    i = int(i)
    return f"temp {i - TEMP_BASE}" if i >= TEMP_BASE else str(i)


@dataclass
class FrameInput:
    """everything a tracker may use for one frame; the pipeline fills it, a tracker reads what it needs.
    boxes: (N, 5) x1, y1, x2, y2, conf in pixels; embs: (N, D) appearance embeddings (row i for box i) or None;
    warp: 2x3 camera-motion matrix from the previous frame (None = identity); image: BGR frame (may be None when
    replaying cached detections); step: frame number at the tracker rate; t: time in seconds."""
    boxes: np.ndarray
    step: int
    t: float
    embs: np.ndarray | None = None
    warp: np.ndarray | None = None
    image: np.ndarray | None = None
    looks: np.ndarray | None = None      # (N, D) embeddings of a second appearance model used for recognition (or None)


@dataclass
class Tracks:
    """one frame's output. ids: identity shown now; boxes: (N, 4) x1, y1, x2, y2 pixels; conf; raw: the frame-to-frame
    track id underneath (BoT-SORT's); settled: False while the identity may still change (a new track that the memory has
    not decided on yet); id_conf: probability that the shown identity is right (calibrated on the tuning clips when the
    tracker has a confidence model, else NaN); temp: True for an identical-avatar piece (twins.py) whose ID is only its
    frame-to-frame track (not remembered; id >= TEMP_BASE, label "temp <n>"); waiting: (K, 6) x1, y1, x2, y2, conf, raw of
    tracks that are followed but have no ID yet: the tracker does not know who they are, or in live use the answer came a
    step too late. Somebody is there, do not use it to tell who."""
    ids: np.ndarray
    boxes: np.ndarray
    conf: np.ndarray
    raw: np.ndarray
    settled: np.ndarray
    step: int = 0
    t: float = 0.0
    id_conf: np.ndarray | None = None
    temp: np.ndarray | None = None
    waiting: np.ndarray | None = None

    def __post_init__(self):
        if self.waiting is None:
            self.waiting = np.zeros((0, 6))
        if self.id_conf is None:
            self.id_conf = np.full(len(self.ids), np.nan)
        if self.temp is None:
            self.temp = np.asarray(self.ids, np.int64) >= TEMP_BASE

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        for i in range(len(self.ids)):
            yield dict(id=int(self.ids[i]), box=self.boxes[i].tolist(), conf=float(self.conf[i]),
                       raw=int(self.raw[i]), settled=bool(self.settled[i]), id_conf=float(self.id_conf[i]),
                       temp=bool(self.temp[i]), label=label_of(self.ids[i]))

    def to_row(self):
        """{"step", "t", "tracks": [[id, x1, y1, x2, y2, conf, id_conf], ...]};
        "temp": [ids] is added only when the frame has temp pieces"""
        row = {"step": self.step, "t": round(self.t, 3),
               "tracks": [[int(i)] + [round(float(v), 1) for v in b] + [round(float(c), 3),
                                                                        None if np.isnan(q) else round(float(q), 3)]
                          for i, b, c, q in zip(self.ids, self.boxes, self.conf, self.id_conf)]}
        if self.temp.any():
            row["temp"] = [int(i) for i in np.asarray(self.ids)[self.temp]]
        return row

    @staticmethod
    def empty(step=0, t=0.0):
        z = np.zeros(0)
        return Tracks(z.astype(int), np.zeros((0, 4)), z, z.astype(int), z.astype(bool), step, t)


class BaseTracker:
    """interface every tracker implements. needs: which FrameInput fields it uses ("embs", "warp", "image"), so the
    pipeline only computes those. update() is called once per frame in order; history() returns the per-frame output
    after relabelling with what was learned later (delay seconds: labels as known `delay` s after each frame; None:
    as known at the end)."""
    name = "base"
    needs = ("embs", "warp")

    def __init__(self, **cfg):
        self.cfg = cfg

    def reset(self):
        raise NotImplementedError

    def update(self, x: FrameInput) -> Tracks:
        raise NotImplementedError

    def history(self, delay=None) -> list[Tracks]:
        raise NotImplementedError


_REGISTRY: dict[str, type] = {}


def register(name):
    """class decorator: @register("my_tracker") makes it available to make_tracker("my_tracker")"""
    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def list_trackers():
    """registered tracker names and config files (configs\\<name>.json)"""
    return sorted(set(_REGISTRY) | {p.stem for p in CONFIGS.glob("*.json")})


REPO = Path(__file__).resolve().parents[1]
PATH_KEYS = ("pair_model", "id_conf_model", "classifier")     # model files named in configs


def load_config(name_or_path):
    """a config by name (configs/<name>.json) or path; relative model paths are taken from the repository folder"""
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIGS / f"{name_or_path}.json"
    cfg = json.loads(p.read_text(encoding="utf-8"))
    for k in PATH_KEYS:
        if isinstance(cfg.get(k), str) and not Path(cfg[k]).is_absolute():
            cfg[k] = str(REPO / cfg[k])
    return cfg


def make_tracker(name_or_path="starfish_plus", **overrides) -> BaseTracker:
    """a tracker from its config (configs\\<name>.json or a path); the config's "class" names the registered class,
    any keyword overrides a config value"""
    cfg = load_config(name_or_path)
    if cfg.get("class") == "fast":
        raise ValueError(f"{name_or_path} runs through rblx_track.fast.FastPipeline (live use at 120 frames a second), "
                         "not make_tracker or TrackerPipeline")
    cfg.update(overrides)
    cls = _REGISTRY[cfg.pop("class")]
    return cls(**cfg)


class AgreementCal:
    """grouping tracker ID confidence (2026-11-30): the group agreement (mean same-player probability inside the track's
    group, or 1 - best probability to another group when alone), mapped to P(right) by isotonic regression fitted on the
    tuning clips. Features as GroupTracker.CONF_FEATS (inside, other, ...)."""

    def __init__(self, iso):
        self.iso = iso

    @staticmethod
    def raw(F):
        F = np.asarray(F, np.float64)
        return np.where(np.isnan(F[:, 0]), 1 - np.nan_to_num(F[:, 1]), F[:, 0])

    def predict_proba(self, F):
        p = np.clip(self.iso.predict(self.raw(F)), 0.0, 1.0)
        return np.c_[1 - p, p]


class NanSafe:
    """wraps a scikit-learn classifier so missing cues (NaN, e.g. an undecided track) become -1 (ID confidence models)"""

    def __init__(self, m):
        self.m = m

    def predict_proba(self, F):
        return self.m.predict_proba(np.nan_to_num(np.asarray(F, np.float64), nan=-1))
