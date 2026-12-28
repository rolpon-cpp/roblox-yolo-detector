# Written by Claude Opus 5.6
"""CPU tests of the matching and identity rules. Run from the repository root with python -m unittest discover -s tests."""
import unittest

import numpy as np

from rblx_track.core import Tracks, load_config
from rblx_track.fast.botsort import FastBotSort
from rblx_track.fast.identity import IdentityCore
from rblx_track.keep_apart import KeepApart

EYE, SHAPE = np.eye(2, 3), (720, 1280, 3)
RULES = dict(still={}, alike={}, far={}, sway={}, first=0.5, cut=0.7)


def looks(n, dim=64, seed=0):
    e = np.random.RandomState(seed).randn(n, dim)
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)


def box(x, y, h=100.0, score=0.9):
    return [x, y, x + h / 2, y + h, score]


def matcher(**kw):
    return FastBotSort(proximity=0.05, appearance=0.9, buffer=30, **kw)


def ids(rows):
    return {int(r[7]): int(r[4]) for r in rows}


class Matching(unittest.TestCase):
    def test_fast_movement(self):
        for kw, kept in (({}, False), (RULES, True)):
            m, e = matcher(**kw), looks(1)
            for i in range(30):
                got = ids(m.update(np.array([box(100 + 90 * max(i - 20, 0), 300)], np.float32), e, EYE, SHAPE))
            self.assertEqual(got.get(0) == 1, kept)

    def test_camera_jerk(self):
        m, e = matcher(**RULES), looks(7)
        for i in range(13):
            d = np.array([78, -45]) * (i == 12)
            now = ids(m.update(np.array([box(100 + 150 * k + d[0], 300 + d[1], 26) for k in range(7)], np.float32), e, EYE, SHAPE))
            if i == 11:
                before = now
        self.assertEqual(now, before)

    def test_cut_to_another_character(self):
        m, e = matcher(**RULES), looks(2)
        for _ in range(20):
            m.update(np.array([box(580, 280)], np.float32), e[:1], EYE, SHAPE)
        got = ids(m.update(np.array([box(584, 282)], np.float32), e[1:], EYE, SHAPE, cut=True))
        self.assertNotEqual(got.get(0), 1)

    def test_broken_embedding(self):
        m, e = matcher(**RULES), looks(1)
        bad = e.copy()
        bad[0, 3] = np.nan
        for i in range(10):
            got = ids(m.update(np.array([box(100, 300)], np.float32), bad if i == 5 else e, EYE, SHAPE))
        self.assertEqual(got, {0: 1})


class Identity(unittest.TestCase):
    def test_settings_and_waiting(self):
        c = load_config("starfish_plus_120")
        self.assertTrue(c["identity_set"]["exclusive"]["as_shown"])
        self.assertEqual(Tracks.empty().waiting.shape, (0, 6))
        with self.assertRaises(ValueError):
            IdentityCore("starfish_plus_fast", background=False, exclusive={"nonsense": 1})

    def test_one_id_one_box(self):
        """a player leaves, then two characters with his look come in: his number goes to one of them only"""
        c = load_config("starfish_plus_120")
        core, e = IdentityCore("starfish_plus_fast", background=False, twins=None, **c["identity_set"]), looks(6, 512)
        seen = {}
        for i in range(260):
            who = [(k, k, 500 + 100 * k) for k in range(1, 6)] + ([(10, 0, 100)] if i < 150 else [(20, 0, 100), (21, 0, 300)] if i >= 170 else [])
            b = np.array([box(x, 300) for _, _, x in who], np.float32)
            rows = np.array([[*q[:4], raw, q[4], 0, j] for j, (q, (raw, _, _)) in enumerate(zip(b, who))], np.float64)
            raw, shown = core.update(i, i / 30, rows, b, e[[k for _, k, _ in who]])[:2]
            self.assertEqual(len(set(shown.tolist())), len(shown))
            if len(shown):
                seen[i] = dict(zip(raw.tolist(), shown.tolist()))
        old = seen[149][10]
        self.assertEqual([seen[259].get(20), seen[259].get(21)].count(old), 1)

    def test_keep_apart(self):
        k = KeepApart()
        a, b = box(100, 300), box(150, 300)
        for _ in range(15):
            k(np.array([a, b]), EYE)
        self.assertEqual(len(k(np.array([[100, 300, 200, 400, 0.9]]), EYE)[0]), 2)


if __name__ == "__main__":
    unittest.main()
