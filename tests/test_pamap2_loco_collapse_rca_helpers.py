"""Unit tests for loco-collapse RCA helpers (no MPS / no checkpoints)."""

from __future__ import annotations

import numpy as np

from scripts.diagnose_pamap2_loco_collapse_rca import (
    attractor_summary,
    confusion_counts,
    true_class_destinations,
)


def test_confusion_counts_shape():
    yt = np.array([0, 1, 1, 2])
    yp = np.array([0, 1, 2, 2])
    cm = confusion_counts(yt, yp, n_classes=3)
    assert cm.shape == (3, 3)
    assert cm[1, 1] == 1
    assert cm[1, 2] == 1


def test_walk_destinations_count_running():
    yt = np.array([3, 3, 3, 3])  # walking
    yp = np.array([4, 4, 3, 6])  # run, run, walk, nordic
    dest = true_class_destinations(yt, yp, true_class=3, n_classes=12)
    assert dest[4] == 2
    assert dest[3] == 1
    assert dest[6] == 1


def test_attractor_flags_running_dominant():
    yt = np.arange(12)
    yp = np.array([4] * 12)
    s = attractor_summary(yt, yp, spike_sums=np.ones(12) * 100.0, running_index=4)
    assert s["predicted_mode_class"] == 4
    assert s["frac_predicted_running"] == 1.0
