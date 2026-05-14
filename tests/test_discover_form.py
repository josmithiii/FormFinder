"""Unit tests for discover_form.py (Foote self-similarity song-form analysis)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import discover_form as df  # noqa: E402


# --------------------------------------------------------------------------
# checkerboard kernel
# --------------------------------------------------------------------------
def test_checkerboard_kernel_shape_and_signs() -> None:
    m = 8
    k = df.checkerboard_kernel(m)
    assert k.shape == (2 * m, 2 * m)
    # Quadrant sign pattern: +,- / -,+ around the centre.
    assert k[:m, :m].sum() > 0      # bottom-left positive
    assert k[m:, m:].sum() > 0      # top-right positive
    assert k[:m, m:].sum() < 0      # off-diagonal negative
    assert k[m:, :m].sum() < 0
    # Tapered to (near) zero at the corners.
    assert abs(k[0, 0]) < abs(k[m - 1, m - 1])


def test_checkerboard_kernel_zero_mean() -> None:
    # Equal coherence/anti-coherence weight -> a uniform region scores ~0.
    k = df.checkerboard_kernel(10)
    assert abs(k.sum()) < 1e-9


# --------------------------------------------------------------------------
# self-similarity matrix
# --------------------------------------------------------------------------
def test_self_similarity_matrix_properties() -> None:
    rng = np.random.default_rng(0)
    feat = rng.standard_normal((20, 6))
    feat /= np.linalg.norm(feat, axis=1, keepdims=True)
    s = df.self_similarity_matrix(feat)
    assert s.shape == (20, 20)
    np.testing.assert_allclose(s, s.T, atol=1e-12)        # symmetric
    np.testing.assert_allclose(np.diag(s), 1.0, atol=1e-9)  # self-similar
    assert s.min() >= -1.0 and s.max() <= 1.0


# --------------------------------------------------------------------------
# novelty score
# --------------------------------------------------------------------------
def test_novelty_peaks_at_block_boundary() -> None:
    # Two dissimilar halves -> S is block-diagonal -> novelty peaks at centre.
    n, half = 80, 40
    feat = np.zeros((n, 4))
    feat[:half, 0] = 1.0
    feat[half:, 1] = 1.0
    s = df.self_similarity_matrix(feat)
    nov = df.novelty_score(s, half_width=15)
    assert nov.max() == pytest.approx(1.0)
    peak = int(np.argmax(nov))
    assert abs(peak - half) <= 3        # peak near the true boundary
    assert nov[5] < 0.2 and nov[-5] < 0.2  # interior of each block is calm


# --------------------------------------------------------------------------
# boundary picking
# --------------------------------------------------------------------------
def test_pick_boundaries_includes_endpoints_and_respects_min_gap() -> None:
    nov = np.zeros(200)
    nov[50] = 1.0
    nov[120] = 1.0
    hop_s = 1.0  # 1 frame == 1 s, so MIN_SEGMENT_SECONDS frames is the gap
    bounds = df.pick_boundaries(nov, hop_s)
    assert bounds[0] == 0 and bounds[-1] == 200
    assert 50 in bounds and 120 in bounds
    gaps = np.diff(bounds)
    assert gaps.min() >= df.MIN_SEGMENT_SECONDS / hop_s


# --------------------------------------------------------------------------
# segment distance + clustering
# --------------------------------------------------------------------------
def test_segment_distance_zero_for_identical_blocks() -> None:
    # Pattern X Y X: segments 0 and 2 are identical, 1 differs.
    block = 30
    feat = np.zeros((3 * block, 4))
    feat[:block, 0] = 1.0
    feat[block:2 * block, 1] = 1.0
    feat[2 * block:, 0] = 1.0
    s = df.self_similarity_matrix(feat)
    bounds = np.array([0, block, 2 * block, 3 * block])
    dist = df.segment_distance_matrix(s, bounds)
    assert dist[0, 2] == pytest.approx(0.0, abs=1e-9)
    assert dist[0, 1] > 0.5
    np.testing.assert_allclose(dist, dist.T, atol=1e-12)


def test_cluster_segments_recovers_aba() -> None:
    dist = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ])
    letters = df.cluster_segments(dist)
    assert letters[0] == letters[2] != letters[1]
    assert letters[0] == "A"  # first cluster seen -> "A"


def test_cluster_segments_single() -> None:
    assert df.cluster_segments(np.zeros((1, 1))) == ["A"]


# --------------------------------------------------------------------------
# musical-label heuristics
# --------------------------------------------------------------------------
def test_assign_labels_intro_chorus_outro() -> None:
    # Letter form A B C B C D : B repeats most -> Chorus; A first -> Intro;
    # D last + unique -> Outro.
    letters = ["A", "B", "C", "B", "C", "D"]
    segs = []
    for i, ln in enumerate(letters):
        segs.append(df.Segment(index=i, start_s=i * 20.0, end_s=(i + 1) * 20.0,
                               letter=ln, energy=0.5 if ln == "B" else 0.2))
    df.assign_labels(segs, total_s=120.0)
    assert segs[0].label == "Intro"
    assert segs[1].label == "Chorus/Hook" and segs[3].label == "Chorus/Hook"
    assert segs[-1].label == "Outro"
    assert all(0.0 <= s.confidence <= 0.95 for s in segs)


# --------------------------------------------------------------------------
# end-to-end on a synthetic waveform
# --------------------------------------------------------------------------
def _tone(freq: float, dur: float, sr: int) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    return 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_analyze_end_to_end(tmp_path: Path) -> None:
    sr = df.SR
    # Build A B A: two identical tone sections around a contrasting one.
    a = _tone(220.0, 18.0, sr)
    b = _tone(660.0, 18.0, sr) + 0.3 * np.random.default_rng(1).standard_normal(
        int(18.0 * sr)).astype(np.float32)
    wav = np.concatenate([a, b, a])
    path = tmp_path / "synthetic.wav"
    sf.write(path, wav, sr)

    segments, meta = df.analyze(path)

    assert meta["file"] == "synthetic.wav"
    assert meta["duration_s"] == pytest.approx(54.0, abs=2.0)
    assert len(segments) >= 3
    # The first and last sections are the same tone -> same cluster letter.
    assert segments[0].letter == segments[-1].letter
    # A boundary should fall near each true transition (18 s, 36 s).
    starts = [s.start_s for s in segments]
    assert any(abs(x - 18.0) < 4.0 for x in starts)
    assert any(abs(x - 36.0) < 4.0 for x in starts)


def test_write_and_reparse_form(tmp_path: Path) -> None:
    segs = [
        df.Segment(0, 0.0, 20.0, "A", "Intro", 0.1, 0.7),
        df.Segment(1, 20.0, 40.0, "B", "Chorus/Hook", 0.4, 0.8),
    ]
    meta = {"file": "x.wav", "duration_s": 40.0, "frame_rate_hz": 5.0,
            "novelty_kernel_s": 10.0, "n_frames": 200, "n_segments": 2}
    out = tmp_path / "x.form"
    df.write_form(out, segs, meta)
    text = out.read_text()
    assert "# letter_form:      A B" in text
    data_rows = [ln for ln in text.splitlines() if not ln.startswith("#")]
    assert len(data_rows) == 2
    assert data_rows[0].split()[4] == "A"
    assert data_rows[1].split()[4] == "B"
