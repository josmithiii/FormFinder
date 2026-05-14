#!/usr/bin/env python3
"""Discover the structural form of popular-music audio.

This implements Jonathan Foote's self-similarity / audio-novelty method
(Foote, "Visualizing Music and Audio using Self-Similarity", ACM MM 1999;
Foote & Cooper, "Visualizing Musical Structure and Rhythm via Self-Similarity",
ICMC 2001; and the kernel-correlation novelty score reviewed in Unjung Nam,
"An Examination of Foote's Self-Similarity Method", 2001) and adds a
segment-clustering + heuristic-labelling stage to guess the song sections
(Intro, Verse, Pre-Chorus, Chorus/Hook, Bridge, Outro, ...).

Pipeline
--------
  1. Parameterize audio          -> per-frame feature vectors (MFCC + chroma)
  2. Self-similarity matrix S    -> cosine similarity between every frame pair
  3. Checkerboard-kernel novelty -> N(i): correlate a Gaussian-tapered
                                    checkerboard kernel along the diagonal of S
  4. Peak-pick N(i)              -> section boundaries
  5. Cluster segments            -> repeated sections share a letter (A,B,C,...)
  6. Heuristic musical labelling -> Intro / Verse / Pre-Chorus / Chorus / ...

Usage
-----
  python discover_form.py                 # process ./data/raw/*.wav
  python discover_form.py song.wav ...    # process specific files

Reads  ./data/raw/*.wav
Writes ./data/form/<name>.form
"""

from __future__ import annotations

import datetime as _dt
import sys
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from sklearn.cluster import AgglomerativeClustering

# --------------------------------------------------------------------------
# Analysis parameters.  Research code: tweak freely, no backward compatibility.
# --------------------------------------------------------------------------
SR = 22050                  # working sample rate (Hz)
FRAME_RATE = 5.0            # feature frames per second (Foote downsamples S)
N_MFCC = 20                 # MFCC coefficients (timbre)
KERNEL_SECONDS = 10.0       # checkerboard kernel width along the diagonal
MIN_SEGMENT_SECONDS = 8.0   # musical sections are rarely shorter than this
NOVELTY_PEAK_REL = 0.15     # peak must exceed this fraction of the novelty range
CLUSTER_DISTANCE = 0.30     # segment-distance threshold for "same section type"
DATA_RAW = Path("data/raw")
DATA_FORM = Path("data/form")


# ==========================================================================
# Step 1 -- audio parameterization
# ==========================================================================
def load_audio(path: Path) -> np.ndarray:
    """Load a .wav file as mono float audio at SR."""
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    if y.size == 0:
        print(f"*** {path}: empty audio file")
        sys.exit(1)
    return y


def compute_features(y: np.ndarray) -> tuple[np.ndarray, float]:
    """Parameterize audio into per-frame feature vectors.

    Returns (features, hop_seconds), features shape (n_frames, n_dim).

    Following Foote we use MFCCs (coarse spectral shape / timbre); we also
    stack chroma so that harmonic change/repetition drives the similarity
    matrix as well as timbre.  Each feature dimension is z-scored across
    time, then every frame vector is L2-normalized so the dot product equals
    the cosine similarity.
    """
    hop = int(round(SR / FRAME_RATE))

    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, hop_length=hop)
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=hop)
    # Smooth chroma over time -- harmony changes slower than the frame rate.
    chroma = median_filter(chroma, size=(1, 9))

    feat = np.vstack([mfcc, chroma]).T          # (n_frames, n_dim)
    feat = median_filter(feat, size=(3, 1))     # suppress frame-level jitter

    # z-score each dimension (fail fast if a dimension is degenerate).
    mu = feat.mean(axis=0, keepdims=True)
    sd = feat.std(axis=0, keepdims=True)
    if np.any(sd == 0.0):
        print("*** degenerate feature dimension (zero variance)")
        sys.exit(1)
    feat = (feat - mu) / sd

    # L2-normalize each frame so cosine similarity == dot product.
    norm = np.linalg.norm(feat, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    feat = feat / norm

    return feat, hop / SR


# ==========================================================================
# Step 2 -- self-similarity matrix
# ==========================================================================
def self_similarity_matrix(feat: np.ndarray) -> np.ndarray:
    """Cosine self-similarity matrix S[i, j] for L2-normalized frame vectors."""
    s = feat @ feat.T
    return np.clip(s, -1.0, 1.0)


# ==========================================================================
# Step 3 -- checkerboard-kernel novelty score
# ==========================================================================
def checkerboard_kernel(half_width: int) -> np.ndarray:
    """Gaussian-tapered checkerboard kernel of size (2*half_width, 2*half_width).

    The kernel is the product of a radial Gaussian taper (avoids edge
    artifacts, per Foote) and the +/-/-/+ checkerboard sign pattern.  Sliding
    it down the diagonal of S yields a high value exactly where the audio on
    the two sides of the centre is each self-similar but mutually dissimilar.
    """
    m = half_width
    axis = np.arange(-m, m) + 0.5            # avoid a zero on the centre line
    x, j = np.meshgrid(axis, axis)
    sigma = m / 2.0
    taper = np.exp(-(x ** 2 + j ** 2) / (2.0 * sigma ** 2))
    sign = np.sign(x) * np.sign(j)
    kernel = taper * sign
    # Normalize so the novelty score is roughly scale-independent.
    kernel /= np.abs(kernel).sum()
    return kernel


def novelty_score(s: np.ndarray, half_width: int) -> np.ndarray:
    """Correlate the checkerboard kernel along the diagonal of S -> N(i)."""
    n = s.shape[0]
    kernel = checkerboard_kernel(half_width)
    # Zero-pad S so the kernel is defined at the signal edges.
    padded = np.pad(s, half_width, mode="constant")
    nov = np.zeros(n)
    for i in range(n):
        window = padded[i:i + 2 * half_width, i:i + 2 * half_width]
        nov[i] = np.sum(window * kernel)
    nov = np.maximum(nov, 0.0)               # boundaries are positive peaks
    if nov.max() > 0.0:
        nov /= nov.max()
    return nov


# ==========================================================================
# Step 4 -- peak picking -> section boundaries
# ==========================================================================
def pick_boundaries(nov: np.ndarray, hop_s: float) -> np.ndarray:
    """Pick novelty peaks as section boundary frame indices.

    Returns boundary frame indices including 0 and n (so consecutive pairs
    delimit segments).  Peaks must be a local maximum, exceed a relative
    threshold, and respect a minimum inter-boundary spacing.
    """
    n = nov.size
    min_gap = max(1, int(round(MIN_SEGMENT_SECONDS / hop_s)))

    local_max = nov >= maximum_filter1d(nov, size=2 * min_gap + 1)
    candidates = np.flatnonzero(local_max & (nov > NOVELTY_PEAK_REL))

    # Greedily enforce the minimum-gap spacing, strongest peak first.
    chosen: list[int] = []
    for idx in candidates[np.argsort(nov[candidates])[::-1]]:
        if all(abs(idx - c) >= min_gap for c in chosen):
            chosen.append(int(idx))
    chosen.sort()

    bounds = [0] + chosen + [n]
    # Drop a boundary if it would create a sub-minimum segment at the edges.
    bounds = _merge_short_edges(bounds, min_gap)
    return np.array(sorted(set(bounds)))


def _merge_short_edges(bounds: list[int], min_gap: int) -> list[int]:
    """Remove interior boundaries that leave a too-short first/last segment."""
    bounds = list(bounds)
    while len(bounds) > 2 and bounds[1] - bounds[0] < min_gap:
        del bounds[1]
    while len(bounds) > 2 and bounds[-1] - bounds[-2] < min_gap:
        del bounds[-2]
    return bounds


# ==========================================================================
# Step 5 -- segment clustering (repeated sections share a letter)
# ==========================================================================
@dataclass
class Segment:
    index: int
    start_s: float
    end_s: float
    letter: str = "?"
    label: str = "?"
    energy: float = 0.0
    confidence: float = 0.0

    @property
    def duration(self) -> float:
        return self.end_s - self.start_s


def segment_distance_matrix(s: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Distance between every pair of segments, from the similarity matrix S.

    The mean of S over the block (segment_i x segment_j) equals the dot
    product of the two segments' mean feature vectors (S itself is a matrix
    of frame-vector dot products).  So

        block[i, j]  = mu_i . mu_j
        dist[i, j]   = ||mu_i - mu_j||^2 = block[i,i] + block[j,j] - 2 block[i,j]

    is a proper (squared-Euclidean) distance in mean-feature space.  This is
    the Foote-style "compare similarity-matrix blocks" idea: bright off-
    diagonal blocks (small distance) mark repeated sections.
    """
    n = len(bounds) - 1
    block = np.zeros((n, n))
    for i, (a1, b1) in enumerate(zip(bounds[:-1], bounds[1:])):
        for j, (a2, b2) in enumerate(zip(bounds[:-1], bounds[1:])):
            block[i, j] = s[a1:b1, a2:b2].mean()
    diag = np.diag(block)
    dist = diag[:, None] + diag[None, :] - 2.0 * block
    return np.maximum(dist, 0.0)


def cluster_segments(dist: np.ndarray) -> list[str]:
    """Cluster segments so repeated sections share a letter label.

    Agglomerative clustering on the precomputed segment-distance matrix with
    a distance threshold; the number of section *types* is unknown a priori,
    so we threshold rather than fix k.  Letters are assigned A, B, C, ... in
    order of first appearance.
    """
    n = len(dist)
    if n == 1:
        return ["A"]

    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=CLUSTER_DISTANCE,
    )
    raw = model.fit_predict(dist)

    # Relabel clusters as letters in order of first appearance.
    order: dict[int, str] = {}
    letters = []
    for c in raw:
        if c not in order:
            order[c] = chr(ord("A") + len(order))
        letters.append(order[c])
    return letters


# ==========================================================================
# Step 6 -- heuristic musical labelling
# ==========================================================================
def assign_labels(segments: list[Segment], total_s: float) -> None:
    """Guess musical section names from structural letters + energy + position.

    These are heuristics grounded in common popular-song form (see the
    Wikipedia "Song structure" page): the most-repeated high-energy section
    is the Chorus/Hook; a recurring section that is not the chorus is a Verse;
    a recurring section sitting between Verse and Chorus is a Pre-Chorus; a
    one-off section late in the song is a Bridge; the opening/closing sections
    are Intro/Outro.  They are guesses, not ground truth -- a confidence value
    is recorded with each.
    """
    letters = [s.letter for s in segments]
    counts: dict[str, int] = {}
    for ln in letters:
        counts[ln] = counts.get(ln, 0) + 1

    mean_energy = {
        ln: float(np.mean([s.energy for s in segments if s.letter == ln]))
        for ln in counts
    }
    recurring = {ln for ln, c in counts.items() if c >= 2}

    # --- Chorus: most-repeated section, tie-broken by energy --------------
    chorus = None
    if recurring:
        chorus = max(recurring, key=lambda ln: (counts[ln], mean_energy[ln]))

    # --- Verse: the *other* most-repeated section ------------------------
    verse = None
    verse_pool = recurring - {chorus}
    if verse_pool:
        verse = max(verse_pool, key=lambda ln: counts[ln])

    # --- Pre-Chorus: recurring section that sits between Verse and Chorus -
    pre_chorus = None
    if verse is not None and chorus is not None:
        for prev, cur, nxt in zip(letters, letters[1:], letters[2:]):
            if prev == verse and nxt == chorus and cur in recurring and \
                    cur not in (verse, chorus):
                pre_chorus = cur
                break

    # --- assign per-segment ---------------------------------------------
    n = len(segments)
    for i, seg in enumerate(segments):
        ln = seg.letter
        is_first, is_last = (i == 0), (i == n - 1)
        late = seg.start_s > 0.55 * total_s

        if ln == chorus:
            seg.label, seg.confidence = "Chorus/Hook", 0.55 + 0.05 * counts[ln]
        elif ln == verse:
            seg.label, seg.confidence = "Verse", 0.6
        elif ln == pre_chorus:
            seg.label, seg.confidence = "Pre-Chorus", 0.5
        elif counts[ln] == 1:
            # one-off section: position decides the guess
            if is_first:
                seg.label, seg.confidence = "Intro", 0.7
            elif is_last:
                seg.label, seg.confidence = "Outro", 0.7
            elif late:
                seg.label, seg.confidence = "Bridge", 0.5
            else:
                seg.label, seg.confidence = "Interlude/Post-Chorus", 0.4
        else:
            # recurring but neither chorus nor verse: a secondary theme
            seg.label, seg.confidence = "Verse", 0.35

        # Position overrides for the very first / very last sections.
        if is_first and seg.label not in ("Intro", "Chorus/Hook"):
            if seg.energy < mean_energy.get(chorus, 1.0) * 0.85:
                seg.label, seg.confidence = "Intro", 0.45
        if is_last and counts[ln] == 1:
            seg.label = "Outro"

        seg.confidence = min(seg.confidence, 0.95)


# ==========================================================================
# Orchestration
# ==========================================================================
def analyze(path: Path) -> tuple[list[Segment], dict]:
    """Run the full pipeline on one .wav file."""
    y = load_audio(path)
    feat, hop_s = compute_features(y)
    n_frames = feat.shape[0]
    total_s = n_frames * hop_s

    half_width = max(2, int(round(KERNEL_SECONDS / hop_s / 2.0)))
    if 2 * half_width >= n_frames:
        print(f"*** {path.name}: audio too short for a {KERNEL_SECONDS}s kernel")
        sys.exit(1)

    s = self_similarity_matrix(feat)
    nov = novelty_score(s, half_width)
    bounds = pick_boundaries(nov, hop_s)

    dist = segment_distance_matrix(s, bounds)
    letters = cluster_segments(dist)

    # Per-frame RMS energy, averaged per segment (for labelling heuristics).
    hop = int(round(SR / FRAME_RATE))
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms = rms[:n_frames] if rms.size >= n_frames else np.pad(rms, (0, n_frames - rms.size))

    segments: list[Segment] = []
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        seg = Segment(
            index=i,
            start_s=a * hop_s,
            end_s=b * hop_s,
            letter=letters[i],
            energy=float(rms[a:b].mean()),
        )
        segments.append(seg)

    assign_labels(segments, total_s)

    meta = {
        "file": path.name,
        "duration_s": total_s,
        "frame_rate_hz": FRAME_RATE,
        "novelty_kernel_s": KERNEL_SECONDS,
        "n_frames": n_frames,
        "n_segments": len(segments),
    }
    return segments, meta


# ==========================================================================
# .form output
# ==========================================================================
def write_form(path: Path, segments: list[Segment], meta: dict) -> None:
    """Write a human-readable, easily-parsed .form file.

    Lines beginning with '#' are header/metadata; the remaining lines are a
    whitespace-delimited table, one row per detected section.
    """
    letter_form = " ".join(s.letter for s in segments)
    label_form = " -> ".join(s.label for s in segments)
    now = _dt.datetime.now().isoformat(timespec="seconds")

    lines = [
        "# Song form analysis -- Foote self-similarity / novelty method",
        f"# file:             {meta['file']}",
        f"# analyzed:         {now}",
        f"# duration_s:       {meta['duration_s']:.2f}",
        f"# frame_rate_hz:    {meta['frame_rate_hz']}",
        f"# novelty_kernel_s: {meta['novelty_kernel_s']}",
        f"# n_segments:       {meta['n_segments']}",
        f"# letter_form:      {letter_form}",
        f"# label_form:       {label_form}",
        "#",
        "# idx  start_s    end_s    dur_s  letter  label                  "
        "energy  conf",
    ]
    for s in segments:
        lines.append(
            f"{s.index:5d}  {s.start_s:7.2f}  {s.end_s:7.2f}  {s.duration:6.2f}"
            f"  {s.letter:>4s}    {s.label:<22s} {s.energy:6.3f}  "
            f"{s.confidence:4.2f}"
        )
    path.write_text("\n".join(lines) + "\n")


# ==========================================================================
# main
# ==========================================================================
def main(argv: list[str]) -> int:
    if argv:
        wavs = [Path(a) for a in argv]
    else:
        if not DATA_RAW.is_dir():
            print(f"*** input directory not found: {DATA_RAW}")
            return 1
        wavs = sorted(DATA_RAW.glob("*.wav"))

    if not wavs:
        print(f"*** no .wav files found in {DATA_RAW}")
        return 1

    DATA_FORM.mkdir(parents=True, exist_ok=True)

    for wav in wavs:
        if not wav.is_file():
            print(f"*** file not found: {wav}")
            return 1
        print(f"analyzing {wav.name} ...")
        segments, meta = analyze(wav)
        out = DATA_FORM / (wav.stem + ".form")
        write_form(out, segments, meta)
        print(f"  {meta['n_segments']} sections -> {out}")
        print(f"  form: {' -> '.join(s.label for s in segments)}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
