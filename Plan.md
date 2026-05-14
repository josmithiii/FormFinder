# FormFinder — Plan & Extension Ideas

## What exists now (`discover_form.py`)

A faithful implementation of Jonathan Foote's self-similarity / audio-novelty
method (Foote 1999; Foote & Cooper 2001; reviewed in Unjung Nam 2001), extended
with a segment-clustering + heuristic-labelling stage:

1. **Parameterize** audio → per-frame MFCC + chroma feature vectors
   (z-scored, L2-normalized) at 5 Hz.
2. **Self-similarity matrix** `S` — cosine similarity of every frame pair.
3. **Novelty score** — correlate a Gaussian-tapered checkerboard kernel along
   the diagonal of `S`; peaks = section boundaries.
4. **Cluster segments** — distance between segments = `||μ_i − μ_j||²` derived
   from the mean of `S` over each block; agglomerative clustering assigns
   repeated sections a shared letter (A, B, C, …).
5. **Heuristic musical labels** — most-repeated section → Chorus/Hook, opening
   one-off → Intro, closing one-off → Outro, recurring non-chorus → Verse,
   recurring section between Verse and Chorus → Pre-Chorus, late one-off →
   Bridge, etc. Each carries a confidence value.

Output: `./data/form/<name>.form` — commented header + whitespace table.

## Known limitations (honest accounting)

- **Labels are guesses.** The *letter form* (structural repetition) is the
  reliable Foote output; the musical names are position/energy heuristics and
  can be wrong, especially for non-standard song forms.
- **Under-segmentation** in harmonically uniform passages (e.g. the second half
  of "Let It Be" stays one 40 s block) — the checkerboard kernel sees no
  novelty where the audio genuinely does not change much.
- **Timbral arc bias.** MFCC means drift as instrumentation builds over a song,
  so a late chorus can look unlike an early one.
- Parameters (`KERNEL_SECONDS`, `MIN_SEGMENT_SECONDS`, `CLUSTER_DISTANCE`,
  `FRAME_RATE`) were hand-tuned on one file; they are global constants.

## Extension ideas

### Signal / feature improvements
- **Beat-synchronous features** — track beats (librosa) and average features
  per beat/bar; makes `S` tempo-aware and segments fall on musical boundaries.
- **Multiple feature streams** — separate `S` matrices for timbre (MFCC),
  harmony (chroma/CENS), and rhythm; fuse novelty curves. Foote & Cooper's
  later work does exactly this.
- **Recurrence-plot / path enhancement** — diagonal-stripe enhancement of `S`
  (median filtering along diagonals) to expose repeated *sequences*, then use
  the structure-feature / Laplacian-eigenmap approach (McFee & Ellis) for
  cleaner segment clustering than block means.
- **CENS / transposition-invariant chroma** so a chorus that modulates up a
  semitone still matches earlier choruses.

### Structure / labelling improvements
- **Beat spectrum & beat spectrogram** (Foote & Uchihashi) — add tempo and
  time-signature estimation; the papers describe both. Write tempo into `.form`.
- **Hierarchical segmentation** — multiple kernel widths → nested structure
  (phrase ⊂ section ⊂ part) instead of one flat list.
- **Adaptive boundary count** — pick the number of boundaries by a novelty-curve
  information criterion rather than a fixed threshold.
- **Smarter labelling** — model the canonical grammar from the Wikipedia
  "Song structure" page (Intro→Verse→Pre-Chorus→Chorus→…→Bridge→Chorus→Outro)
  and do a sequence alignment / HMM decode of the letter form against it,
  instead of independent per-segment heuristics.
- **Lyrics / vocal-activity detection** — instrumental vs sung sections sharpens
  Intro / Interlude / Solo / Outro vs Verse / Chorus distinctions.
- **Loudness & spectral-flux cues** — choruses are usually louder/brighter;
  fold these into the chorus heuristic with a real classifier.

### Engineering
- Per-file or CLI-overridable parameters; a small parameter sweep / grid search
  with a labelled validation set (e.g. SALAMI, Harmonix Set).
- Quantitative evaluation: boundary hit-rate (±0.5 s / ±3 s), pairwise/F-measure
  for the clustering, against reference annotations.
- Visualization output: render `S`, the novelty curve, and the segmentation as
  a PNG next to each `.form` file (the papers are fundamentally about
  *visualizing* structure).
- Optional JSON `.form` variant for programmatic consumers; keep the readable
  text form as default.
- Batch parallelism over `./data/raw/*.wav`.
