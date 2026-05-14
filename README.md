# FormFinder

Discover the structural form of popular-music audio -- Intro, Verse, Pre-Chorus,
Chorus/Hook, Bridge, Outro, etc. -- using Jonathan Foote's self-similarity /
audio-novelty method.

## Method

Implements the self-similarity / audio-novelty technique of Jonathan Foote
(see [References](#references)).

Pipeline (`discover_form.py`):

1. **Parameterize** -- per-frame MFCC + chroma feature vectors (z-scored,
   L2-normalized) at 5 Hz.
2. **Self-similarity matrix `S`** -- cosine similarity between every frame pair.
3. **Novelty score** -- correlate a Gaussian-tapered checkerboard kernel along
   the diagonal of `S`; peaks mark section boundaries.
4. **Cluster segments** -- distance `‖μᵢ − μⱼ‖²` derived from block-means of `S`;
   agglomerative clustering gives repeated sections a shared letter (A, B, C…).
5. **Heuristic musical labels** -- most-repeated section → Chorus/Hook, opening
   one-off → Intro, closing one-off → Outro, recurring non-chorus → Verse,
   recurring section between Verse and Chorus → Pre-Chorus, late one-off →
   Bridge. Each label carries a confidence value.

The **letter form** is the reliable Foote output (structural repetition); the
**musical labels** are position/energy heuristics and can be wrong on
non-standard song forms. See `Plan.md` for known limitations and extension ideas.

## Usage

```sh
make env     # one-time: create the uv environment (.venv) and install deps
make run     # analyze ./data/raw/*.wav -> ./data/form/*.form
make test    # run the unit test suite
make forms   # print the discovered form of each .form file
make help    # list all targets
```

Or directly:

```sh
.venv/bin/python discover_form.py            # all ./data/raw/*.wav
.venv/bin/python discover_form.py song.wav   # specific files
```

## Input / Output

- **Input:** `./data/raw/*.wav`
- **Output:** `./data/form/<name>.form` -- a commented header (`letter_form`,
  `label_form`, analysis parameters) followed by a whitespace-delimited table,
  one row per detected section: `idx start_s end_s dur_s letter label energy conf`.

## Layout

| Path                | Purpose                                            |
|---------------------|----------------------------------------------------|
| `discover_form.py`  | The analysis pipeline                              |
| `tests/`            | pytest unit tests                                  |
| `data/raw/`         | Input `.wav` files                                 |
| `data/form/`        | Output `.form` files (generated)                   |
| `Makefile`, `doit`  | Build / run entry points                           |
| `requirements.txt`  | Python dependencies (installed into `.venv`)       |
| `Plan.md`           | Limitations and extension ideas                    |
| `papers/`           | Citations for the source papers (PDFs not included)|

## References

1. J. Foote, "Visualizing Music and Audio using Self-Similarity,"
   *Proc. ACM Multimedia '99*, pp. 77–80, 1999.
   doi:[10.1145/319463.319472](https://doi.org/10.1145/319463.319472)
2. J. Foote and M. Cooper, "Visualizing Musical Structure and Rhythm via
   Self-Similarity," *Proc. ICMC*, 2001.
3. J. Foote and S. Uchihashi, "The Beat Spectrum: A New Approach to Rhythm
   Analysis," *Proc. IEEE ICME*, 2001.
4. U. Nam, "An Examination of Foote's Self-Similarity Method," course report,
   MUS 220D, CCRMA, Stanford University, 2001.

See `papers/README.md` for details. The PDFs are copyrighted and not
redistributed here.
