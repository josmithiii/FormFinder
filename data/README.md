# data/

- **`raw/`** — input audio. Put your `.wav` files here. `raw/*.wav` is
  git-ignored: audio recordings are often copyrighted and should not be
  committed.
- **`form/`** — analysis output. `discover_form.py` writes one `.form` file
  per input here. `form/*.form` is git-ignored (generated artifacts).

Both directories are kept in the repo (via this file) so the expected layout
is clear; their contents are not tracked.
