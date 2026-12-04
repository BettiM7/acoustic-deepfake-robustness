# Presentation

Interview deck built only from this repository's saved results (`runs/`, `reports/`,
`manifests/`, `configs/`). No figure or number is reused from any earlier presentation.

| File | What it is |
|---|---|
| `acoustic_augmentation_robustness.pptx` | Editable deck, 22 slides: 15 main (findings, design, four augmentation slides, features, shortcuts, one merged results slide with the post-hoc controls, replay's own cues, threshold, limitations, conclusion) and appendices A–G; speaker notes on every slide; native fade-ins on slides 3 and 13 |
| `acoustic_augmentation_robustness.pdf` | Reading copy, exported from Microsoft PowerPoint by hand (see below) |
| `notes.md` | Standalone copy of the speaker notes |
| `figures/make_figures.py` | Draws every figure from saved data; writes `figures/*.png` (220 dpi), the plotted values to `figures/data/*.csv` and `figures/figure_sources.json` |
| `build/build_deck.py` | Builds the PPTX with python-pptx; writes the ledger, motion plan and notes |
| `build/omml.py` | Native, editable Office Math equations (OMML) for python-pptx |
| `build/check_fit.py` | Estimates text fit and collisions with the Office font files |
| `build/motion_plan.json` | Every animated shape: slide, shape name and ID, effect, trigger, order, duration |
| `evidence/ledger.md` | Every number used on a slide, with the file it was read from |

## Rebuild

From the repository root, with the saved runs and reports present (raw audio is needed only
for the example-clip figures):

```bash
uv run --locked python presentation/figures/make_figures.py
```

```bash
uv run --no-project --with python-pptx==1.0.2 python presentation/build/build_deck.py
```

```bash
uv run --no-project --with python-pptx==1.0.2 --with fonttools --with pillow python presentation/build/check_fit.py presentation/acoustic_augmentation_robustness.pptx
```

The deck builder and fit check run in throwaway environments, so `uv.lock` is unchanged.
Both builds are deterministic; nothing is retrained or rescored. Export the PDF by opening
the PPTX in PowerPoint and saving as PDF. Scripted export through AppleScript hung, so it is
done by hand.

## Design

- **Fonts:** Baskerville Old Face (headings, statements), Aptos and Aptos SemiBold (body,
  labels, figure text), Consolas (commands), Cambria Math (equations). All ship with
  Microsoft Office on Mac and Windows. Heading and body fonts are theme fonts.
  - The first redesign used macOS system fonts (Baskerville, Helvetica Neue, Menlo).
    PowerPoint's PDF export replaced them with Baskerville Old Face, Arial and Calibri, so
    text wrapped and collided.
  - Baskerville Old Face has no italic, so no serif text is italic.
- **Colours** (in the theme): paper `F6F5F1`, ink `18252C`, secondary text `5B6C77`, rules
  `D5D9D7`, room/improvement teal `00817D`, noise/worse orange `B54C27`, grey `A4AFB3`,
  real `305F96`, fake `80519B`. Spectrograms use cividis.
  - The secondary text colour keeps roughly 5:1 contrast on small text.
- **No shadows.** The default theme's shadow effect style is emptied, and connectors carry
  no shape style.
- **Equations** are native OMML in Cambria Math. Each is stored with a plain-text fallback that
  shares the shape ID, as PowerPoint itself writes them, so a strict OOXML checker reports
  "duplicate shape IDs" on the equation slides.
  - Only equations that link an operation to its effect on the log-mel features are kept: one per
    augmentation slide (room as a filter across STFT frames, noise in log power, device as a
    per-band log offset). Opus has none: its error is measured, not modelled. The normalisation
    z-score and the paired ΔEER definition are plain text.
- **Augmentation slides (5–8)** share one layout: the measured figure and the operation with its
  equation, then four columns: why it was built this way; time, spectrum and phase effects; for
  the detector (expectation, then measured cue AUC and paired ΔEER); limits of the approximation.
- **Native objects:** the per-seed baseline EER chart on slide 2 and the appendix tables.
- **Figures are PNG only.** An SVG version with a PNG fallback was tried, but PowerPoint
  drew none of the SVG figures in its PDF export.
- **No custom slide layouts:** every slide is built on the blank layout.

## What was checked

- **Evidence:** every number on a slide is formatted from `evidence/ledger.md`, which
  `build_deck.py` reads from saved files at build time.
- **Fit:** `check_fit.py` reports no overflow, collision or wrapping table cell on the current
  deck. Its line height is calibrated on a PowerPoint PDF export.
- **PDF:** exported by hand from the current 22-slide PPTX in PowerPoint for Mac
  (4 December 2026). Earlier exports were rendered page by page and inspected; the problems
  found there (missing SVG figures, substituted fonts, text collisions, shadows on rules) were
  fixed in `build_deck.py`.
- The PDF also contains Calibri, but only in PowerPoint's invisible spoken-text layer for the
  equations.

## Not verified

- Slideshow playback of the fades.
- Rendering outside PowerPoint for Mac (Keynote, LibreOffice, PowerPoint for Windows).
