# Presentation

Interview deck built only from this repository's saved results (`runs/`, `reports/`,
`manifests/`, `configs/`). No figure or number is reused from any earlier presentation.

| File | What it is |
|---|---|
| `acoustic_augmentation_robustness.pptx` | Editable deck, 22 slides: 15 main (findings, design, four augmentation slides, features, shortcuts, one merged results slide with the post-hoc controls, replay's own cues, threshold, limitations, conclusion) and appendices A–G; speaker notes on every slide; native fade-ins on slides 3 and 13 |
| `acoustic_augmentation_robustness.pdf` | Reading copy, exported from Microsoft PowerPoint by hand (see below) |
| `notes.md` | Standalone copy of the speaker notes |
| `interview_prep.md` | Prepared answers: model-selection set, room on clean vs replay, Butterworth phase, next experiment |
| `figures/make_figures.py` | Draws every figure from saved data; writes `figures/*.png` (220 dpi), the plotted values to `figures/data/*.csv` and `figures/figure_sources.json` |
| `build/build_deck.py` | Builds the PPTX with python-pptx; writes the ledger, motion plan and notes |
| `build/omml.py` | Native, editable Office Math equations (OMML) for python-pptx |
| `build/check_fit.py` | Estimates text fit and collisions with the Office font files |
| `build/motion_plan.json` | Every animated shape: slide, shape name and ID, effect, trigger, order, duration |
| `evidence/ledger.md` | Every number used on a slide, with the file it was read from |
| `qa/` | Renders of the exported PDF pages, `contact_sheet.png`, `structure.json` |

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
  - The brief asked for Source Serif 4 / Inter / IBM Plex Mono. They were not installed, and
    downloading them was declined.
  - The first redesign used macOS system fonts (Baskerville, Helvetica Neue, Menlo).
    PowerPoint's PDF export replaced them with Baskerville Old Face, Arial and Calibri, so
    text wrapped and collided.
  - Baskerville Old Face has no italic, so no serif text is italic.
- **Colours** (in the theme): paper `F6F5F1`, ink `18252C`, secondary text `5B6C77`, rules
  `D5D9D7`, room/improvement teal `00817D`, noise/worse orange `B54C27`, grey `A4AFB3`,
  real `305F96`, fake `80519B`. Spectrograms use cividis.
  - The secondary text colour is darker than the brief's `647580`, to keep roughly 5:1
    contrast on small text.
- **No shadows.** The default theme's shadow effect style is emptied, and connectors carry
  no shape style.
- **Equations** are native OMML in Cambria Math. Each is stored with a plain-text fallback that
  shares the shape ID, as PowerPoint itself writes them. That is why `check_pptx.py` reports
  "duplicate shape IDs" on slides 5–8.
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

- **Review restructure (3 December 2026, after the mock-interviewer critique):**
  - Summary leads with what the data show: the validation → clean-test shift (with the reversed
    7.5 kHz cue), room as a generic regulariser (synthetic-RIR control), replay's own level and
    clipping cues, noise as an unexplained negative.
  - The EER-bar, paired-ΔEER and interpretation slides are replaced by one results slide
    (`delta_all.png`: main conditions and the post-hoc controls in one figure) and a new slide on
    replay's own cues (`replay_cues.png`). Runtime and spectral realism moved to appendices D and B.
  - Slide 7 states that 2nd-order filters cannot make replay's dip or notch, so "mixed" is
    expected; slide 8 states why Opus should show no replay effect; slide 13 is retitled.
  - New post-hoc descriptive inputs: `reports/exploratory/split_shift/` and
    `reports/exploratory/noise_diagnostics/`.
  - `check_fit.py` reports no problems. **Not yet exported to PDF or rendered**; the included PDF
    and `qa/` renders predate this revision.

- **Critique revision (3 December 2026):** the deck now carries the post-hoc results and the
  fixes recorded after the external critique.
  - Summary (slide 2) leads with the clean validation → clean test drop, shown per seed, and
    states that the protocol was frozen before scoring.
  - The editorial and threshold slides are merged into one, "The protocol could not select a
    threshold" (slide 14), with the next-time fix (a harder validation set).
  - Paired-delta slide (13): mixed-sign rows greyed, with the mean and the number of agreeing
    seeds printed.
  - Device slide (7) and spectral slide (15) explain why the device proxy cannot reproduce
    replay's mid-band dip or 7 kHz notch, and why fitting to replay is not done.
  - Shortcut slide (11) states that no augmentation targets the test-only preprocessing shift
    (level, clipping, padding).
  - New post-hoc slides, labelled as designed after scoring: input sensitivity (16, figure
    `input_sensitivity.png`) and three training controls (17, `exploratory_controls.png`).
  - The interpretation, limitations, conclusion and appendix A/C slides are updated to the
    post-hoc results; appendix A gains a replay − clean EER column.
  - `check_fit.py` reports no problems. `check_pptx.py` reports the same items as before the
    revision: the equation ID pairs and one box overlap on slide 4.
  - Exported to PDF and rendered page by page (`qa/`, 23 pages): every figure renders; the PDF
    embeds Aptos, Aptos SemiBold, Baskerville Old Face, Cambria Math and Calibri (the
    equations' spoken-text layer only); no text collides.
  - **Fixed after that export, not yet re-exported:** a table of mean EERs filling the empty
    space under the figure on slide 17, two lines ending in a single orphaned word (slides 14 and
    20), and the post-hoc line on slide 23 moved up under the columns. The included PDF predates
    these four fixes.

- **Technical-depth revision (3 December 2026):** slides 5–8 rewritten and their four figures
  redrawn at slide size (room: decay and transfer magnitude only; Opus: 12 kbps − clean
  difference spectrogram); equations pruned on slides 10 and 13. `check_fit.py` reports no
  problems.
  - Follow-up the same day: hand-made layout fixes in PowerPoint (equation positions and widths on
    slides 5–7, a removed sentence on slide 8) were carried into `build_deck.py`; slides 5–8 cut to
    short phrases with the detail in the speaker notes; no first person in slide text (speaker
    notes keep it); the sources-and-reproduction appendix dropped.
  - **Not yet exported to PDF** after the follow-up; the `qa/` renders predate both changes.

- **Follow-up results (4 December 2026):** the post-hoc follow-up runs (`reports/followup/`) are
  folded into existing slides, with no new slide: one line each on slides 2 (0–7 kHz baseline), 11
  (room + device / room + Opus), 12 (level-normalised baseline), 14 (next tests) and 15, plus the
  speaker notes. `check_fit.py` reports no problems.
  - Title slide edited by hand in PowerPoint (kicker removed, author line filled in); the same
    edit is now in `build_deck.py`. Slide 6 and its notes were then patched in the saved PPTX
    (and in `build_deck.py`) after a noise listening check
    (`reports/exploratory/noise_listening/`); `check_fit.py` reports no problems.
    PDF re-exported by hand after that patch (4 December 2026, 22 pages). The `qa/` renders and `contact_sheet.png` still
    show the earlier 23-slide version.

- **Rendering:** two PowerPoint PDF exports were rendered page by page and inspected
  (`qa/`).
  - **First export:** found missing SVG figures on nine slides, substituted fonts, text
    collisions on slides 5, 7 and 8, an appendix table running into the footer, rules under
    merged headers covering only one column, and shadows on rules. All were fixed.
  - **Second export:** every figure renders; the PDF embeds Aptos, Aptos SemiBold,
    Baskerville Old Face, Consolas and Cambria Math; no text collides.
  - **Fixed after the second export, not yet re-exported:** the two figure legends that
    touched plot content (slides 11 and 16), and a wrapped arrow in the slide 11 caption.
    The included PDF predates these three fixes.
  - The PDF also contains Calibri, but only in PowerPoint's invisible spoken-text layer for
    the equations.
- **Fit:** `check_fit.py` reports no overflow, collision or wrapping table cell. Its line
  height is calibrated on that export. It flagged the collisions seen there, except one it
  missed until the calibration was added.
- **Structure:** `check_pptx.py --expect-motion --require-notes`:
  - 23 slides, notes on all of them, 6 animated shapes with valid targets (run on the earlier
    23-slide deck; not rerun on the current 22-slide deck).
  - Errors: only the equation ID pairs.
  - Warnings: one overlap of box bounds on slide 4, where the text itself does not collide.
- **Evidence:** every number on a slide is formatted from `evidence/ledger.md`, which
  `build_deck.py` reads from saved files at build time.

## Not verified

- Slideshow playback of the fades.
- Rendering outside PowerPoint for Mac (Keynote, LibreOffice, PowerPoint for Windows).
