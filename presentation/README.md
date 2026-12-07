# Presentation

Interview deck. Every number and figure in it comes from this repository's saved results
(`runs/`, `reports/`, `manifests/`, `configs/`).

| File | What it is |
|---|---|
| `acoustic_augmentation_robustness.pptx` | The deck: 15 main slides and appendices A–F, with speaker notes on every slide |
| `acoustic_augmentation_robustness.pdf` | Reading copy of the deck |
| `technical_notes.pdf` | Companion to the deck: the same sections in more detail, with every number per seed and the data file behind each table |
| `figures/make_figures.py` | Draws the figures from saved data; writes `figures/*.png`, the plotted values to `figures/data/*.csv` and `figures/figure_sources.json` |

To redraw the figures from the saved runs and reports (raw audio is needed only for the
example-clip figures):

```bash
uv run --locked python presentation/figures/make_figures.py
```
