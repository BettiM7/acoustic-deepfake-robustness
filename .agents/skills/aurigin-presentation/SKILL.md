---
name: aurigin-presentation
description: Create or revise the evidence-backed, visual-first PowerPoint presentation for the Aurigin acoustic augmentation internship assignment, using the Aurigin_project repository. Produce an animated editable PPTX, standalone PDF, reproducible figures and build scripts, speaker notes, and quality checks.
---

# Aurigin internship presentation

## Objective

Create an exceptional short scientific presentation for audio/DSP specialists evaluating the internship assignment. Demonstrate independent engineering judgment, command of signal processing, controlled experimentation, interpretation, and intellectual honesty. The deck is the primary submission and must stand alone without narration. Do not optimize for flattering results or marketing claims. Do not retrain or tune models just to improve the story.

Read `references/assignment.txt` (the assignment), `references/prior-review.md` (a previous repository review, not authoritative results), `references/story-and-evidence.md`, `references/design.md`, and `references/build-and-qa.md` before producing the deck. Follow explicit current user instructions if they supersede this skill. Resolve repository-relative paths from the actual project root, not the historical absolute paths in the review.

## Workflow (execute, not just propose)

1. Inspect the current repository, its instructions, git status, configs, source, dataset audit, experiment reports, score files, checkpoints, DSP benchmarks and existing figures. Establish what is supported by actual artifacts; run the existing non-destructive verifier if practical. Do not silently change experiment code, results, or repository history. Distinguish verified artifacts from rerunning training or inference. If data are missing, record the gap and proceed with supported material; ask only about material choices that cannot be inferred. Do not use old review numbers as a substitute for available raw results.
2. Build an evidence ledger with claim, source path and exact field/row or code symbol, units, aggregation, limitations and verification status. Resolve inconsistent numbers before publication; exclude unresolved claims or label them. Record git revision and dirty/untracked state without exposing private absolute paths.
3. Outline the narrative and map every assignment requirement to slides. Plan a message, main visual, minimal text, technical detail, evidence IDs and notes per slide. Choose slide count based on content, not a quota: avoid both fragmented one-fact slides and compressed dashboards. Aim for roughly 10–15 substantive slides as a planning heuristic, adjust freely; use a compact appendix for secondary detail. Important methods, findings and limitations must be in the main deck. Merge related ideas if readable; split only when the reading burden warrants it.
4. Generate new, consistent scientific figures from verified data with Python (NumPy/SciPy/Matplotlib or the repository's stack). Use a reproducible plotting script, machine-readable plot data and vector outputs where feasible; see design and evidence rules. Use native PowerPoint vector elements for diagrams and annotations where practical. No generated images as experimental evidence. Use a custom visual system, not a default theme.
5. Implement the deck with a suitable available library (PptxGenJS or python-pptx are reasonable choices); use real native PowerPoint animations with tested timing or a reproducible OOXML post-process. Do not substitute GIFs or duplicate slides for native object animations. Follow the animation rules in the build reference. Retain editable titles, labels, diagrams and annotations wherever possible; embedded reproducible scientific plots can remain vector images rather than pretending to be editable charts.
6. Render every slide from the finished deck, create a PDF showing the complete final state, and inspect every slide at full size and in a contact sheet. Check exact evidence, readability, crop/overflow/overlap, consistent chart scales, fonts, animation integrity and notes. Iterate fixes and rerender. Use the included `scripts/check_pptx.py` as one structural gate, not proof of rendering quality or animation playback.
7. Deliver the deck, PDF, build source, figure source/data/assets, notes, evidence ledger, verification and QA reports, and reproduction instructions. Provide a brief review of findings, limitations, and anything not validated. Never claim PowerPoint playback was tested unless actual slideshow playback was observed. Do not send email, publish a repo, or push changes without authorization.

## Non-negotiables

- Answer the research question with bounded evidence; not a universal claim. Show all six conditions and all available matched seeds, not just the best result.
- Distinguish ranking (EER) from operating-point decisions (clean-validation threshold). Make the clean-to-test shift visible rather than attributing everything to re-recording.
- Explain physical operations in time, frequency and phase, feature extraction choices, and measured runtime with measurement scope. Use precise equations and real plots as appropriate for expert readers.
- Make every slide readable without narration. Animations enhance, never gate, critical content. PDF has complete states. Do not hide caveats in notes alone.
- No made-up metrics, fake graphs, claims of causality from this experiment, invented data pairing, unsupported source independence or claims of statistical significance. No automatic research modifications or costly reruns without user consent.
- No generic AI deck aesthetics: no card grids, gradients, emoji, gratuitous iconography, stock microphone photos, buzzwords, or repeated template composition. Respect the design system.
