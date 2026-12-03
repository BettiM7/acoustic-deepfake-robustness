# Scientific narrative and evidence requirements

## Audience and framing

Audio engineering researchers. Assume knowledge of Fourier analysis, convolution, SNR and CNNs; focus on concrete implementation choices and consequences, not elementary tutorials. Use English. Lead with the question of generalization to unseen real-world audio. Explain what the experiment can answer, why the design is deliberately small, and what remains uncertain. Do not claim an internship outcome or present the work as a product pitch.

## Starting evidence (prior review; verify against repository)

Historical paths below are relative to repository root. The supplied review reports 4,000 balanced train clips, 1,000 balanced validation clips, 816 replay test clips (408 fake), 18 runs across six conditions and three seeds, and a ~103 KB baseline checkpoint. It reports verification of saved checkpoints, scores, thresholds and metrics, not repeated inference or retraining. Confirm actual counts, split definitions, score direction, model size meaning (checkpoint bytes vs parameters), seeds, and command used for verification. Check clean test counts separately.

| Condition | Mean replay EER (%) | Delta vs baseline (percentage points) |
|---|---:|---:|
| Baseline | 23.69 | — |
| Room | 19.28 | -4.41 |
| Noise | 37.99 | +14.30 |
| Device | 25.49 | +1.80 |
| Codec | 30.56 | +6.86 |
| Full chain | 31.54 | +7.84 |

Compute values and deltas again from full-precision source scores or metrics using the repository's actual conventions. Rounding displayed means may produce small differences. The review reports room improved and full chain worsened in all three matched seeds; verify that claim. Lower EER is better. Report mean of per-seed EERs, not pooled EER unless explicitly distinguished. Do not use these historical values if current verified artifacts differ. Never manufacture a distribution from aggregate EER.

Candidate source paths:
- `../../../../configs/experiment.toml`
- `../../../../reports/experiment/study_summary.md`
- `../../../../runs/experiment/seed_0/baseline/validation_metrics.json` and corresponding run scores/test metrics for all conditions/seeds
- `../../../../reports/data_dsp_report.md`
- `../../../../reports/dsp_benchmark.csv`
- `../../../../src/acoustic_deepfake_robustness/features.py`
- `../../../../src/acoustic_deepfake_robustness/workflow.py`
- `../../../../README.md`, `TODO.md`, actual verifier and dataset audit

Discover real filenames and schemas rather than assuming these paths are exhaustive. Do not invent missing records. Cite short relative paths or evidence IDs in unobtrusive slide footers and expand them in notes/ledger.

## Narrative beats, not mandatory slide breaks

| Beat | Main visual and essential detail |
|---|---|
| Opening | Research question and a restrained actual waveform/spectrogram or acoustic path diagram. Establish the test domain: physical speaker/microphone re-recording, not all real-world audio. |
| Experimental design | Dataset flow: FoR-2sec clean training/validation, six training conditions, tiny from-scratch CNN, FoR-rerec held-out test. Include actual counts/class balance, seeds, clean test reference, fixed factors, sampling/selection protocol, augmentation policy and unchanged evaluation. |
| Physical chain | Speaker filter → room convolution → additive noise → microphone filter → Opus (verify exact order and preprocessing). Use one deterministically selected clip to show how the signal changes. Distinguish separate device condition (speaker + microphone if verified) from full chain. Explain simplifications and what was not modeled. |
| Room | Real measured impulse response with time axis, optional actual energy decay curve (define normalization and integration), early/late arrivals if supported, convolution equation and H(f). Discuss temporal smearing, magnitude/phase effects and actual implementation (resampling, alignment, cropping, normalization). |
| Noise | Clean/noisy excerpt or aligned spectrograms from same clip, actual noise source and SNR policy, power-based scaling equation matching implementation, time/frequency effects and phase of the composite; do not describe additive noise as a deterministic phase filter. |
| Device | Actual filter magnitude and group-delay/phase plots, speaker/microphone distinction; actual filter type/order/band edges and assumptions. Show how filtering changes spectral energy and timing; do not claim measured hardware if filters are synthetic. |
| Codec | Clean vs decoded audio comparison, actual bitrate/settings, sample rate and length handling, lossy coding impact on spectrum, time and phase (not a simple LTI filter). Explain process overhead and distinguish measured execution time from signal latency. |
| Runtime | Horizontal log-scale dot plot or compact table with median ms per 2-second clip and scope. Historical medians: room 0.60; noise 0.075; device 0.79; codec 56.75; full 60.23. Verify hardware, repeats, warm-up and inclusion of two FFmpeg launches/pipe I/O. Do not sum separate medians as a claim about full-chain runtime. Can integrate small runtime annotations on DSP slides plus a concise summary. |
| Features/model | Waveform → STFT → power → mel filters → log → CNN. Actual 16 kHz, 25 ms / 10 ms, 80 × 197 reported; verify n_fft, padding/centering, mel range, log floor, normalization and frame-count calculation from code. Explain native sample rate/Nyquist, trade-offs in frequency vs temporal resolution, hop vs window, mel resolution and loss of explicit phase while retaining energy effects of reflections. Show actual model footprint and simplicity, not an architecture showcase. |
| Main results | Six condition means with all individual seed markers; optionally separate paired delta plot using seed-consistent markers. Label lower EER better and room/full chain findings; show non-improvements without minimizing them. Explain evaluation definition and seed count. Avoid significance language with three selected seeds. |
| Operating threshold | One identified representative baseline seed selected by a transparent rule (e.g. first configured seed, not most dramatic). Actual score distributions for clean validation, clean test, and replay test with identical score axes and fixed clean-validation threshold. Indicate real/fake score direction, normalized counts/density and bin choices. Include exact replay false-negative counts and other relevant fixed-threshold metrics verified across all seeds. Explain EER threshold sweep vs frozen validation operating point. |
| Interpretation | Explain what improved and what did not; plausible alignment of room augmentation with replay, noise/codec masking cues as hypotheses only. No causal mechanism proven. Clean test shift prevents attributing baseline failure uniquely to replay. Consider interaction of stages but do not claim untested ablation mechanisms. |
| Limitations and next test | Unverified clean/replay utterance pairing; unresolved source overlap. Consequences for paired comparisons and confirmatory claims. Compare conditions on same replay clips within a seed; not paired clean vs replay without evidence. Propose one or two focused next tests such as locked independent splits and threshold calibration on a separate development domain, not tuning on held-out replay test. |
| Close | Bounded direct answer to the assignment, strongest result and operational caveat. Repository link only if known/verified, with reproducibility pointer. |

Combine beats where they share a visual; a compact two-panel technical slide is preferable to separate shallow slides for closely related operations. Avoid turning every beat into a separate mandatory slide. Put secondary hyperparameters, full per-seed tables, benchmark protocol, exact equations and detailed caveats in appendix only if main coverage remains sufficient. No agenda or generic thank-you slide unless necessary.

## Formula guidance

Use notation consistent with actual code; these are examples, not assumed implementation. Explain symbols alongside figures, not long derivations.
- Room: y[n]=(x*h)[n]; H(e^{jω}) multiplies X(e^{jω}); phase/group delay only where meaningful.
- Noise: y=x+αv, α=sqrt(Px/Pv)·10^(-SNR_dB/20) for RMS/power convention if implementation matches. Check whether active-speech or full-clip power, zero-power handling, clipping/normalization differ.
- Device: H_total=H_spk H_mic for the isolated LTI cascade; intervening noise means the full chain is not simply a product applied to one input. Group delay τg=-dφ/dω (samples if ω rad/sample); units explicit.
- Features: log(ε+Σ_k M_mk |STFT(x)[t,k]|²), only if exact log-floor/log-base formula matches. Explain phase is discarded explicitly, not that phase changes have no impact on energy.
- EER: false-positive and false-negative rates equal at a threshold (or interpolated crossing); verify exact implementation. Threshold fixed on clean validation for deployment-like decision metrics; do not optimize on test. Show which class is positive and comparator.

## Scientific safeguards

Use plots with shared normalization/scales for comparisons; if normalization changes, label it. Save clip IDs or hashes, deterministic seed, parameters, sample alignment and plotting source. No cherry-picked example without stated selection. Do not confuse illustrative single-clip effects with measured distribution-wide mechanisms. A conceptual diagram must be labeled conceptual if it depicts unmeasured signals or geometry. Preserve negative findings and caveats. Do not imply external dataset identity independence or absence of leakage unless audited. Do not include optional diversity work unless it actually exists and is supported; if included, explain controlled factors. Do not add external scientific claims without appropriate source verification and citations.
