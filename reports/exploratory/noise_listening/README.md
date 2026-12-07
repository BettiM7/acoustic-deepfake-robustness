# Noise listening check (post hoc)

The last open item of the noise diagnostics (`../noise_diagnostics/summary.md`). The automated
checks found no pipeline bug; this check is done by ear, so it covers what they cannot:
whether the mixes sound like what the protocol says they are.

The audio is local and not tracked (`data/` is git-ignored), so these links work only on this
machine. Use headphones at a fixed volume, and don't change the volume between files. Write what you hear in
`notes.csv` (one row per item, with a short comment for anything other than "ok").

## A. Clean vs 10 dB mixes (6 training clips)

These were written by `scripts/noise_diagnostics.py` at 10 dB, the noisiest end of the 10–30 dB
range. Play each clean file, then its noisy version.

| Item | Clean | Noisy (10 dB) | Noise file used |
|---|---|---|---|
| real1 | [real1_clean](../../../data/listening/noise/real1_clean.wav) | [real1_noise10db](../../../data/listening/noise/real1_noise10db.wav) | 0841 |
| real2 | [real2_clean](../../../data/listening/noise/real2_clean.wav) | [real2_noise10db](../../../data/listening/noise/real2_noise10db.wav) | 0667 |
| real3 | [real3_clean](../../../data/listening/noise/real3_clean.wav) | [real3_noise10db](../../../data/listening/noise/real3_noise10db.wav) | 0431 |
| fake1 | [fake1_clean](../../../data/listening/noise/fake1_clean.wav) | [fake1_noise10db](../../../data/listening/noise/fake1_noise10db.wav) | 0275 |
| fake2 | [fake2_clean](../../../data/listening/noise/fake2_clean.wav) | [fake2_noise10db](../../../data/listening/noise/fake2_noise10db.wav) | 0145 |
| fake3 | [fake3_clean](../../../data/listening/noise/fake3_clean.wav) | [fake3_noise10db](../../../data/listening/noise/fake3_noise10db.wav) | 0431 |

For each pair, check:
1. **Alignment:** the speech starts and ends at the same moment in both. Noise should not shift
   the speech, since mixing is plain addition.
2. **Level:** the speech is about as loud in both. The noise is added on top; the speech is
   not turned down, except by the 0.99 peak ceiling on rare loud mixes.
3. **SNR plausibility:** speech clearly dominates but the noise is obvious. 10 dB should sound
   like a noisy room, not like noise with faint speech in it.
4. **Artefacts:** no clicks, dropouts, distortion or a hard noise onset/offset inside the
   2 s, and noise is present for the whole clip. In fake2, listen for a seam: its noise file
   (0145) is only 2.9 s long, so it is looped from a random offset, and the wrap-around can
   fall inside the clip.
5. **Real vs fake:** the noise sounds the same kind and amount on real and fake clips. Compare
   real3 with fake3, which use the same noise file (0431). This is the check that matters most.
   The noise stage must be label-independent.
6. **Clean fakes:** note anything about the fakes themselves, such as a muffled or "MP3" top end
   or a metallic quality. Most training fakes went through MP3 and have almost no energy above
   7.5 kHz. Noise fills that band, which may be audible as extra hiss on fakes.

## B. Noise files flagged by the automated measures

The heuristics flagged these as periodic or tonal. The pool is meant to be speech-free
background noise. Listen to the first ~20 s of each raw file.

| File | Why flagged | Listen |
|---|---|---|
| 0184 | 93% of loud frames strongly periodic; tonal peak 24 dB | [0184](../../../data/musan/noise/free-sound/noise-free-sound-0184.wav) |
| 0248 | 90% periodic frames | [0248](../../../data/musan/noise/free-sound/noise-free-sound-0248.wav) |
| 0145 | 50% periodic; also used in fake2 above | [0145](../../../data/musan/noise/free-sound/noise-free-sound-0145.wav) |
| 0824 | strongest tonal peak (27.5 dB) | [0824](../../../data/musan/noise/free-sound/noise-free-sound-0824.wav) |
| 0494 | tonal peak 27.2 dB, 41% periodic | [0494](../../../data/musan/noise/free-sound/noise-free-sound-0494.wav) |

For each file, check:
1. **Speech or singing:** any voice, even distant or babble, should be noted. Voice in the
   noise pool would be a protocol problem, because it adds human speech to fake clips.
2. **Music or tones:** a hum, whistle, engine note or melody. Tonal noise is allowed, but
   note it. It is narrow-band and does not mask speech the way broadband noise does.
3. **What it is:** one or two words (fan, traffic, rain, machine...).

## C. Near-duplicate noise files

`0671` and `0840` are both in the pool of 37. Their decoded samples differ by at most 2 LSB
(correlation 0.99999999), so they are effectively the same recording. Confirm by ear that they
sound identical:
[0671](../../../data/musan/noise/free-sound/noise-free-sound-0671.wav),
[0840](../../../data/musan/noise/free-sound/noise-free-sound-0840.wav).
If confirmed, the pool is 36 distinct recordings, and one of them is drawn twice as often. That
is a minor wording correction ("37 noise files, 36 distinct"), not a reason to retrain.

## How to read the outcome

- All ok: record "listening found no problem" in the noise diagnostics.
- Voice in a flagged file, or noise that sounds different on real and fake clips: report it
  as a finding and a limitation. Do not retrain under the main protocol. Any rerun without
  those files would be another post-hoc control under its own freeze.

## Outcome (2026-12-04)

- **A. Clean vs 10 dB pairs.** All six pairs passed every check: alignment, speech level,
  plausible SNR, no artefacts or seam, and the same kind and amount of noise on real3 and
  fake3, which share a noise file. No sign that the noise stage behaves differently by label.

Per-item notes are in `notes.csv`.

- **B. Flagged files.** 0184 has no speech: birdsong and distant cars. The birdsong explains its
  periodicity flag. 0248, 0145 and 0824 also have no audible speech. **0494 has distant voices and children screaming
  in the background.** This contradicts the original "all 37 speech-free" listening review
  (`reports/dsp/README.md`).
- **How much 0494 was used** (counted from the saved per-epoch augmentation logs of every
  noise-using run: `noise`, `full`, `noise_lowpass`, three seeds each). It was drawn for 2.67–2.79% of
  noised clip-epochs, the expected 1/37 = 2.70%. Draws were balanced between labels, e.g.
  `noise` seed 0: 544 real, 549 fake. With the 50% gate, about 1.4% of all training
  clip-epochs in those runs contain it, at 10–30 dB below the speech, and the babble is
  distant within the recording.
- **Effect on the noise model:** at 15 dB on validation clips, the seed-0 noise model's EER with
  0494 was 3.0%, against a per-file median of 4.0% (`../noise_diagnostics/validation_by_noise_file.csv`).
  It is not an outlier.
- **Reading.** Faint human babble is mixed into some fake training clips, so the
  "speech-free so labels hold" premise is slightly violated. Because it is rare, faint and
  balanced across labels, it is very unlikely to explain the noise result (+18.1 pp replay
  EER, consistent in all seeds). This is a judgement, not a test, and is reported as a
  limitation. The frozen asset manifest and runs are unchanged, and nothing is retrained.
- **C. 0671 / 0840.** Both are airplane-cabin noise. Being broadband, they cannot be told apart
  by ear. The sample comparison (at most 2 LSB difference, correlation 0.99999999) stands, so
  they are treated as one recording drawn twice as often: 37 files, 36 distinct recordings.
