# Augmentation assets vs their dataset sources (post hoc)

A check, made on 2026-12-07 after all main, post-hoc and follow-up results, of whether the
BUT ReverbDB and MUSAN papers or their distributed metadata contain anything that explains the
results. It changes no protocol choice and no reported number. The measurements come from
`scripts/describe_augmentation_sources.py`, which writes `rir_metadata.csv`,
`noise_bandwidth.csv` and `summary.json` in this folder. The papers were read in their arXiv
HTML versions (BUT: 1811.06795v2; MUSAN: 1510.08484v1). The metadata files are the
`read_me.txt`, `mic_meta.txt` and `env_meta.txt` from BUT ReverbDB and MUSAN's `README` and
`noise/free-sound/ANNOTATIONS`.

**Short answer:** neither source explains the two open results, the validation → clean-test
drop and the harm from noise augmentation. The sources support the synthetic-room reading,
point to an untested noise alternative, and make two existing caveats more precise.

## BUT ReverbDB (Szöke et al., IEEE JSTSP 2019)

1. **Real vs simulated RIRs.** In the authors' speech recognition tests (AMI, trained on
   close-talk, tested on a distant microphone), real and simulated RIRs performed about the
   same. Sec. VI-F says the comparison "shows no clear winner" and that the two "seem to be
   complementary". This fits the post-hoc `synthetic_room` result here (no consistent
   difference from measured RIRs). It is a different task and data, so it is context, not
   confirmation. The paper's conclusion (Sec. VII) reports real RIRs as clearly better in a
   different experiment (Sec. V, re-transmitted test data).
2. **Noise recorded in the room.** In Sec. V, convolution alone left a gap to speech that was
   physically re-transmitted in the same rooms; adding background noise recorded there
   closed it for their measured (ESS) responses. The authors conclude that retransmission
   "can be substituted with RIR estimation and noise recording". (The Table IV caption's
   sign convention contradicts its text, so only the direction stated in the text is used
   here.) This contrasts with the MUSAN noise result here, but the setups differ: their
   noise was each room's own background at its real level, while ours is MUSAN at a chosen
   10–30 dB SNR. Every BUT RIR folder also contains such a background recording (`silence/`;
   room background 34–38 dBA in `env_meta.txt` where given). It was not used. Whether matched
   room noise would behave differently was **not tested**; this is a hypothesis.
3. **One loudspeaker, one microphone channel.** By the directory layout in `read_me.txt`
   (`PLACE/MIC_SETUP/SPK_SETUP/MIC_ID/RIR`), all 16 selected responses use microphone
   channel `01`, a capsule on the spherical "Mic Ball" mount (`mic_meta.txt`). The paper names
   a single loudspeaker type for all measurements (Adam Audio A77X studio monitor, App. A-A2).
   Neither the paper nor the read_me says the loudspeaker or microphone responses were
   compensated. So the coloration inside the RIRs comes from one loudspeaker type and one
   microphone channel, not 16 different devices. This sharpens the existing caveat that the
   RIRs contain their measurement chain.
4. **The room processing agrees with the metadata.**
   - BUT already removes the speaker-to-microphone delay (read_me) but keeps a short lead-in:
     the 1% onset falls at samples 0–24. The direct sound is not clipped.
   - In 7 of 16 responses the largest peak comes more than 5 ms after the onset, so it is a
     reflection rather than the direct sound. Our DRR estimates range from −8.1 to +9.0 dB.
   - Our decay estimates match the metadata's per-microphone RT30 within 0.05 s.
   - The metadata RT60 (1.17–2.02 s) is longer than the 1 s files. The last 100 ms is
     already 59–88 dB below the peak, so the file length does not cut audible reverberation.
   - Room C236 is not in the paper's room table. The dataset page and `env_meta.txt` list it
     as a 102 m³ meeting room.

## MUSAN (Snyder, Chen & Povey, 2015)

1. **Voices.** Sec. 2.3: no recordings with intelligible speech, but "some recordings are
   crowd noises with indistinct voices". This is consistent with the listening check, which
   found distant voices in one file (0494). All 37 selected files are on MUSAN's own
   background-noise list (`ANNOTATIONS`).
2. **Bandwidth is not documented.** The paper states only that all audio is 16 kHz WAV.
   Measured here: 6 of the 37 files have no energy within 60 dB of their maximum above
   3.3–6.4 kHz (0059, 0184, 0275, 0489, 0492, 0781). The other 31 reach 7.4–7.9 kHz. So
   noise fills the 7.5–8 kHz band of fake training clips for most files, not all. The
   `noise_lowpass` control had already shown that filling this band does not explain the
   harm, so this changes no conclusion.
3. **No SNR or augmentation guidance.** MUSAN was built for voice activity and music/speech
   detection and never mentions SNR. The 10–30 dB range is this project's choice.
