"""Generate every presentation figure from saved project data and the project's own DSP code.

Run from the repository root:  uv run --locked python presentation/figures/make_figures.py

Inputs: saved reports (reports/), run records and per-clip scores (runs/), manifests, and
local audio (data/) for the signal-example figures. Outputs, in presentation/figures/:
PNG figures (220 dpi), the plotted values as CSV in data/, and
figure_sources.json with each figure's inputs and the example facts shown on the slides.
No model is trained and no test-set inference is run; scores are read from saved files.

Every figure is drawn at the size it occupies on the slide, so a 14 pt label here is 14 pt
when projected. Type is Aptos, the deck's body face, loaded from Microsoft Office's bundled
fonts when present (Helvetica Neue otherwise). Figures are raster only: PowerPoint drew no
embedded SVG in its PDF export.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from acoustic_deepfake_robustness.assets import load_asset_pools  # noqa: E402
from acoustic_deepfake_robustness.augmentations import (  # noqa: E402
    device_filter, noise_mix, opus_roundtrip, peak_ceiling, prepare_rir, room)
from acoustic_deepfake_robustness.data import prepare_audio  # noqa: E402

OUT = ROOT / 'presentation' / 'figures'
DATA = OUT / 'data'
RATE = 16000
CONDITIONS = ('baseline', 'room', 'noise', 'device', 'codec', 'full')
LABEL = {'baseline': 'baseline', 'room': 'room', 'noise': 'noise', 'device': 'device', 'codec': 'Opus', 'full': 'full chain'}
SEEDS = (0, 42, 1234)

# Design tokens (presentation/README.md). Result colours (teal, orange) appear only on
# result figures; signal-processing figures use ink and greys; real/fake keep their own pair.
PAPER, INK, SLATE, RULE, GREY = '#F6F5F1', '#18252C', '#5B6C77', '#D5D9D7', '#A4AFB3'
TEAL, ORANGE = '#00817D', '#B54C27'
REAL, FAKE = '#305F96', '#80519B'
VERDICT = {'baseline': SLATE, 'room': TEAL, 'noise': ORANGE, 'device': GREY, 'codec': GREY, 'full': GREY}
SEED_MARKERS = {0: 'o', 42: 's', 1234: '^'}
CMAP = 'cividis'

# Aptos ships with Microsoft Office (Mac and Windows), so slide text and figure text match.
OFFICE_FONTS = Path('/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts')
FONT = 'Helvetica Neue'
if (OFFICE_FONTS / 'Aptos.ttf').exists():
    for face in ('Aptos.ttf', 'Aptos-SemiBold.ttf', 'Aptos-Italic.ttf'):
        font_manager.fontManager.addfont(str(OFFICE_FONTS / face))
    FONT = 'Aptos'

plt.rcParams.update({
    'font.family': FONT, 'font.size': 14, 'axes.labelsize': 14.5, 'axes.titlesize': 15,
    'xtick.labelsize': 13.5, 'ytick.labelsize': 13.5, 'legend.fontsize': 13.5,
    'axes.edgecolor': GREY, 'axes.linewidth': 0.9, 'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY,
    'xtick.labelcolor': SLATE, 'ytick.labelcolor': SLATE, 'text.color': INK, 'axes.titlecolor': INK,
    'axes.titleweight': 'semibold', 'axes.titlelocation': 'left', 'axes.titlepad': 8,
    'figure.facecolor': PAPER, 'axes.facecolor': PAPER, 'savefig.facecolor': PAPER,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'grid.color': RULE, 'grid.linewidth': 0.8, 'lines.linewidth': 2.2,
})
SOURCES: dict[str, dict] = {}
FACTS: dict[str, object] = {}


def save(fig, name, sources, note=''):
    """PNG at 220 dpi."""
    fig.savefig(OUT / f'{name}.png', dpi=220)
    plt.close(fig)
    SOURCES[name] = {'inputs': sources, 'note': note}
    print('wrote', name)


def write_csv(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / f'{name}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def note(ax, text, xy, xytext, **kw):
    """Direct annotation: small slate text with a thin arrow to the data point."""
    style = dict(fontsize=13, color=SLATE, ha='left', va='center',
                 arrowprops=dict(arrowstyle='-|>', color=SLATE, linewidth=1.0, shrinkA=2, shrinkB=3, mutation_scale=11))
    style.update(kw)
    return ax.annotate(text, xy=xy, xytext=xytext, **style)


def spectrogram_db(x):
    """Power spectrogram in dB re full-scale sine power, 25 ms Hann / 10 ms hop (matches the features)."""
    f, t, s = signal.spectrogram(x, RATE, window='hann', nperseg=400, noverlap=240, nfft=512, mode='psd')
    return f, t, 10 * np.log10(s + 1e-14)


def spec_panel(ax, x, vmin=-120, vmax=-40):
    f, t, s = spectrogram_db(x)
    image = ax.pcolormesh(t, f / 1000, s, cmap=CMAP, vmin=vmin, vmax=vmax, shading='auto', rasterized=True)
    ax.set_ylim(0, 8)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xticks([0.5, 1.0, 1.5])
    for side in ('left', 'bottom'):
        ax.spines[side].set_visible(False)
    return image


def colorbar(fig, image, x_in, bottom_in, height_in):
    fig_w, fig_h = fig.get_size_inches()
    cax = fig.add_axes([x_in / fig_w, bottom_in / fig_h, 0.11 / fig_w, height_in / fig_h])
    bar = fig.colorbar(image, cax=cax)
    bar.set_label('dB re full scale', color=SLATE)
    bar.outline.set_visible(False)
    return bar


# ---------------------------------------------------------------- signal examples

def example_inputs():
    """Deterministic example: the first real clip in the training manifest, first RIR and first noise asset."""
    train = read_csv(ROOT / 'manifests/train.csv')
    row = next(r for r in train if r['label'] == '0')
    audio = prepare_audio(ROOT / 'data' / row['path'], expected_sha256=row['audio_sha256'])
    rirs, noises = load_asset_pools(ROOT / 'manifests/augmentation_assets.csv', ROOT / 'data')
    return row['path'], audio, rirs, noises


def chain_stages(audio, rirs, noises):
    """Cumulative stages with fixed mid-range parameters (stated on the slide)."""
    x = audio.waveform.astype(np.float64)
    rir_id, rir = rirs[0]
    noise_id, noise = noises[0]
    rng = np.random.default_rng(20261127)
    stages = [('Input', x)]
    y = device_filter(x, RATE, 200, 5250); stages.append(('Speaker', y))
    y = room(y, rir); stages.append(('Room', y))
    y, info = noise_mix(y, noise, 20.0, audio.valid_samples, rng); stages.append(('Noise', y))
    y = device_filter(y, RATE, 100, 6400); stages.append(('Microphone', y))
    y, _ = peak_ceiling(y)
    y = opus_roundtrip(y, RATE, 24); stages.append(('Codec', y))
    FACTS['chain_example'] = {'rir': rir_id, 'noise': noise_id, 'noise_offset': info['noise_offset'],
                              'speaker_hz': [200, 5250], 'microphone_hz': [100, 6400], 'snr_db': 20.0, 'opus_kbps': 24}
    return stages


def cover_figure(path, stages):
    """Two stacked spectrograms: the clean clip and the same clip after the whole chain."""
    fig_w, fig_h = 5.3, 5.5
    fig = plt.figure(figsize=(fig_w, fig_h))
    left, right, bottom, top, gap = 0.62, 1.12, 0.68, 0.42, 0.62
    ph = (fig_h - bottom - top - gap) / 2
    pw = fig_w - left - right
    titles = ('A clean training clip', 'The same clip after the simulated chain')
    for k, (title, (_, z)) in enumerate(zip(titles, (stages[0], stages[-1]))):
        y0 = bottom + (1 - k) * (ph + gap)
        ax = fig.add_axes([left / fig_w, y0 / fig_h, pw / fig_w, ph / fig_h])
        image = spec_panel(ax, z)
        ax.set_title(title, fontsize=14.5)
        ax.set_ylabel('kHz')
        if k == 1:
            ax.set_xlabel('Time (s)')
    colorbar(fig, image, fig_w - right + 0.15, bottom, 2 * ph + gap)
    save(fig, 'cover_spectrograms', ['manifests/train.csv (first real clip)', 'manifests/augmentation_assets.csv (first RIR, first noise)'],
         f'clip={path}; full chain with the fixed mid-range settings of chain_strip')


def chain_strip(path, stages):
    """Six cumulative spectrograms on a fixed grid, so the deck can align stage labels to panel centres."""
    fig_w, fig_h = 12.0, 2.6
    left, right, gap, bottom, top = 0.72, 1.15, 0.11, 0.66, 0.06
    pw = (fig_w - left - right - 5 * gap) / 6
    ph = fig_h - bottom - top
    fig = plt.figure(figsize=(fig_w, fig_h))
    centres = []
    for i, (_, z) in enumerate(stages):
        x0 = left + i * (pw + gap)
        ax = fig.add_axes([x0 / fig_w, bottom / fig_h, pw / fig_w, ph / fig_h])
        image = spec_panel(ax, z)
        if i == 0:
            ax.set_ylabel('kHz')
            ax.set_xlabel('Time (s)')
        else:
            ax.tick_params(labelleft=False)
        centres.append(round(x0 + pw / 2, 4))
    colorbar(fig, image, fig_w - right + 0.14, bottom, ph)
    FACTS['chain_strip'] = {'figure_in': [fig_w, fig_h], 'panel_centres_in': centres, 'panel_width_in': round(pw, 4),
                            'panel_top_in': top, 'panel_bottom_in': bottom}
    save(fig, 'chain_strip', ['manifests/train.csv (first real clip)', 'manifests/augmentation_assets.csv (first RIR, first noise)'],
         f'clip={path}; stages cumulative with fixed mid-range settings: {FACTS["chain_example"]}')


def room_figure(rirs):
    """Two panels sized for the augmentation slide: Schroeder decay of all 16 responses (time) and
    the transfer magnitude (spectrum). The anatomy of one RIR is left to the speaker notes."""
    rir_id, raw = rirs[0]
    h = prepare_rir(raw)
    fig = plt.figure(figsize=(7.6, 2.95), layout='constrained')
    axes = fig.subplots(1, 2)
    # Panel 2: Schroeder decay of all 16 responses.
    ax2 = axes[0]
    edc_rows = []
    for i, (name, r) in enumerate(rirs):
        g = prepare_rir(r)
        edc = np.cumsum(g[::-1] ** 2)[::-1]
        edc_db = 10 * np.log10(edc / edc[0] + 1e-12)
        tt = np.arange(len(g)) / RATE * 1000
        ax2.plot(tt, edc_db, color=INK if i == 0 else GREY, linewidth=2.4 if i == 0 else 1.0, zorder=3 if i == 0 else 2)
        # T20-based decay-time estimate: slope fitted between -5 and -25 dB, extrapolated to -60 dB.
        idx = np.flatnonzero((edc_db <= -5) & (edc_db >= -25))
        slope = np.polyfit(tt[idx], edc_db[idx], 1)[0] if len(idx) > 2 else np.nan
        edc_rows.append({'rir': name, 'room': name.split('/')[1], 'samples_after_trim': len(g),
                         't20_based_rt60_ms': float(-60 / slope) if slope < 0 else ''})
    ax2.set_xlim(0, 600); ax2.set_ylim(-60, 2)
    # One 25 ms STFT analysis window (400 samples at 16 kHz), drawn at the onset for scale:
    # the decay outlasts it many times over, so reverberant energy spills into later frames.
    ax2.axvspan(0, 25, color=TEAL, alpha=0.28, linewidth=0, zorder=1)
    ax2.annotate('one 25 ms STFT window', xy=(25, -52), xytext=(60, -52), fontsize=12.5, color=TEAL,
                 ha='left', va='center', fontweight='semibold',
                 arrowprops=dict(arrowstyle='-|>', color=TEAL, linewidth=1.0, shrinkA=2, shrinkB=1, mutation_scale=11))
    ax2.set_xlabel('Time (ms)'); ax2.set_ylabel('Energy decay (dB)')
    ax2.set_title('Reverberation persists across frames', x=-0.13, fontsize=14.5)
    ax2.text(330, -6, 'example response', color=INK, fontsize=12.5)
    ax2.text(330, -13, '15 others', color=SLATE, fontsize=12.5)
    ax2.grid(axis='y')
    write_csv('rir_decay_times', edc_rows)
    # Panel 3: transfer magnitude.
    H = np.fft.rfft(h, 8192)
    fh = np.fft.rfftfreq(8192, 1 / RATE)
    mags = [20 * np.log10(np.abs(np.fft.rfft(prepare_rir(r), 8192)) + 1e-12) for _, r in rirs]
    mean_mag = np.mean(mags, axis=0)
    smooth = np.convolve(mean_mag, np.ones(41) / 41, mode='same')
    ax3 = axes[1]
    ax3.plot(fh / 1000, 20 * np.log10(np.abs(H) + 1e-12), color=GREY, linewidth=0.5)
    ax3.plot(fh / 1000, smooth, color=INK, linewidth=2.4)
    ax3.set_xlim(0, 8); ax3.set_ylim(-40, 25)
    ax3.set_xlabel('Frequency (kHz)'); ax3.set_ylabel('Magnitude (dB)')
    ax3.set_title('Frequency-dependent coloration', x=-0.13, fontsize=14.5)
    ax3.text(0.3, 23.5, 'example: dense peaks and notches', color=SLATE, fontsize=12.5, va='top')
    ax3.text(0.3, -35, 'mean of 16, smoothed', color=INK, fontsize=12.5)
    write_csv('rir_magnitude', [{'frequency_hz': float(a), 'example_db': float(b), 'mean16_db': float(c), 'mean16_smoothed_db': float(d)}
                                for a, b, c, d in zip(fh, 20 * np.log10(np.abs(H) + 1e-12), mean_mag, smooth)])
    save(fig, 'room', ['manifests/augmentation_assets.csv', 'data/BUT_ReverbDB (local)'],
         f'example={rir_id}; RIRs trimmed at 1% of peak and energy-normalized as in prepare_rir')


def noise_figure(path, audio, noises):
    x = audio.waveform.astype(np.float64)
    noise_id, noise = noises[0]
    rows, panels = [], [('Clean', x)]
    for snr in (30.0, 10.0):
        y, info = noise_mix(x, noise, snr, audio.valid_samples, np.random.default_rng(20261127))
        added = y - x
        measured = 10 * np.log10(np.mean(x ** 2) / np.mean(added ** 2))
        rows.append({'target_snr_db': snr, 'measured_snr_db': float(measured), 'noise_scale': info['noise_scale']})
        panels.append((f'SNR {snr:.0f} dB', y))
    # The quietest frame of the clean clip (a pause) is where added noise is most visible.
    f, t, s = spectrogram_db(x)
    inner = (t > 0.2) & (t < 1.8)
    pause_t = float(t[inner][np.argmin(s[:, inner].mean(axis=0))])
    fig_w, fig_h = 7.6, 2.95
    fig = plt.figure(figsize=(fig_w, fig_h))
    left, right, gap, bottom, top = 0.62, 1.15, 0.1, 0.66, 0.36
    pw = (fig_w - left - right - 2 * gap) / 3
    ph = fig_h - bottom - top
    for i, (title, z) in enumerate(panels):
        ax = fig.add_axes([(left + i * (pw + gap)) / fig_w, bottom / fig_h, pw / fig_w, ph / fig_h])
        image = spec_panel(ax, z)
        ax.set_title(title, fontsize=14.5)
        if i == 0:
            ax.set_ylabel('kHz'); ax.set_xlabel('Time (s)')
        else:
            ax.tick_params(labelleft=False)
        if i == 2:
            ax.annotate('raised floor\nin a pause', xy=(pause_t, 5.0), xytext=(pause_t - 0.95, 6.9), fontsize=12, color=INK,
                        ha='left', va='center', bbox=dict(boxstyle='square,pad=0.25', facecolor=PAPER, edgecolor='none'),
                        arrowprops=dict(arrowstyle='-|>', color=PAPER, linewidth=1.4, mutation_scale=12))
    colorbar(fig, image, fig_w - right + 0.14, bottom, ph)
    write_csv('noise_snr_check', rows)
    FACTS['noise_pause_s'] = round(pause_t, 3)
    save(fig, 'noise', ['manifests/train.csv (first real clip)', 'manifests/augmentation_assets.csv (first noise)'],
         f'clip={path}; noise={noise_id}; same noise crop seed for both SNRs; annotation at the quietest clean frame (t={pause_t:.2f} s)')


def device_figure():
    """Speaker x microphone cascades at the extremes and midpoint of the sampled cutoff ranges."""
    cases = {'narrowest': (300, 3500, 150, 5000), 'midpoint': (200, 5250, 100, 6400), 'widest': (100, 7000, 50, 7800)}
    styles = {'narrowest': (SLATE, '--'), 'midpoint': (INK, '-'), 'widest': (GREY, '-')}
    freqs = np.geomspace(30, 7999, 3000)
    fig = plt.figure(figsize=(7.6, 2.95), layout='constrained')
    axes = fig.subplots(1, 2, gridspec_kw={'width_ratios': [1.55, 1]})
    rows, gd_band = [], {}
    for label, (shp, slp, mhp, mlp) in cases.items():
        sos = np.vstack([signal.butter(2, shp, 'highpass', fs=RATE, output='sos'),
                         signal.butter(2, slp, 'lowpass', fs=RATE, output='sos'),
                         signal.butter(2, mhp, 'highpass', fs=RATE, output='sos'),
                         signal.butter(2, mlp, 'lowpass', fs=RATE, output='sos')])
        w, H = signal.sosfreqz(sos, worN=freqs, fs=RATE)
        phase = np.unwrap(np.angle(H))
        gd = -np.gradient(phase, 2 * np.pi * w) * 1000  # ms
        color, ls = styles[label]
        axes[0].plot(w / 1000, 20 * np.log10(np.abs(H)), color=color, linestyle=ls, linewidth=2.3, label=f'{label} band')
        axes[1].plot(w / 1000, gd, color=color, linestyle=ls, linewidth=2.3)
        band = (w >= 1000) & (w <= 6000)
        gd_band[label] = float(gd[band].max())
        rows += [{'case': label, 'frequency_hz': float(a), 'magnitude_db': float(20 * np.log10(abs(b))), 'group_delay_ms': float(c)}
                 for a, b, c in zip(w[::10], H[::10], gd[::10])]
    ax = axes[0]
    ax.axvspan(0.05, 0.3, color=RULE, alpha=0.7, zorder=0, linewidth=0)
    ax.axvspan(3.5, 7.8, color=RULE, alpha=0.7, zorder=0, linewidth=0)
    for a in axes:
        a.set_xscale('log'); a.set_xlim(0.03, 8)
        ticks = [0.05, 0.1, 0.3, 1, 3, 8] if a is axes[0] else [0.1, 1, 8]
        a.set_xticks(ticks, [f'{v:g}' for v in ticks])
        a.minorticks_off()
        a.set_xlabel('Frequency (kHz)')
    ax.set_ylim(-40, 4); ax.set_ylabel('Magnitude (dB)'); ax.set_title('Speaker × microphone')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 0.0), fontsize=12, handlelength=1.6, labelspacing=0.25)
    ax.grid(axis='y')
    axes[1].set_ylim(0, 3); axes[1].set_ylabel('Group delay (ms)'); axes[1].set_title('Group delay')
    axes[1].axvspan(1, 6, color=RULE, alpha=0.7, zorder=0, linewidth=0)
    axes[1].text(2.45, 2.5, '1–6 kHz', ha='center', fontsize=12, color=SLATE)
    write_csv('device_responses', rows)
    FACTS['device_group_delay_max_ms_1_6khz'] = gd_band
    save(fig, 'device', ['configs/experiment.yaml (cutoff ranges)', 'src augmentations.device_filter'],
         '2nd-order Butterworth SOS sections, causal; group delay = -dphi/domega; group delay axis clipped at 3 ms')


def codec_figure(path, audio):
    """Opus 12 kbps minus clean as a spectrogram (frame-dependent error) and the long-term spectrum
    change at three bitrates. Both use the 25 ms / 10 ms analysis of the features."""
    x, _ = peak_ceiling(audio.waveform.astype(np.float64))
    fig_w, fig_h = 7.6, 2.95
    fig = plt.figure(figsize=(fig_w, fig_h))
    left, bottom, top = 0.62, 0.66, 0.36
    pw = 2.3
    ph = fig_h - bottom - top
    rows, lags, decoded = [], {}, {}
    f, pc = signal.welch(x, RATE, nperseg=1024)
    for rate in (12, 24, 48):
        y = opus_roundtrip(x, RATE, rate)
        decoded[rate] = y
        corr = signal.correlate(y, x, mode='full', method='fft')
        lags[rate] = int(np.argmax(corr) - (len(x) - 1))
        _, py = signal.welch(y, RATE, nperseg=1024)
        rows += [{'bitrate_kbps': rate, 'frequency_hz': float(a), 'clean_db': float(10 * np.log10(b + 1e-14)),
                  'decoded_db': float(10 * np.log10(c + 1e-14))} for a, b, c in zip(f, pc, py)]
    # Difference spectrogram, shown only where the clean clip has energy within 60 dB of its
    # maximum, so silent bins (where any dB difference is meaningless) do not dominate.
    fs_, ts_, sc = spectrogram_db(x)
    _, _, sd = spectrogram_db(decoded[12])
    diff = np.where(sc > sc.max() - 60, sd - sc, np.nan)
    ax = fig.add_axes([left / fig_w, bottom / fig_h, pw / fig_w, ph / fig_h])
    image = ax.pcolormesh(ts_, fs_ / 1000, diff, cmap='RdBu_r', vmin=-15, vmax=15, shading='auto', rasterized=True)
    ax.set_facecolor(RULE)
    ax.set_ylim(0, 8); ax.set_yticks([0, 2, 4, 6, 8]); ax.set_xticks([0.5, 1.0, 1.5])
    for side in ('left', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.set_title('Opus 12 kbps − clean', fontsize=14.5)
    ax.set_ylabel('kHz'); ax.set_xlabel('Time (s)')
    cx = left + pw + 0.12
    cax = fig.add_axes([cx / fig_w, bottom / fig_h, 0.11 / fig_w, ph / fig_h])
    bar = fig.colorbar(image, cax=cax)
    bar.ax.set_title('dB', fontsize=12.5, color=SLATE, loc='left', pad=6)
    bar.outline.set_visible(False)
    FACTS['codec_difference_spectrogram'] = {
        'bitrate_kbps': 12, 'bins_shown': int(np.isfinite(diff).sum()), 'bins_total': int(diff.size),
        'median_abs_db_shown': float(np.nanmedian(np.abs(diff))),
        'share_abs_over_3db_shown': float(np.nanmean(np.abs(diff) > 3))}
    # Spectrum change: decoded minus clean long-term spectrum, per bitrate.
    sx = cx + 1.3
    ax = fig.add_axes([sx / fig_w, bottom / fig_h, (fig_w - sx - 0.12) / fig_w, ph / fig_h])
    ax.axhline(0, color=INK, linewidth=1.0)
    ax.axvspan(7, 8, color=RULE, alpha=0.7, zorder=0, linewidth=0)
    for rate, color, lw in ((12, INK, 1.6), (24, SLATE, 1.3), (48, GREY, 1.3)):
        d = np.array([q['decoded_db'] - q['clean_db'] for q in rows if q['bitrate_kbps'] == rate])
        ax.plot(f / 1000, d, color=color, linewidth=lw, label=f'{rate}')
    ax.set_xlim(0, 8); ax.set_ylim(-20, 35)
    ax.set_xlabel('Frequency (kHz)'); ax.set_ylabel('Change (dB)')
    ax.set_title('Long-term spectrum')
    ax.legend(frameon=False, loc='upper left', fontsize=12, handlelength=1.0, ncol=3, columnspacing=0.7,
              title='kbps; largest change above 7 kHz', title_fontsize=12, alignment='left')
    write_csv('codec_spectra', rows)
    low = [abs(q['decoded_db'] - q['clean_db']) for q in rows if 100 < q['frequency_hz'] < 7000]
    high = [q['decoded_db'] - q['clean_db'] for q in rows if q['frequency_hz'] >= 7000]
    FACTS['codec_spectrum_change_db'] = {'median_abs_100hz_7khz': float(np.median(low)), 'max_above_7khz': float(max(high))}
    FACTS['codec_peak_lag_samples'] = lags
    save(fig, 'codec', ['manifests/train.csv (first real clip)', 'ffmpeg/libopus via augmentations.opus_roundtrip'],
         f'clip={path}; difference spectrogram 25 ms Hann / 10 ms hop, bins within 60 dB of the clean maximum; '
         f'Welch nperseg=1024; cross-correlation peak lag (samples) per bitrate: {lags}')


# ---------------------------------------------------------------- saved-data figures

def runtime_figure():
    rows = read_csv(ROOT / 'reports/dsp/augmentation_timing_samples.csv')
    order = ['noise', 'speaker', 'microphone', 'room', 'device_pair', 'opus_24kbps_cache_load', 'opus_24kbps', 'full_chain_online']
    names = {'noise': 'Noise mix', 'speaker': 'Speaker filter', 'microphone': 'Microphone filter', 'room': 'Room convolution',
             'device_pair': 'Both device filters', 'opus_24kbps_cache_load': 'Opus, cached variant',
             'opus_24kbps': 'Opus, online 24 kbps', 'full_chain_online': 'Full chain, online Opus'}
    fig = plt.figure(figsize=(7.9, 4.7), layout='constrained')
    ax = fig.subplots()
    ax.axvspan(0.1, 1, color=RULE, alpha=0.45, zorder=0, linewidth=0)
    summary = []
    for i, stage in enumerate(order):
        v = np.array([float(r['milliseconds']) for r in rows if r['stage'] == stage])
        jitter = (np.arange(len(v)) % 5 - 2) * 0.05
        online = stage in ('opus_24kbps', 'full_chain_online')
        ax.scatter(v, i + jitter, s=11, color=INK if online else GREY, alpha=0.5, linewidth=0)
        med = float(np.median(v))
        ax.plot([med, med], [i - 0.3, i + 0.3], color=INK, linewidth=2.6)
        ax.text(max(v.max(), med) * 1.18, i, f'{med:.2f} ms' if med < 10 else f'{med:.0f} ms', va='center',
                fontsize=13.5, color=INK, fontweight='semibold' if online else 'normal')
        summary.append({'stage': stage, 'clips': len(v), 'median_ms': med})
    ax.set_xscale('log'); ax.set_xlim(0.1, 400)
    ax.set_yticks(range(len(order)), [names[s] for s in order])
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Milliseconds per 2 s clip (log scale)')
    ax.text(0.316, 7.55, 'under 1 ms', ha='center', fontsize=12.5, color=SLATE)
    ax.set_ylim(-0.6, 7.9)
    write_csv('runtime_summary', summary)
    save(fig, 'runtime', ['reports/dsp/augmentation_timing_samples.csv', 'reports/dsp/augmentation_timing.json'],
         'Dots: 40 clips each; tick: median. Apple M4 Pro; FFmpeg startup and pipe I/O included; file loading and features excluded')


def features_figures(audio):
    import torch
    from acoustic_deepfake_robustness.features import LogMel
    rows = read_csv(ROOT / 'reports/eda/welch_spectra.csv')
    fig = plt.figure(figsize=(6.3, 2.95), layout='constrained')
    ax = fig.subplots()
    ax.axvspan(7.5, 8, color=RULE, alpha=0.9, zorder=0, linewidth=0)
    for label, color in (('real', REAL), ('fake', FAKE)):
        r = [x for x in rows if x['label'] == label]
        f = np.array([float(x['frequency_hz']) for x in r]) / 1000
        med = 10 * np.log10([float(x['median_power']) + 1e-20 for x in r])
        lo = 10 * np.log10([float(x['q25_power']) + 1e-20 for x in r])
        hi = 10 * np.log10([float(x['q75_power']) + 1e-20 for x in r])
        ax.fill_between(f, lo, hi, color=color, alpha=0.16, linewidth=0)
        ax.plot(f, med, color=color, linestyle='-' if label == 'real' else '--', linewidth=2.2)
    ax.text(1.3, -58, 'real', color=REAL, fontsize=13.5, fontweight='semibold')
    ax.text(1.3, -83, 'fake', color=FAKE, fontsize=13.5, fontweight='semibold')
    note(ax, 'fakes almost empty\nabove 7.5 kHz', (7.75, -126), (4.4, -118), color=INK)
    ax.set_xlim(0, 8); ax.set_ylim(-140, -40)
    ax.set_xlabel('Frequency (kHz)'); ax.set_ylabel('PSD (dB/Hz)')
    ax.set_title('Training clips by class: median and quartiles')
    ax.grid(axis='y')
    save(fig, 'welch_by_class', ['reports/eda/welch_spectra.csv'], 'Welch spectra of the 4,000 training clips; median and IQR per class')
    # Thumbnails for the feature pipeline diagram: the example waveform and its normalized log-mel.
    norm = json.loads((ROOT / 'runs/normalization_v3.json').read_text())['normalization']
    with torch.no_grad():
        feats = LogMel()(torch.as_tensor(audio.waveform, dtype=torch.float32)).numpy()
    z = (feats - norm['mean']) / norm['std']
    fig = plt.figure(figsize=(2.0, 0.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.plot(np.arange(len(audio.waveform)) / RATE, audio.waveform, color=INK, linewidth=0.35)
    ax.set_xlim(0, 2); ax.axis('off')
    save(fig, 'thumb_waveform', ['manifests/train.csv (first real clip)'], 'example waveform, 2 s')
    fig = plt.figure(figsize=(2.0, 0.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(z, origin='lower', aspect='auto', cmap=CMAP, vmin=-2.5, vmax=2.5)
    ax.axis('off')
    save(fig, 'thumb_logmel', ['manifests/train.csv (first real clip)', 'runs/normalization_v3.json'],
         f'normalized log-mel {z.shape}; colour range ±2.5 standard deviations')
    FACTS['feature_shape'] = list(z.shape)


def shortcut_figure():
    rows = read_csv(ROOT / 'reports/audit/shortcut_auc.csv')
    measures = ['energy_above_7500hz_db', 'energy_above_4khz', 'bandwidth99_hz', 'rms_dbfs', 'peak_dbfs',
                'dc_offset', 'clipped_samples', 'trailing_silence_ms']
    names = {'energy_above_7500hz_db': 'Energy above 7.5 kHz', 'energy_above_4khz': 'Energy share above 4 kHz',
             'bandwidth99_hz': '99% energy bandwidth', 'rms_dbfs': 'RMS level', 'peak_dbfs': 'Peak level',
             'dc_offset': 'DC offset', 'clipped_samples': 'Clipped samples', 'trailing_silence_ms': 'Trailing silence'}
    fig = plt.figure(figsize=(7.6, 4.95), layout='constrained')
    ax = fig.subplots()
    ax.axvspan(0.3, 0.7, color=RULE, alpha=0.6, zorder=0, linewidth=0)
    ax.axvline(0.5, color=GREY, linewidth=1)
    data, points = [], {}
    for i, m in enumerate(measures):
        for split in ('train', 'replay_test'):
            r = next(x for x in rows if x['split'] == split and x['measure'] == m)
            auc = float(r['auc_fake_positive']) if r['auc_fake_positive'] not in ('', 'nan') else np.nan
            data.append({'measure': m, 'split': split, 'auc': auc})
            points[(m, split)] = auc
            if not np.isfinite(auc):
                continue
            if split == 'train':
                ax.scatter(auc, i, marker='o', s=80, color=SLATE, edgecolor=PAPER, linewidth=1.2, zorder=3,
                           label='clean training, 4,000 clips' if i == 0 else None)
            else:
                ax.scatter(auc, i, marker='D', s=70, facecolor=PAPER, edgecolor=INK, linewidth=1.8, zorder=4,
                           label='replay test, 816 clips' if i == 0 else None)
    ax.set_yticks(range(len(measures)), [names[m] for m in measures])
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 1); ax.set_ylim(7.6, -1.35)
    ax.set_xlabel('ROC-AUC of one measurement alone (fake = positive)')
    ax.text(0.02, -0.95, 'larger in real clips', ha='left', fontsize=12.5, color=SLATE)
    ax.text(0.98, -0.95, 'larger in fake clips', ha='right', fontsize=12.5, color=SLATE)
    t75, r75 = points[('energy_above_7500hz_db', 'train')], points[('energy_above_7500hz_db', 'replay_test')]
    ax.annotate('', xy=(r75 - 0.02, 0), xytext=(t75 + 0.025, 0),
                arrowprops=dict(arrowstyle='-|>', color=INK, linewidth=1.2, mutation_scale=12))
    ax.text((t75 + r75) / 2, 0.38, 'gone after re-recording', ha='center', va='top', fontsize=12.5, color=INK)
    lv, cl = points[('rms_dbfs', 'replay_test')], points[('clipped_samples', 'replay_test')]
    ax.text(0.98, 4.5, 'new cues\nin replay', ha='right', va='center', fontsize=12.5, color=INK)
    for y_, x_ in ((3, lv), (6, cl)):
        ax.annotate('', xy=(x_ + 0.008, y_ - 0.12 if y_ == 3 else y_ + 0.12), xytext=(0.9, 4.05 if y_ == 3 else 4.95),
                    arrowprops=dict(arrowstyle='-|>', color=INK, linewidth=1.0, mutation_scale=11, shrinkB=6))
    fig.legend(frameon=False, loc='outside lower center', ncol=2, fontsize=12.5, handletextpad=0.3, columnspacing=1.5)
    write_csv('shortcut_auc', data)
    save(fig, 'shortcuts', ['reports/audit/shortcut_auc.csv'], 'Single-measure ROC-AUC on training and replay clips')


def load_metrics():
    rows = read_csv(ROOT / 'reports/results/metrics_long.csv')
    return {(r['condition'], int(r['seed']), r['split'], r['checkpoint']): r for r in rows}


def eer_figure(metrics):
    fig = plt.figure(figsize=(12.0, 3.95), layout='constrained')
    axes = fig.subplots(1, 2, sharey=True)
    data = []
    for ax, (split, title) in zip(axes, (('replay_test', 'Replay test (FoR-rerec) · primary endpoint'),
                                         ('clean_test', 'Clean test (FoR-2sec)'))):
        ax.grid(axis='x')
        for i, c in enumerate(CONDITIONS):
            values = [100 * float(metrics[(c, s, split, 'selected')]['eer']) for s in SEEDS]
            for s, v in zip(SEEDS, values):
                ax.scatter(v, i, marker=SEED_MARKERS[s], s=52, facecolor='none', edgecolor=SLATE, linewidth=1.3, zorder=3,
                           label=f'seed {s}' if (i == 0 and split == 'replay_test') else None)
                data.append({'split': split, 'condition': c, 'seed': s, 'eer_pct': v})
            mean = float(np.mean(values))
            ax.plot([mean, mean], [i - 0.34, i + 0.34], color=VERDICT[c], linewidth=4.5, solid_capstyle='butt', zorder=4)
            ax.text(max(values) + 1.6, i, f'{mean:.1f}', ha='left', va='center', fontsize=13.5,
                    color=VERDICT[c] if c in ('room', 'noise') else INK, fontweight='semibold' if c in ('room', 'noise') else 'normal')
        ax.set_xlim(0, 56); ax.set_ylim(5.6, -0.6)
        ax.set_title(title, fontsize=15)
        ax.set_xlabel('EER (%), lower is better')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0, labelcolor=INK)
    axes[0].set_yticks(range(len(CONDITIONS)), [LABEL[c] for c in CONDITIONS])
    axes[0].legend(frameon=False, loc='lower right', fontsize=12.5, handletextpad=0.2, borderaxespad=0.1)
    write_csv('eer_by_condition', data)
    save(fig, 'eer', ['reports/results/metrics_long.csv'],
         'Selected checkpoint (lowest clean-validation loss). Bar = mean of three per-seed EERs (value printed); markers = seeds')


def delta_figure():
    deltas = read_csv(ROOT / 'reports/results/paired_deltas.csv')
    get = {(d['condition'], int(d['seed']), d['split']): float(d['delta_pp']) for d in deltas if d['metric'] == 'eer'}
    aug = CONDITIONS[1:]
    fig = plt.figure(figsize=(8.4, 4.6), layout='constrained')
    axes = fig.subplots(1, 2, sharey=True)
    rows = []
    for ax, (split, title) in zip(axes, (('replay_test', 'Replay test'), ('clean_test', 'Clean test'))):
        ax.axvspan(-35, 0, color=RULE, alpha=0.35, zorder=0, linewidth=0)
        ax.axvline(0, color=INK, linewidth=1.8, zorder=2)
        for i, c in enumerate(aug):
            values = [get[(c, s, split)] for s in SEEDS]
            consistent = all(v < 0 for v in values) or all(v > 0 for v in values)
            agree = max(sum(v < 0 for v in values), sum(v > 0 for v in values))
            # Mixed rows are greyed so that only effects all three seeds agree on carry visual weight.
            color = (VERDICT[c] if c in ('room', 'noise') else SLATE) if consistent else GREY
            ax.plot([min(values), max(values)], [i, i], color=RULE, linewidth=6, solid_capstyle='round', zorder=1)
            for s, v in zip(SEEDS, values):
                ax.scatter(v, i, marker=SEED_MARKERS[s], s=60, facecolor=color if consistent else PAPER,
                           edgecolor=color, linewidth=1.5, zorder=3)
                rows.append({'split': split, 'condition': c, 'seed': s, 'delta_pp': v, 'consistent': consistent,
                             'seeds_agreeing': agree})
            mean = float(np.mean(values))
            ax.text(55, i, f'{mean:+.1f}  {agree}/3'.replace('-', '−'), va='center', ha='right', fontsize=13,
                    color=color if consistent else GREY, fontweight='semibold' if consistent else 'normal')
        ax.set_xlim(-35, 56); ax.set_xticks([-20, 0, 20]); ax.set_title(title, fontsize=15)
        ax.text(55, -0.45, 'mean  seeds', ha='right', va='center', fontsize=12, color=SLATE)
        ax.set_xlabel('ΔEER (pp)')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0, labelcolor=INK)
        ax.text(-33.5, 4.62, 'helped', fontsize=12.5, color=SLATE, va='center')
        ax.text(30, 4.62, 'hurt', fontsize=12.5, color=SLATE, va='center', ha='right')
    axes[0].set_yticks(range(len(aug)), [LABEL[c] for c in aug])
    axes[0].set_ylim(4.95, -0.6)
    for s in SEEDS:  # neutral legend proxies: marker shape = seed
        axes[1].scatter([], [], marker=SEED_MARKERS[s], s=60, facecolor=PAPER, edgecolor=INK, linewidth=1.4, label=f'seed {s}')
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc='outside lower center', ncol=3, fontsize=12.5, handletextpad=0.2)
    write_csv('delta_eer', rows)
    save(fig, 'delta', ['reports/results/paired_deltas.csv'],
         'Per-seed condition minus same-seed baseline, percentage points; filled = all three seeds agree in sign, grey = mixed; '
         'printed: mean and number of seeds agreeing in sign')


def paired_strip(ax, items, title, xlim, label_x):
    """One row per comparison: per-seed ΔEER markers, range bar, mean and seeds-agreeing count.

    items: list of (label, [value per seed], colour for a consistent row). Mixed rows are grey.
    """
    ax.axvspan(xlim[0], 0, color=RULE, alpha=0.35, zorder=0, linewidth=0)
    ax.axvline(0, color=INK, linewidth=1.8, zorder=2)
    out = []
    for i, (label, values, colour) in enumerate(items):
        consistent = all(v < 0 for v in values) or all(v > 0 for v in values)
        agree = max(sum(v < 0 for v in values), sum(v > 0 for v in values))
        color = colour if consistent else GREY
        ax.plot([min(values), max(values)], [i, i], color=RULE, linewidth=6, solid_capstyle='round', zorder=1)
        for s, v in zip(SEEDS, values):
            ax.scatter(v, i, marker=SEED_MARKERS[s], s=60, facecolor=color if consistent else PAPER,
                       edgecolor=color, linewidth=1.5, zorder=3)
        ax.text(label_x, i, f'{np.mean(values):+.1f}  {agree}/3'.replace('-', '−'), va='center', ha='right', fontsize=13,
                color=color, fontweight='semibold' if consistent else 'normal')
        out.append({'row': label, 'consistent': consistent, 'seeds_agreeing': agree,
                    **{f'seed_{s}': v for s, v in zip(SEEDS, values)}})
    ax.set_xlim(*xlim); ax.set_ylim(len(items) - 0.4, -0.75)
    ax.set_xticks([t for t in (-30, -20, -10, 0, 10, 20) if xlim[0] < t < label_x - 12])
    ax.set_title(title, fontsize=15)
    ax.text(label_x, -0.55, 'mean  seeds', ha='right', va='center', fontsize=12, color=SLATE)
    ax.set_xlabel('ΔEER (pp)')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    return out


def seed_legend(fig, ax):
    for s in SEEDS:  # neutral legend proxies: marker shape = seed
        ax.scatter([], [], marker=SEED_MARKERS[s], s=60, facecolor=PAPER, edgecolor=INK, linewidth=1.4, label=f'seed {s}')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='outside lower center', ncol=3, fontsize=12.5,
               handletextpad=0.2)


def exploratory_controls_figure():
    """Post-hoc control conditions: paired per-seed ΔEER against their reference condition."""
    path = ROOT / 'reports/exploratory/results/paired_deltas.csv'
    get = {(d['condition'], d['reference'], int(d['seed']), d['split']): float(d['delta_pp'])
           for d in read_csv(path) if d['metric'] == 'eer'}
    pairs = [('synthetic_room', 'room', 'synthetic room − room'), ('full_without_noise', 'full', 'full w/o noise − full'),
             ('noise_lowpass', 'noise', 'noise 7 kHz LP − noise'), ('synthetic_room', 'baseline', 'synthetic room − baseline')]
    fig = plt.figure(figsize=(8.4, 4.1), layout='constrained')
    axes = fig.subplots(1, 2, sharey=True)
    rows = []
    for ax, (split, title) in zip(axes, (('replay_test', 'Replay test'), ('clean_test', 'Clean test'))):
        items = [(label, [get[(c, r, s, split)] for s in SEEDS], INK) for c, r, label in pairs]
        rows += [{'split': split, **row} for row in paired_strip(ax, items, title, (-36, 30), 29)]
    axes[0].set_yticks(range(len(pairs)), [label for *_, label in pairs])
    seed_legend(fig, axes[1])
    write_csv('exploratory_controls', rows)
    save(fig, 'exploratory_controls', [str(path.relative_to(ROOT))],
         'Post hoc. Per-seed condition minus reference at the same seed, pp; filled = all three seeds agree in sign, grey = mixed')


def input_sensitivity_figure():
    """Main models rescored on changed replay inputs: ΔEER vs unchanged inputs, per condition."""
    path = ROOT / 'reports/exploratory/input_sensitivity/metrics.csv'
    m = {(r['condition'], int(r['seed']), r['variant'], r['split']): float(r['eer'])
         for r in read_csv(path) if r['subset'] == 'all'}
    variants = [('level', 'Level matched to training'), ('zero_padding', 'Padding replaced by zeros'),
                ('lowpass_7k', 'Low-passed at 7 kHz')]
    fig = plt.figure(figsize=(12.0, 3.7), layout='constrained')
    axes = fig.subplots(1, 3, sharey=True)
    rows = []
    for ax, (variant, title) in zip(axes, variants):
        items = [(LABEL[c], [100 * (m[(c, s, variant, 'replay_test')] - m[(c, s, 'none', 'replay_test')]) for s in SEEDS], INK)
                 for c in CONDITIONS]
        rows += [{'variant': variant, 'split': 'replay_test', **row} for row in paired_strip(ax, items, title, (-17, 31), 30.5)]
    axes[0].set_yticks(range(len(CONDITIONS)), [LABEL[c] for c in CONDITIONS])
    seed_legend(fig, axes[2])
    write_csv('input_sensitivity_replay', rows)
    save(fig, 'input_sensitivity', [str(path.relative_to(ROOT))],
         'Post hoc. Replay EER with changed inputs minus unchanged inputs, same run, pp; selected checkpoints; '
         'filled = all three seeds agree in sign, grey = mixed')


def results_delta_figure():
    """One ΔEER figure for every training comparison: main conditions vs baseline, then the
    post-hoc controls vs their reference (labelled post hoc, separated by a rule)."""
    main = {(d['condition'], int(d['seed']), d['split']): float(d['delta_pp'])
            for d in read_csv(ROOT / 'reports/results/paired_deltas.csv') if d['metric'] == 'eer'}
    path = ROOT / 'reports/exploratory/results/paired_deltas.csv'
    post = {(d['condition'], d['reference'], int(d['seed']), d['split']): float(d['delta_pp'])
            for d in read_csv(path) if d['metric'] == 'eer'}
    colour = {'room': TEAL, 'noise': ORANGE}
    main_rows = [(LABEL[c], c) for c in CONDITIONS[1:]]
    post_rows = [('synthetic room*', ('synthetic_room', 'baseline')), ('synthetic − measured room*', ('synthetic_room', 'room')),
                 ('full w/o noise − full*', ('full_without_noise', 'full')), ('noise 7 kHz LP − noise*', ('noise_lowpass', 'noise'))]
    fig = plt.figure(figsize=(8.3, 5.05), layout='constrained')
    axes = fig.subplots(1, 2, sharey=True)
    rows = []
    for ax, (split, title) in zip(axes, (('replay_test', 'Replay test'), ('clean_test', 'Clean test'))):
        items = [(label, [main[(c, s, split)] for s in SEEDS], colour.get(c, SLATE)) for label, c in main_rows]
        items += [(label, [post[(c, r, s, split)] for s in SEEDS], TEAL if c == 'synthetic_room' else INK)
                  for label, (c, r) in post_rows]
        rows += [{'split': split, **row} for row in paired_strip(ax, items, title, (-36, 64), 63)]
        ax.set_xticks([-30, -15, 0, 15, 30])
        ax.axhline(len(main_rows) - 0.5, color=GREY, linewidth=0.9, linestyle=(0, (3, 3)))
    axes[0].set_yticks(range(len(main_rows) + len(post_rows)), [l for l, _ in main_rows] + [l for l, _ in post_rows])
    fig.text(0.005, 0.012, '* post hoc', fontsize=12.5, color=SLATE, ha='left', va='bottom')
    seed_legend(fig, axes[1])
    write_csv('delta_all', rows)
    save(fig, 'delta_all', ['reports/results/paired_deltas.csv', str(path.relative_to(ROOT))],
         'Per-seed condition minus reference at the same seed, pp. Top: main conditions vs baseline. Below the rule '
         '(* post hoc): synthetic room vs baseline, then controls vs their own reference. Filled = all three seeds agree.')


def replay_cues_figure():
    """Replay's own level cue: RMS by class (training vs replay) and the level-matching rescoring."""
    clips = read_csv(ROOT / 'reports/audit/shortcut_per_clip.csv')
    path = ROOT / 'reports/exploratory/input_sensitivity/metrics.csv'
    m = {(r['condition'], int(r['seed']), r['variant'], r['split']): float(r['eer'])
         for r in read_csv(path) if r['subset'] == 'all'}
    fig = plt.figure(figsize=(8.3, 4.7), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    bins = np.arange(-40, 1, 1.5)
    data = []
    for k, (split, title) in enumerate((('train', 'Clean training'), ('replay_test', 'Replay test'))):
        ax = fig.add_subplot(grid[k, 0])
        for label, name, c in (('0', 'real', REAL), ('1', 'fake', FAKE)):
            v = [float(x['rms_dbfs']) for x in clips if x['split'] == split and x['label'] == label]
            ax.hist(v, bins=bins, histtype='step', linewidth=2, color=c, label=name if k == 0 else None)
            data.append({'split': split, 'label': name, 'median_rms_dbfs': float(np.median(v)), 'clips': len(v)})
        ax.set_title(title, fontsize=14)
        ax.set_yticks([]); ax.spines['left'].set_visible(False)
        ax.set_xlim(-40, 0)
        if k == 1:
            ax.set_xlabel('RMS level (dBFS)')
        else:
            ax.legend(frameon=False, fontsize=12.5, loc='upper left', handlelength=1.2)
    ax = fig.add_subplot(grid[:, 1])
    items = [(LABEL[c], [100 * (m[(c, s, 'level', 'replay_test')] - m[(c, s, 'none', 'replay_test')]) for s in SEEDS], ORANGE)
             for c in CONDITIONS]
    rows = paired_strip(ax, items, 'Replay level matched to training*', (-6, 22), 21.5)
    ax.set_yticks(range(len(CONDITIONS)), [LABEL[c] for c in CONDITIONS])
    ax.set_xticks([0, 5, 10])
    ax.set_xlabel('ΔEER (pp), same model')
    seed_legend(fig, ax)
    write_csv('replay_cues_rms', data)
    write_csv('replay_cues_level_delta', rows)
    save(fig, 'replay_cues', ['reports/audit/shortcut_per_clip.csv', str(path.relative_to(ROOT))],
         'Left: RMS level per clip by class. Right (* post hoc): replay EER after scaling each replay clip to the '
         'median training RMS, minus unchanged, per seed.')


def threshold_figures():
    """Baseline seed 0 (first configured seed): one figure per set, identical axes, for a progressive reveal."""
    run = ROOT / 'runs/baseline_seed0'
    cutoff = json.loads((run / 'validation_metrics.json').read_text())['cutoff']
    sources = [('validation', 'Clean validation · 1,000 clips', run / 'validation_scores.csv'),
               ('clean', 'Clean test · 1,088 clips', run / 'heldout/selected_clean_test/scores.csv'),
               ('replay', 'Replay test · 816 clips', run / 'heldout/selected_replay_test/scores.csv')]
    bins = np.arange(-22, 26.5, 1.0)
    rows = []
    for k, (key, title, path) in enumerate(sources):
        last = k == len(sources) - 1
        fig_h = 2.0 if last else 1.65
        bottom = 0.66 if last else 0.36
        fig = plt.figure(figsize=(6.9, fig_h))
        ax = fig.add_axes([0.85 / 6.9, bottom / fig_h, 5.9 / 6.9, 1.25 / fig_h])
        r = read_csv(path)
        for label, color, name in (('0', REAL, 'real'), ('1', FAKE, 'fake')):
            v = np.array([float(x['score']) for x in r if x['label'] == label])
            frac = np.histogram(v, bins)[0] / len(v)
            ax.stairs(frac, bins, color=color, linewidth=2, fill=False, linestyle='-' if name == 'real' else '--')
            ax.stairs(frac, bins, color=color, alpha=0.12, fill=True)
            rows.append({'set': title, 'class': name, 'clips': len(v), 'called_fake': int(np.sum(v >= cutoff)),
                         'median_logit': float(np.median(v))})
        ax.axvline(cutoff, color=INK, linewidth=1.6, linestyle=':')
        ax.set_xlim(-22, 26); ax.set_ylim(0, 0.4)
        ax.set_yticks([0, 0.1, 0.2, 0.3])
        ax.set_ylabel('Share')
        ax.text(-21.5, 0.395, title, fontsize=14, fontweight='semibold', va='top')
        if key == 'validation':
            ax.text(-12.5, 0.14, 'real', color=REAL, fontsize=13.5, fontweight='semibold', ha='right')
            ax.text(13.5, 0.15, 'fake', color=FAKE, fontsize=13.5, fontweight='semibold')
            ax.text(cutoff + 0.6, 0.39, 'cutoff chosen on\nclean validation', fontsize=12.5, color=INK, va='top')
        if key == 'replay':
            note(ax, 'fakes now score\nlike real speech', (-6.0, 0.2), (2.5, 0.2), color=INK)
        if last:
            ax.set_xlabel('Model score (logit; fake = positive)')
        save(fig, f'threshold_{key}', [str(path.relative_to(ROOT))],
             f'cutoff={cutoff:.4f} (closest FPR/FNR on clean validation); 1-logit bins; per-class share')
    write_csv('threshold_counts_baseline_seed0', rows)
    FACTS['baseline_seed0_cutoff'] = cutoff
    FACTS['threshold_counts'] = rows


def spectral_panel(ax, rows, label, c):
    get = lambda kind: [x for x in rows if x['label'] == label and x['comparison'] == kind]
    rep = get('replay_vs_clean_test_unpaired')
    a = get(f'{c}_vs_clean_train_paired')
    f = np.array([float(x['frequency_hz']) for x in rep]) / 1000
    ax.axhline(0, color=GREY, linewidth=0.9)
    ax.fill_between(f, [float(x['q25_db']) for x in rep], [float(x['q75_db']) for x in rep], color=GREY, alpha=0.3, linewidth=0)
    ax.plot(f, [float(x['median_db']) for x in rep], color=SLATE, linewidth=1.8, linestyle='--')
    ax.fill_between(f, [float(x['q25_db']) for x in a], [float(x['q75_db']) for x in a], color=INK, alpha=0.12, linewidth=0)
    ax.plot(f, [float(x['median_db']) for x in a], color=INK, linewidth=2.2)
    ax.set_xlim(0, 8); ax.set_ylim(-40, 35)
    ax.grid(axis='y')


def spectral_figures():
    rows = read_csv(ROOT / 'reports/signals/spectral_shift.csv')
    # Focus figure: room and full chain only.
    fig = plt.figure(figsize=(8.2, 4.75), layout='constrained')
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for r_i, label in enumerate(('real', 'fake')):
        for c_i, c in enumerate(('room', 'full')):
            ax = axes[r_i, c_i]
            spectral_panel(ax, rows, label, c)
            if r_i == 0:
                ax.set_title(f'{LABEL[c]} vs replay', fontsize=15)
            if c_i == 0:
                ax.set_ylabel(f'{label} clips\nchange (dB)')
            if r_i == 1:
                ax.set_xlabel('Frequency (kHz)')
    ax = axes[0, 0]
    # above the 20 dB gridline, inside the 35 dB top margin
    ax.text(0.25, 29.5, 'augmented vs same clip', color=INK, fontsize=12.5)
    ax.text(0.25, 22.5, 'replay vs clean test', color=SLATE, fontsize=12.5)
    note(axes[0, 0], 'replay dip', (3.0, -11), (1.0, -30), color=SLATE)
    note(axes[0, 1], 'notch near 7–7.7 kHz', (7.35, -24), (3.0, -33), color=SLATE)
    save(fig, 'spectral_focus', ['reports/signals/spectral_shift.csv', 'reports/signals/signals_provenance.json'],
         'Dashed: replay vs clean test, unpaired group medians (band: IQR). Solid: augmentation vs same clip, paired (median, IQR), 200 training clips')
    # Appendix figure: every augmentation.
    aug = CONDITIONS[1:]
    fig = plt.figure(figsize=(12.0, 4.7), layout='constrained')
    axes = fig.subplots(2, 5, sharex=True, sharey=True)
    for r_i, label in enumerate(('real', 'fake')):
        for c_i, c in enumerate(aug):
            ax = axes[r_i, c_i]
            spectral_panel(ax, rows, label, c)
            if r_i == 0:
                ax.set_title(LABEL[c], fontsize=15)
            if c_i == 0:
                ax.set_ylabel(f'{label} clips\nchange (dB)')
            if r_i == 1:
                ax.set_xlabel('Frequency (kHz)')
    save(fig, 'spectral_all', ['reports/signals/spectral_shift.csv', 'reports/signals/signals_provenance.json'],
         'As spectral_focus, for every augmentation')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path, audio, rirs, noises = example_inputs()
    stages = chain_stages(audio, rirs, noises)
    FACTS['example_clip'] = path
    cover_figure(path, stages)
    chain_strip(path, stages)
    room_figure(rirs)
    noise_figure(path, audio, noises)
    device_figure()
    codec_figure(path, audio)
    runtime_figure()
    features_figures(audio)
    shortcut_figure()
    metrics = load_metrics()
    eer_figure(metrics)
    delta_figure()
    exploratory_controls_figure()
    input_sensitivity_figure()
    results_delta_figure()
    replay_cues_figure()
    threshold_figures()
    spectral_figures()
    (OUT / 'figure_sources.json').write_text(json.dumps({'figures': SOURCES, 'facts': FACTS}, indent=2) + '\n')


if __name__ == '__main__':
    main()
