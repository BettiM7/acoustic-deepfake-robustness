"""Fixed log-mel representation and global clean-training normalization."""
import numpy as np
import torch
from torch import nn

from .config import CONFIG


class LogMel(nn.Module):
    def __init__(self, max_hz=None):
        """max_hz overrides the configured upper mel edge (post-hoc fmax control only)."""
        super().__init__()
        c = {**CONFIG['features'], **({'max_hz': max_hz} if max_hz is not None else {})}
        self.n_fft, self.hop = c['fft_samples'], c['hop_samples']
        self.register_buffer('window', torch.hann_window(c['window_samples'], periodic=True))
        # HTK scale, triangular filters on the FFT's actual frequency bins.
        hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
        mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
        edges = mel_to_hz(np.linspace(hz_to_mel(c['min_hz']), hz_to_mel(c['max_hz']), c['mel_bins'] + 2))
        bins = np.fft.rfftfreq(self.n_fft, 1 / CONFIG['audio']['sample_rate_hz'])
        lower = (bins[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
        upper = (edges[2:, None] - bins[None, :]) / (edges[2:, None] - edges[1:-1, None])
        bank = np.maximum(0, np.minimum(lower, upper)).astype('float32')
        if np.any(bank.sum(axis=1) <= 0):
            raise ValueError('Empty mel filter; revise the lower frequency bound')
        self.register_buffer('bank', torch.from_numpy(bank))
        self.floor = c['log_floor']

    def forward(self, waveform):
        # torch.stft pads the 400-sample window to 512; center=False gives 197 frames.
        spectrum = torch.stft(waveform, self.n_fft, self.hop, len(self.window), self.window,
                              center=False, return_complex=True).abs().square()
        return torch.log(torch.matmul(self.bank, spectrum).clamp_min(self.floor))


def fit_normalization(clean_clips, feature=None):
    """Fit scalar population moments; exclude frames touching right padding.

    clean_clips yields (waveform, valid_samples), and must contain training clips only.
    STFT frames occupy 512 input samples even though the window is 400 samples.
    """
    feature = feature or LogMel()
    count = 0
    total = total_sq = 0.0
    with torch.no_grad():
        for waveform, valid_samples in clean_clips:
            values = feature(torch.as_tensor(waveform, dtype=torch.float32))
            frames = max(0, 1 + (int(valid_samples) - feature.n_fft) // feature.hop)
            values = values[:, :frames].double()
            count += values.numel()
            total += values.sum().item()
            total_sq += values.square().sum().item()
    if count == 0:
        raise ValueError('No complete non-padded frames')
    mean = total / count
    std = max(0., total_sq / count - mean * mean) ** .5
    if std <= 0:
        raise ValueError('Normalization standard deviation is zero')
    return {'mean': mean, 'std': std, 'count': count}
