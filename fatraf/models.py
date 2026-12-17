"""ATRAF autoencoder, Transformer and Transformer–Fourier models.

The pre-norm blocks follow the notebooks' adaptation of The Annotated
Transformer. The embedding width can differ from the number of input channels.
Inputs and outputs are batch-first, with shape (batch, time, features).
"""

import math
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F


def _initialize(model):
    for parameter in model.parameters():
        if parameter.ndim > 1:
            nn.init.xavier_uniform_(parameter)
    return model


class _Projection(nn.Module):
    def __init__(self, widths, d_model, dropout, *, decoder=False):
        super().__init__()
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in pairwise(widths))
        self.dropout = nn.Dropout(dropout)
        self.decoder = decoder
        self.d_model = d_model

    def forward(self, x):
        x = x.flatten(1)
        for i, linear in enumerate(self.linears):
            x = linear(x)
            # Standardized readings can be negative, unlike the latent targets.
            if not self.decoder or i < len(self.linears) - 1:
                x = self.dropout(F.relu(x))
        return x.unflatten(1, (-1, self.d_model))


def _widths(in_seq_len, out_seq_len, channels):
    if not (in_seq_len > out_seq_len > 0 and channels > 0):
        raise ValueError("Expected in_seq_len > out_seq_len > 0 and positive channels")
    n_in, n_out = in_seq_len * channels, out_seq_len * channels
    step = max(1, (n_in - n_out) // 4)
    return (n_in, 3 * step, 2 * step, n_out)


def make_encoder(in_seq_len, out_seq_len, channels, dropout):
    """Build just the encoder when loading an inference checkpoint."""
    return _Projection(_widths(in_seq_len, out_seq_len, channels), channels, dropout)


class Autoencoder(nn.Module):
    def __init__(self, in_seq_len, out_seq_len, channels, dropout):
        super().__init__()
        widths = _widths(in_seq_len, out_seq_len, channels)
        self.encoder = _Projection(widths, channels, dropout)
        self.decoder = _Projection(widths[::-1], channels, dropout, decoder=True)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def make_autoencoder_model(in_seq_len, out_seq_len, d_model, dropout=0.1):
    """Compress the time dimension while keeping the channel count."""
    return _initialize(Autoencoder(in_seq_len, out_seq_len, d_model, dropout))


class MultiHeadAttention(nn.Module):
    def __init__(self, h, d_model, dropout):
        super().__init__()
        if h < 1 or d_model % h:
            raise ValueError("h must be a positive divisor of d_model")
        self.h = h
        self.d_k = d_model // h
        self.p = dropout
        self.linears = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(4))

    def forward(self, x, mask=None):
        # A True entry allows attention. A (1, 1, 1, time) key mask broadcasts
        # over batches, heads and queries without building a square mask.
        q, k, v = (
            self.linears[i](x).unflatten(-1, (self.h, self.d_k)).transpose(1, 2)
            for i in range(3)
        )
        mixed = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0
        )
        return self.linears[3](mixed.transpose(1, 2).flatten(2))


class _FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class _Residual(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, operation, *args):
        return x + self.dropout(operation(self.norm(x), *args))


def _fourier_mix(x):
    # Mix time and features independently for each sample.
    return torch.fft.fft2(x, dim=(-2, -1)).real


class _Layer(nn.Module):
    def __init__(self, d_model, d_ff, dropout, heads):
        super().__init__()
        self.self_attn = (
            MultiHeadAttention(heads, d_model, dropout) if heads is not None else None
        )
        self.feed_forward = _FeedForward(d_model, d_ff, dropout)
        self.sublayer = nn.ModuleList(_Residual(d_model, dropout) for _ in range(2))

    def forward(self, x, mask):
        if self.self_attn is None:
            x = self.sublayer[0](x, _fourier_mix)
        else:
            x = self.sublayer[0](x, self.self_attn, mask)
        return self.sublayer[1](x, self.feed_forward)


class _Stack(nn.Module):
    def __init__(self, count, d_model, d_ff, dropout, heads):
        super().__init__()
        self.layers = nn.ModuleList(
            _Layer(d_model, d_ff, dropout, heads) for _ in range(count)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        frequencies = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000) / d_model)
        )
        angles = torch.arange(max_len)[:, None] * frequencies
        pe = torch.empty(max_len, d_model)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles[:, : d_model // 2].cos()
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class _Reconstructor(nn.Module):
    def __init__(self, depth, d_model, l_win, d_ff, h, dropout, *, hybrid, channels):
        super().__init__()
        if depth < 1 or d_model < 2 or l_win < 1 or d_ff < 0:
            raise ValueError("Expected N >= 1, d_model >= 2, l_win >= 1 and d_ff >= 0")
        if hybrid and depth < 2:
            raise ValueError("hybrid requires attention and at least one Fourier layer")
        d_ff = d_ff or 4 * d_model
        channels = d_model if channels is None else channels
        if channels < 1:
            raise ValueError("channels must be positive")
        # LayerNorm at width 1 would erase all signal from univariate inputs.
        self.project = (
            nn.Identity() if channels == d_model else nn.Linear(channels, d_model)
        )
        self.src_embed = nn.Sequential(PositionalEncoding(d_model, dropout, l_win))
        self.hybrid = hybrid
        if hybrid:
            self.trans = _Stack(1, d_model, d_ff, dropout, h)
            self.fnet = _Stack(depth - 1, d_model, d_ff, dropout, heads=None)
        else:
            self.encoder = _Stack(depth, d_model, d_ff, dropout, h)
        self.linear = nn.Linear(d_model, channels)

    def forward(self, src, src_mask=None):
        """Apply attention to visible keys. Zero hidden inputs before this call."""
        x = self.src_embed(self.project(src))
        if self.hybrid:
            x = self.fnet(self.trans(x, src_mask))
        else:
            x = self.encoder(x, src_mask)
        return self.linear(x)


def make_transformer_model(
    N, d_model, l_win, d_ff=0, h=1, dropout=0.1, *, channels=None
):
    """Reconstruct latent tokens with N self-attention layers."""
    return _initialize(
        _Reconstructor(
            N, d_model, l_win, d_ff, h, dropout, hybrid=False, channels=channels
        )
    )


def create_fnet_hybrid(N, d_model, l_win, d_ff=0, h=1, dropout=0.1, *, channels=None):
    """Use one self-attention layer followed by N - 1 Fourier layers."""
    return _initialize(
        _Reconstructor(
            N, d_model, l_win, d_ff, h, dropout, hybrid=True, channels=channels
        )
    )
