"""Task-specific heads.

Both read the same frame-rate sequence produced by the length regulator. They differ
in capacity for a reason: mel spectrograms carry far more information per frame than
52 blendshape coefficients, so the face head is deliberately shallower. Giving it
equal depth mostly buys overfitting.
"""

from __future__ import annotations

from torch import Tensor, nn

from .encoder import PositionalEncoding


class _FrameTransformer(nn.Module):
    """Shared trunk for both heads: positional encoding + transformer stack."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.positions = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        x = self.positions(x)
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        return self.norm(x)


class Postnet(nn.Module):
    """Five-layer conv residual refinement over the predicted mel.

    Tacotron-style. The coarse prediction gets the shape right, the postnet sharpens
    harmonic detail that a frame-independent linear projection cannot represent.
    """

    def __init__(self, n_mels: int = 80, channels: int = 512, n_layers: int = 5) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            in_ch = n_mels if i == 0 else channels
            out_ch = n_mels if i == n_layers - 1 else channels
            block = [nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2), nn.BatchNorm1d(out_ch)]
            if i < n_layers - 1:
                block.append(nn.Tanh())
            self.layers.append(nn.Sequential(*block))

    def forward(self, mel: Tensor) -> Tensor:
        """``(B, T, n_mels)`` -> residual of the same shape."""
        h = mel.transpose(1, 2)
        for layer in self.layers:
            h = layer(h)
        return h.transpose(1, 2)


class AudioHead(nn.Module):
    """Frame sequence -> mel spectrogram.

    Shapes:
        input  ``(B, T, D)``
        output ``(coarse, refined)``, each ``(B, T, n_mels)``
    """

    def __init__(
        self,
        d_model: int = 256,
        n_mels: int = 80,
        n_heads: int = 2,
        d_ff: int = 1024,
        n_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.trunk = _FrameTransformer(d_model, n_heads, d_ff, n_layers, dropout)
        self.projection = nn.Linear(d_model, n_mels)
        self.postnet = Postnet(n_mels)

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        h = self.trunk(x, padding_mask)
        coarse = self.projection(h)
        refined = coarse + self.postnet(coarse)
        return coarse, refined


class FaceHead(nn.Module):
    """Frame sequence -> blendshape coefficients.

    The sigmoid keeps outputs inside the rig's valid range. If you switch to 3DMM
    expression parameters, which are unbounded and roughly zero-centred, drop the
    activation and normalise the targets instead.

    Shapes:
        input  ``(B, T, D)``
        output ``(B, T, n_blendshapes)`` in ``[0, 1]``
    """

    def __init__(
        self,
        d_model: int = 256,
        n_blendshapes: int = 52,
        n_heads: int = 2,
        d_ff: int = 1024,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.trunk = _FrameTransformer(d_model, n_heads, d_ff, n_layers, dropout)
        self.projection = nn.Linear(d_model, n_blendshapes)

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        h = self.trunk(x, padding_mask)
        return self.projection(h).sigmoid()
