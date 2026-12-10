"""Stage 1: learn the slot reader (W_k, W_v, init) with a DINOSAUR-style feature decoder.

This is the only stage with a decoder. It reconstructs the frozen encoder features
F_t from the slots of each step (MLP broadcast decoder with alpha-mixing over slots),
and carries slots across time with a small transformer predictor (SAVi/VideoSAUR).
After training, W_k / W_v (and the input MLP) are frozen and re-used by BGOM.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, sincos_2d
from .slot_reader import SlotReader


class MLPBroadcastDecoder(nn.Module):
    """DINOSAUR MLP decoder: every slot is broadcast to all N patches (+ position),
    decoded to D+1 values; the last channel is an alpha logit, softmaxed over slots."""

    def __init__(self, slot_dim: int, feature_dim: int, num_patches: int, grid: tuple[int, int],
                 hidden: int = 1024, layers: int = 3):
        super().__init__()
        if slot_dim % 4 != 0:
            raise ValueError("slot_dim must be divisible by 4")
        self.pos = nn.Parameter(sincos_2d(grid[0], grid[1], slot_dim))
        self.mlp = MLP(slot_dim, hidden, feature_dim + 1, num_layers=layers)
        self.num_patches = num_patches

    def forward(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # slots [B, K, d] -> recon [B, N, D], alpha [B, K, N]
        x = slots.unsqueeze(2) + self.pos.unsqueeze(0).unsqueeze(0)          # [B, K, N, d]
        out = self.mlp(x)                                                     # [B, K, N, D+1]
        feats, alpha_logit = out[..., :-1], out[..., -1]
        alpha = alpha_logit.softmax(dim=1)
        recon = (alpha.unsqueeze(-1) * feats).sum(dim=1)
        return recon, alpha


class SlotPredictor(nn.Module):
    """Transformer over slots used to initialise the next step's queries."""

    def __init__(self, slot_dim: int, depth: int = 1, heads: int = 4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(slot_dim, heads, 4 * slot_dim, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False) if depth > 0 else None

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        return slots if self.net is None else self.net(slots)


class VideoSlotAutoencoder(nn.Module):
    def __init__(self, feature_dim: int, slot_dim: int, num_slots: int, grid: tuple[int, int],
                 iters: int = 3, decoder_hidden: int = 1024, decoder_layers: int = 3,
                 predictor_depth: int = 1, reader_hidden: int = 256):
        super().__init__()
        self.reader = SlotReader(feature_dim, slot_dim, grid, num_slots, hidden=reader_hidden)
        self.decoder = MLPBroadcastDecoder(slot_dim, feature_dim, grid[0] * grid[1], grid,
                                           hidden=decoder_hidden, layers=decoder_layers)
        self.predictor = SlotPredictor(slot_dim, depth=predictor_depth)
        self.iters = iters

    @staticmethod
    def target(feats: torch.Tensor) -> torch.Tensor:
        # Per-patch LayerNorm (no affine) of the frozen features as reconstruction target.
        return F.layer_norm(feats.float(), feats.shape[-1:])

    def forward(self, feats: torch.Tensor) -> dict:
        """feats [B, T, N, D]. Returns loss and per-step attention/slots."""
        B, T, N, D = feats.shape
        k, v = self.reader.encode(feats)
        slots = self.reader.initial_queries(B, self.training)
        losses, v2s_losses, attns, all_slots, alphas = [], [], [], [], []
        for t in range(T):
            A, o, m, state = self.reader.slot_attention(k[:, t], v[:, t], slots, self.iters)
            recon, alpha = self.decoder(state)
            losses.append(F.mse_loss(recon.float(), self.target(feats[:, t])))
            # v2s: value-space read -> slot state; lets stage 2 query from a value-space belief.
            v2s_losses.append(F.mse_loss(self.reader.v2s(o.detach()).float(), state.detach().float()))
            attns.append(A)
            alphas.append(alpha)
            all_slots.append(o)
            slots = self.predictor(state)
        recon_loss = torch.stack(losses).mean()
        v2s_loss = torch.stack(v2s_losses).mean()
        return {
            "loss": recon_loss + v2s_loss,
            "recon": recon_loss.detach(),
            "v2s": v2s_loss.detach(),
            "attn": torch.stack(attns, 1),      # [B, T, K, N]
            "alpha": torch.stack(alphas, 1),    # [B, T, K, N]
            "obs": torch.stack(all_slots, 1),   # [B, T, K, d]  value-space reads
        }
