"""Slot reader shared by stage 1 (slot learning) and stage 2 (BGOM).

Two spaces are involved:
  * slot state s   (standard Slot Attention: GRU-updated query state, decoded in stage 1)
  * value space o  (o_k = attention-weighted mean of the values W_v F; this is the
                    observation o_t of the block design, and the space of the belief mu)

Stage 1 runs standard iterative Slot Attention (Locatello et al. 2020; SAVi predictor across
time) and additionally learns a small map v2s: o -> s (regression on the final iteration,
stop-gradient on the target). In stage 2 the belief mu lives in value space, and the read uses
the frozen stage-1 attention with query state s = v2s(mu_bar) ("prediction-as-query").

Why not make slots value-space means directly? Because then a slot loses its identity after the
first iteration (near-uniform reads all return the same global mean) and slot attention
collapses; the GRU state is what keeps slots apart. (We tried; see README, "Design notes".)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import MLP, sincos_2d


class SlotReader(nn.Module):
    def __init__(self, feature_dim: int, slot_dim: int, grid: tuple[int, int],
                 num_slots: int, hidden: int = 256, eps: float = 1e-8):
        super().__init__()
        self.feature_dim = feature_dim
        self.slot_dim = slot_dim
        self.grid = tuple(grid)
        self.num_patches = grid[0] * grid[1]
        self.num_slots = num_slots
        self.eps = eps
        self.scale = slot_dim ** -0.5

        # Input path: LN -> MLP -> + fixed 2-D position -> LN -> W_k, W_v.
        self.in_norm = nn.LayerNorm(feature_dim)
        self.in_mlp = MLP(feature_dim, hidden, hidden, num_layers=2)
        pos_dim = (hidden // 4) * 4
        pos = torch.zeros(self.num_patches, hidden)
        pos[:, :pos_dim] = sincos_2d(grid[0], grid[1], pos_dim)
        self.register_buffer("pos", pos, persistent=False)
        self.pos_proj = nn.Linear(hidden, hidden)
        self.feat_norm = nn.LayerNorm(hidden)
        self.to_k = nn.Linear(hidden, slot_dim, bias=False)
        self.to_v = nn.Linear(hidden, slot_dim, bias=False)

        # Query path (slot state space).
        self.q_norm = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.slot_mlp = MLP(slot_dim, 2 * slot_dim, slot_dim, num_layers=2, norm_input=True)

        # Learned per-slot initial states (slot 0 = background when bg_mode=fixed) + noise scale.
        self.init_slots = nn.Parameter(torch.randn(num_slots, slot_dim) * slot_dim ** -0.5)
        self.init_log_noise = nn.Parameter(torch.full((slot_dim,), -2.0))

        # Value space -> slot state (used by BGOM to turn a belief into a query).
        self.v2s = MLP(slot_dim, 2 * slot_dim, slot_dim, num_layers=2, norm_input=True)

    # ------------------------------------------------------------------ features
    def encode(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats [..., N, D] -> keys, values [..., N, d]."""
        x = self.in_mlp(self.in_norm(feats))
        x = x + self.pos_proj(self.pos.to(x.dtype))
        x = self.feat_norm(x)
        return self.to_k(x), self.to_v(x)

    # ------------------------------------------------------------------ one read
    def attend(self, state: torch.Tensor, k: torch.Tensor, v: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """state [B, K, d] (slot-state space), k/v [B, N, d].

        Returns A [B, K, N] (softmax over slots), o [B, K, d] (value space), m [B, K] (= sum_n A).
        """
        q = self.to_q(self.q_norm(state))
        logits = torch.einsum("bkd,bnd->bkn", q.float(), k.float()) * self.scale
        A = logits.softmax(dim=1)
        w = A + self.eps
        w = w / w.sum(dim=-1, keepdim=True)
        o = torch.einsum("bkn,bnd->bkd", w, v.float())
        return A, o, A.sum(dim=-1)

    def update_state(self, state: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        B, K, d = state.shape
        s = self.gru(o.reshape(B * K, d).to(state.dtype), state.reshape(B * K, d)).reshape(B, K, d)
        return s + self.slot_mlp(s)

    # ------------------------------------------------------------- iterative SA
    def initial_queries(self, batch: int, training: bool) -> torch.Tensor:
        s = self.init_slots.unsqueeze(0).expand(batch, -1, -1)
        if training:
            s = s + torch.randn_like(s) * self.init_log_noise.exp()
        return s

    def slot_attention(self, k: torch.Tensor, v: torch.Tensor, state: torch.Tensor, iters: int
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard iterative slot attention. Returns (A, o, m, state) of the last iteration;
        o is the value-space read of the last iteration (= stage-2 observation space)."""
        A = o = m = None
        for _ in range(max(1, iters)):
            A, o, m = self.attend(state, k, v)
            state = self.update_state(state, o)
        return A, o, m, state

    # ----------------------------------------------------------- param groups
    def kv_parameters(self) -> list[nn.Parameter]:
        mods = [self.in_norm, self.in_mlp, self.pos_proj, self.feat_norm, self.to_k, self.to_v]
        return [p for mod in mods for p in mod.parameters()]

    def corrector_parameters(self) -> list[nn.Parameter]:
        return [*self.gru.parameters(), *self.slot_mlp.parameters(), self.init_slots, self.init_log_noise]

    def query_parameters(self) -> list[nn.Parameter]:
        return [*self.to_q.parameters(), *self.q_norm.parameters(), *self.v2s.parameters()]
