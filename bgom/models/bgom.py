"""Belief-Gated Object Memory (BGOM).

One filtering step, for every slot k (all maths element-wise over the belief dim d):

  1. prior        mu_bar = f_theta(mu),  log Q = g_Q(mu),  Sigma_bar = Sigma + Q
  2. read         A = softmax_k(W_q mu_bar . W_k F / sqrt d),  o_k = sum_n A_kn W_v F_n / sum_n A_kn
  3. occlusion    pi_k = softmax_n(phi(mu_bar_k)),  c_k = sum_n pi_kn * sum_{j != k, j != bg} A_jn
  4. obs. noise   log R = g_R(c, m, log Sigma_bar)          (never sees o - mu_bar by default)
  5. update       Kg = Sigma_bar / (Sigma_bar + R),  mu = mu_bar + Kg (o - mu_bar),  Sigma = (1 - Kg) Sigma_bar
  6. surprise     NLL of o under N(mu_bar, Sigma_bar + R)

Everything after the dynamics transformer runs in fp32 and in log-space:
  Kg = sigmoid(log Sigma_bar - log R),  log Sigma = log Sigma_bar - softplus(log Sigma_bar - log R).

Ablation switches (see configs/ablations):
  gate      kalman | sigmoid (TSA-like free gate, same inputs/params as g_R) | none (always trust o)
  r_inputs  any subset of [c, m, logS, err]    ('err' = log (o - mu_bar)^2, ablation 2)
  q_mode    learned | const | zero
  memory_unit slot | patch  (fixed spatial regions instead of slots, ablation 7)
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, init_last_layer, sincos_2d
from .slot_reader import SlotReader

_VALID_R_INPUTS = {"c", "m", "logS", "err"}


class SlotDynamics(nn.Module):
    """f_theta: transformer over the K slots (lets objects interact); predicts a residual."""

    def __init__(self, slot_dim: int, width: int = 256, depth: int = 4, heads: int = 4,
                 mlp_ratio: float = 4.0, dropout: float = 0.0, num_slot_pos: int = 0):
        super().__init__()
        self.inp = nn.Linear(slot_dim, width)
        self.slot_pos = nn.Parameter(torch.zeros(num_slot_pos, width)) if num_slot_pos > 0 else None
        layer = nn.TransformerEncoderLayer(width, heads, int(width * mlp_ratio), dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, slot_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inp(mu)
        if self.slot_pos is not None:
            x = x + self.slot_pos.unsqueeze(0)
        h = self.out_norm(self.blocks(x))
        return mu + self.out(h).to(mu.dtype), h


class BGOM(nn.Module):
    def __init__(self, cfg: Any, feature_dim: int, grid: tuple[int, int]):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.slot_dim)
        self.slot_dim = d
        self.grid = tuple(grid)
        self.num_patches = grid[0] * grid[1]
        self.memory_unit = cfg.get("memory_unit", "slot")
        self.gate_type = cfg.get("gate", "kalman")
        self.q_mode = cfg.get("q_mode", "learned")
        self.q_input = cfg.get("q_input", "mu")
        self.r_inputs = list(cfg.get("r_inputs", ["c", "m", "logS"]))
        self.bg_mode = cfg.get("bg_mode", "fixed")
        self.lv_min = float(cfg.get("logvar_min", -9.0))
        self.lv_max = float(cfg.get("logvar_max", 9.0))
        self.init_iters = int(cfg.get("init_iters", 3))
        self.read_iters = int(cfg.get("read_iters", 1))
        # Anti-collapse: the read is a fixed "sensor" w.r.t. the belief (no gradient through the
        # attention weights into mu_bar / W_q). Without it, and without a decoder, the model can
        # learn to steer its own queries so that every observation becomes the predictable global
        # mean. Values (W_v F) still carry gradient-free targets; see README, "Collapse".
        self.read_stopgrad = bool(cfg.get("read_stopgrad", True))
        hidden = int(cfg.get("head_hidden", 256))
        if self.gate_type not in {"kalman", "sigmoid", "none"}:
            raise ValueError(f"unknown gate {self.gate_type}")
        if self.q_mode not in {"learned", "const", "zero"}:
            raise ValueError(f"unknown q_mode {self.q_mode}")
        bad = set(self.r_inputs) - _VALID_R_INPUTS
        if bad:
            raise ValueError(f"unknown r_inputs {bad}")

        if self.memory_unit == "patch":
            gr = tuple(cfg.get("patch_regions", [4, 4]))
            if grid[0] % gr[0] or grid[1] % gr[1]:
                raise ValueError("patch_regions must divide the patch grid")
            self.num_slots = gr[0] * gr[1]
            self.bg_mode = "none"
            self.register_buffer("region_A", self._region_matrix(grid, gr), persistent=False)
        elif self.memory_unit == "slot":
            self.num_slots = int(cfg.num_slots)
        else:
            raise ValueError(f"unknown memory_unit {self.memory_unit}")

        self.reader = SlotReader(feature_dim, d, grid, self.num_slots if self.memory_unit == "slot" else 1)

        dyn = cfg.get("dynamics", {})
        self.dynamics = SlotDynamics(
            d, width=int(dyn.get("width", 256)), depth=int(dyn.get("depth", 4)),
            heads=int(dyn.get("heads", 4)), mlp_ratio=float(dyn.get("mlp_ratio", 4.0)),
            dropout=float(dyn.get("dropout", 0.0)),
            num_slot_pos=self.num_slots if self.memory_unit == "patch" else 0)
        width = int(dyn.get("width", 256))

        # Process noise Q.
        if self.q_mode == "learned":
            q_in = width if self.q_input == "dyn_hidden" else d
            self.g_Q = MLP(q_in, hidden, d, num_layers=2, norm_input=True)
            init_last_layer(self.g_Q, 0.0, -4.0)
        elif self.q_mode == "const":
            self.logQ_const = nn.Parameter(torch.full((d,), -4.0))

        # Observation noise R (and the free sigmoid gate for ablation 1).
        r_in = sum({"c": 1, "m": 1, "logS": d, "err": d}[x] for x in self.r_inputs)
        if r_in > 0:
            self.g_R = MLP(r_in, hidden, d, num_layers=3)
            init_last_layer(self.g_R, 1e-3, -3.0)
        else:
            self.logR_const = nn.Parameter(torch.full((d,), -3.0))
        if self.gate_type == "sigmoid":
            self.gate_head = MLP(max(r_in, 1), hidden, d, num_layers=3)
            init_last_layer(self.gate_head, 1e-3, 1.0)

        # Footprint phi: belief -> distribution over patches (dot product with learned position keys).
        fd = int(cfg.get("footprint_dim", 64))
        self.phi = MLP(d, hidden, fd, num_layers=2, norm_input=True)
        self.fp_pos = nn.Parameter(sincos_2d(grid[0], grid[1], fd))
        self.fp_scale = nn.Parameter(torch.tensor(float(fd) ** -0.5))

        self.logS0 = nn.Parameter(torch.full((d,), float(cfg.get("init_logS", -2.0))))

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _region_matrix(grid: tuple[int, int], regions: tuple[int, int]) -> torch.Tensor:
        h, w = grid
        rh, rw = h // regions[0], w // regions[1]
        ids = torch.arange(h * w)
        r = (ids // w) // rh * regions[1] + (ids % w) // rw
        return F.one_hot(r, regions[0] * regions[1]).T.float()   # [K, N]

    def freeze_stage1(self, freeze_kv: bool = True, train_wq: bool = True) -> None:
        if freeze_kv:
            for p in self.reader.kv_parameters():
                p.requires_grad_(False)
            for p in self.reader.corrector_parameters():
                p.requires_grad_(False)
        for p in self.reader.query_parameters():
            p.requires_grad_(train_wq)

    def load_stage1(self, state_dict: dict) -> None:
        reader_sd = {k[len("reader."):]: v for k, v in state_dict.items() if k.startswith("reader.")}
        if not reader_sd:
            raise ValueError("stage-1 checkpoint has no 'reader.*' weights")
        if self.memory_unit == "patch":
            reader_sd = {k: v for k, v in reader_sd.items() if k not in ("init_slots",)}
        missing, unexpected = self.reader.load_state_dict(reader_sd, strict=False)
        missing = [m for m in missing if not (self.memory_unit == "patch" and m == "init_slots")]
        if missing or unexpected:
            raise ValueError(f"stage-1 load mismatch: missing={missing} unexpected={unexpected}")

    def _clamp(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(self.lv_min, self.lv_max)

    # ------------------------------------------------------------ components
    def encode(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats [B, T, N, D] -> k, v [B, T, N, d] (no grad if the input path is frozen)."""
        frozen = not any(p.requires_grad for p in self.reader.kv_parameters())
        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
            return self.reader.encode(feats)

    def process_noise(self, mu: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.q_mode == "zero":
            return torch.full_like(mu, self.lv_min)
        if self.q_mode == "const":
            return self._clamp(self.logQ_const.float().expand_as(mu))
        x = h if self.q_input == "dyn_hidden" else mu
        return self._clamp(self.g_Q(x).float())

    def predict(self, mu: torch.Tensor, logS: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prior step: returns (mu_bar, logS_bar, logQ), fp32."""
        mu_bar, h = self.dynamics(mu)
        mu_bar = mu_bar.float()
        logQ = self.process_noise(mu.float(), h.float())
        logS_bar = self._clamp(torch.logaddexp(logS.float(), logQ))
        return mu_bar, logS_bar, logQ

    def read(self, mu_bar: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        if self.memory_unit == "patch":
            B = k.shape[0]
            A = self.region_A.unsqueeze(0).expand(B, -1, -1)
            w = A / A.sum(-1, keepdim=True)
            o = torch.einsum("bkn,bnd->bkd", w, v.float())
            return A, o, A.sum(-1)
        q = mu_bar.detach() if self.read_stopgrad else mu_bar
        state = self.reader.v2s(q)
        A = o = m = None
        for i in range(max(1, self.read_iters)):
            A, o, m = self.reader.attend(state, k, v)
            if i + 1 < self.read_iters:          # optional SAVi-style refinement of *where* to look
                state = self.reader.update_state(state, o)
        return A, o.float(), m

    def footprint(self, mu_bar: torch.Tensor) -> torch.Tensor:
        """log pi [B, K, N]."""
        if self.memory_unit == "patch":
            return torch.log(self.region_A / self.region_A.sum(-1, keepdim=True) + 1e-12
                             ).unsqueeze(0).expand(mu_bar.shape[0], -1, -1)
        z = self.phi(mu_bar)
        logits = torch.einsum("bkf,nf->bkn", z, self.fp_pos) * self.fp_scale
        return logits.float().log_softmax(dim=-1)

    def bg_onehot(self, m0: torch.Tensor) -> torch.Tensor:
        """[B, K] one-hot of the background slot (all zeros when bg_mode=none)."""
        B, K = m0.shape
        if self.bg_mode == "none":
            return torch.zeros_like(m0)
        if self.bg_mode == "fixed":
            idx = torch.zeros(B, dtype=torch.long, device=m0.device)
        elif self.bg_mode == "auto":
            idx = m0.argmax(dim=1)
        else:
            raise ValueError(f"unknown bg_mode {self.bg_mode}")
        return F.one_hot(idx, K).to(m0.dtype)

    @staticmethod
    def occlusion_evidence(A: torch.Tensor, logpi: torch.Tensor, bg: torch.Tensor) -> torch.Tensor:
        """c_k = sum_n pi_kn * sum_{j != k, j != bg} A_jn.  A, logpi: [B, K, N]; bg: [B, K]."""
        A_bg = (bg.unsqueeze(-1) * A).sum(dim=1, keepdim=True)              # [B, 1, N]
        others = 1.0 - A - A_bg * (1.0 - bg).unsqueeze(-1)
        others = others.clamp(min=0.0)
        return (logpi.exp() * others).sum(dim=-1)

    def _noise_inputs(self, c, m, logS_bar, err_logsq) -> torch.Tensor | None:
        feats = []
        for name in self.r_inputs:
            if name == "c":
                feats.append(c.unsqueeze(-1))
            elif name == "m":
                feats.append((m * self.num_slots / self.num_patches).unsqueeze(-1))
            elif name == "logS":
                feats.append(logS_bar / 5.0)
            elif name == "err":
                feats.append(err_logsq / 5.0)
        return torch.cat(feats, dim=-1) if feats else None

    # ----------------------------------------------------------------- filter
    def init_state(self, k0: torch.Tensor, v0: torch.Tensor) -> dict:
        B = k0.shape[0]
        if self.memory_unit == "patch":
            A, o, m = self.read(None, k0, v0)  # type: ignore[arg-type]
        else:
            q = self.reader.initial_queries(B, training=False)
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.reader.init_slots.requires_grad):
                A, o, m, _ = self.reader.slot_attention(k0, v0, q.to(k0.dtype), self.init_iters)
        mu = o.float()
        logS = self.logS0.float().expand_as(mu)
        return {"mu": mu, "logS": logS, "A": A.float(), "m": m.float(), "bg": self.bg_onehot(m.float())}

    def step(self, mu: torch.Tensor, logS: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor,
             bg: torch.Tensor) -> dict:
        mu_bar, logS_bar, logQ = self.predict(mu, logS)
        with torch.autocast(device_type=mu_bar.device.type, enabled=False):
            A, o, m = self.read(mu_bar, k_t, v_t)
            A, m = A.float(), m.float()
            logpi = self.footprint(mu_bar).float()
            c = self.occlusion_evidence(A, logpi, bg)
            err_logsq = torch.log((o - mu_bar) ** 2 + 1e-6) if "err" in self.r_inputs else None
            x = self._noise_inputs(c, m, logS_bar, err_logsq)
            if x is None:
                logR = self._clamp(self.logR_const.float().expand_as(mu_bar))
            else:
                logR = self._clamp(self.g_R(x).float())

            if self.gate_type == "kalman":
                gate_logit = logS_bar - logR
            elif self.gate_type == "sigmoid":
                xin = x if x is not None else torch.zeros_like(c).unsqueeze(-1)
                gate_logit = self.gate_head(xin).float()
            else:
                gate_logit = None

            if gate_logit is None:          # memoryless: belief := observation
                Kg = torch.ones_like(mu_bar)
                mu_new = o
                logS_new = logR
            else:
                Kg = torch.sigmoid(gate_logit)
                mu_new = mu_bar + Kg * (o - mu_bar)
                logS_new = self._clamp(logS_bar - F.softplus(gate_logit))
            logV = torch.logaddexp(logS_bar, logR)
        return {
            "mu_bar": mu_bar, "logS_bar": logS_bar, "logQ": logQ, "logR": logR, "logV": logV,
            "o": o, "A": A, "m": m, "c": c, "logpi": logpi, "Kg": Kg, "gate": Kg.mean(-1),
            "mu": mu_new, "logS": logS_new,
        }

    def forward(self, feats: torch.Tensor | None = None, kv: tuple | None = None,
                keep: tuple[str, ...] | None = None) -> dict:
        """Run the filter over a clip.

        feats [B, T, N, D] (or precomputed kv=(k, v) each [B, T, N, d]).
        Returns a dict of tensors stacked over t = 1..T-1 (shape [B, T-1, ...]) plus
        'init' (the t = 0 state). `keep` limits which per-step tensors are stored.
        """
        k, v = kv if kv is not None else self.encode(feats)
        T = k.shape[1]
        init = self.init_state(k[:, 0], v[:, 0])
        mu, logS, bg = init["mu"], init["logS"], init["bg"]
        outs: dict[str, list] = {}
        for t in range(1, T):
            s = self.step(mu, logS, k[:, t], v[:, t], bg)
            mu, logS = s["mu"], s["logS"]
            for key, val in s.items():
                if keep is None or key in keep:
                    outs.setdefault(key, []).append(val)
        res = {key: torch.stack(vals, dim=1) for key, vals in outs.items()}
        res["init"] = init
        res["bg"] = bg
        return res

    def rollout(self, mu: torch.Tensor, logS: torch.Tensor, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Open-loop prediction (no observations). mu, logS [..., K, d] -> [H, ..., K, d] each."""
        lead = mu.shape[:-2]
        mu = mu.reshape(-1, *mu.shape[-2:])
        logS = logS.reshape(-1, *logS.shape[-2:])
        mus, logSs = [], []
        for _ in range(horizon):
            mu, logS, _ = self.predict(mu, logS)
            mus.append(mu.reshape(*lead, *mu.shape[-2:]))
            logSs.append(logS.reshape(*lead, *logS.shape[-2:]))
        return torch.stack(mus), torch.stack(logSs)


def build_bgom(cfg: Any) -> BGOM:
    data = cfg.data
    model = BGOM(cfg.model, feature_dim=int(data.feature_dim), grid=tuple(data.grid))
    return model
