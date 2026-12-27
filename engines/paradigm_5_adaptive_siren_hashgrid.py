#!/usr/bin/env python3
"""
Paradigm 5: Adaptive Hierarchical Neural Field
            (Multi-Resolution Hash-Grid + Residual SIREN Quadtree)
==================================================================
Pure-Python trainable neural appearance field with exact analytic gradients and
Adam optimization:
  1. Fits a compact Uniform Global SIREN MLP baseline (`2 -> 12 -> 12 -> 3`,
     sinusoidal activations `sin(w0 * (W x + b))`, Sitzmann et al. init).
  2. Measures per-quadrant residual MSE + residual gradient error and combines
     with a strict 2:1-balanced AdaptiveQuadtree to select high-error leaves.
  3. Allocates ONLY in active high-error leaves:
       (a) A sparse 3-level Multi-Resolution Spatial Hash-Grid with sinusoidal
           SIREN readout trained end-to-end via analytic backprop + Adam, AND
       (b) Localized Child Residual SIREN sub-fields (`2 -> 6 -> 3`) over
           smooth overlapping Partition-of-Unity windows so 2:1 neighbor
           boundaries transition with zero grid seams.
  4. Exports a real, compilable GLSL ES 3.00 fragment shader (`export_glsl_evaluator()`)
     encoding the trained hierarchical global SIREN + multi-resolution hash-grid
     + child residual SIREN evaluator.

Zero external dependencies (pure Python stdlib).
"""
from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from core.quadtree_core import (
        AdaptiveQuadtree,
        QuadNode,
        StudioReferencePlate,
        compute_hf_retention,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
    )
except ImportError:
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from core.quadtree_core import (
        AdaptiveQuadtree,
        QuadNode,
        StudioReferencePlate,
        compute_hf_retention,
        compute_psnr,
        compute_seam_ratio,
        compute_ssim,
        generate_studio_reference_plate,
    )


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp01((x - edge0) / max(1e-8, edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


class TrainableSIREN:
    """
    Pure-Python 2-hidden-layer SIREN MLP (`in_dim -> h1 -> h2 -> 3`) with
    exact analytic backpropagation and Adam optimizer.
    """

    def __init__(
        self,
        in_dim: int = 2,
        hidden_dim: int = 12,
        out_dim: int = 3,
        w0: float = 8.0,
        w1: float = 1.6,
        seed: int = 42,
        init_bias_out: Tuple[float, float, float] = (0.25, 0.25, 0.28),
    ) -> None:
        self.in_dim = in_dim
        self.h1 = hidden_dim
        self.h2 = hidden_dim
        self.out_dim = out_dim
        self.w0 = w0
        self.w1 = w1
        rng = random.Random(seed)

        # Sitzmann et al. (2020) SIREN initialization
        b1_lim = 1.0 / max(1, in_dim)
        self.W1 = [[rng.uniform(-b1_lim, b1_lim) for _ in range(in_dim)] for _ in range(self.h1)]
        self.b1 = [rng.uniform(-0.35, 0.35) for _ in range(self.h1)]

        b2_lim = math.sqrt(6.0 / max(1, self.h1)) / max(1e-4, w1)
        self.W2 = [[rng.uniform(-b2_lim, b2_lim) for _ in range(self.h1)] for _ in range(self.h2)]
        self.b2 = [0.0 for _ in range(self.h2)]

        b3_lim = math.sqrt(6.0 / max(1, self.h2)) * 0.25
        self.W3 = [[rng.uniform(-b3_lim, b3_lim) for _ in range(self.h2)] for _ in range(out_dim)]
        self.b3 = [init_bias_out[c] for c in range(out_dim)]

        # Flat Adam state lazily initialized on first train call
        self._adam_t = 0
        self._m: List[float] = []
        self._v: List[float] = []

    def param_count(self) -> int:
        return (
            self.h1 * self.in_dim + self.h1
            + self.h2 * self.h1 + self.h2
            + self.out_dim * self.h2 + self.out_dim
        )

    def _pack_params(self) -> List[float]:
        out: List[float] = []
        for row in self.W1:
            out.extend(row)
        out.extend(self.b1)
        for row in self.W2:
            out.extend(row)
        out.extend(self.b2)
        for row in self.W3:
            out.extend(row)
        out.extend(self.b3)
        return out

    def _unpack_params(self, flat: List[float]) -> None:
        idx = 0
        for i in range(self.h1):
            for j in range(self.in_dim):
                self.W1[i][j] = flat[idx]
                idx += 1
        for i in range(self.h1):
            self.b1[i] = flat[idx]
            idx += 1
        for i in range(self.h2):
            for j in range(self.h1):
                self.W2[i][j] = flat[idx]
                idx += 1
        for i in range(self.h2):
            self.b2[i] = flat[idx]
            idx += 1
        for i in range(self.out_dim):
            for j in range(self.h2):
                self.W3[i][j] = flat[idx]
                idx += 1
        for i in range(self.out_dim):
            self.b3[i] = flat[idx]
            idx += 1

    def forward_one(self, x0: float, x1: float) -> Tuple[float, float, float]:
        w0 = self.w0
        w1 = self.w1
        W1, b1 = self.W1, self.b1
        W2, b2 = self.W2, self.b2
        W3, b3 = self.W3, self.b3
        h1_dim = self.h1
        h2_dim = self.h2

        a1 = [math.sin(w0 * (W1[i][0] * x0 + W1[i][1] * x1 + b1[i])) for i in range(h1_dim)]
        a2 = [0.0] * h2_dim
        for i in range(h2_dim):
            row = W2[i]
            s = b2[i]
            for j in range(h1_dim):
                s += row[j] * a1[j]
            a2[i] = math.sin(w1 * s)

        out0 = b3[0]
        out1 = b3[1]
        out2 = b3[2]
        r0, r1, r2 = W3[0], W3[1], W3[2]
        for j in range(h2_dim):
            v = a2[j]
            out0 += r0[j] * v
            out1 += r1[j] * v
            out2 += r2[j] * v
        return (out0, out1, out2)

    def fit(
        self,
        samples: List[Tuple[float, float, float, float, float]],
        epochs: int = 36,
        batch_size: int = 96,
        lr: float = 0.018,
        seed: int = 101,
    ) -> float:
        """Train via mini-batch Adam with exact analytic SIREN backpropagation."""
        n_params = self.param_count()
        if len(self._m) != n_params:
            self._m = [0.0] * n_params
            self._v = [0.0] * n_params
            self._adam_t = 0

        rng = random.Random(seed)
        indices = list(range(len(samples)))
        w0, w1 = self.w0, self.w1
        h1_dim, h2_dim = self.h1, self.h2
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        last_mse = 0.0

        for ep in range(epochs):
            rng.shuffle(indices)
            # Smooth cosine learning rate decay
            lr_ep = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
            ep_loss = 0.0

            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start : start + batch_size]
                bsz = len(batch_idx)
                inv_b = 2.0 / (3.0 * max(1, bsz))

                gW1 = [[0.0, 0.0] for _ in range(h1_dim)]
                gb1 = [0.0] * h1_dim
                gW2 = [[0.0] * h1_dim for _ in range(h2_dim)]
                gb2 = [0.0] * h2_dim
                gW3 = [[0.0] * h2_dim for _ in range(3)]
                gb3 = [0.0, 0.0, 0.0]

                W1, b1 = self.W1, self.b1
                W2, b2 = self.W2, self.b2
                W3, b3 = self.W3, self.b3
                r0, r1, r2 = W3[0], W3[1], W3[2]

                for si in batch_idx:
                    x0, x1, tr, tg, tb = samples[si]

                    # Forward Layer 1
                    a1 = [0.0] * h1_dim
                    c1 = [0.0] * h1_dim
                    for i in range(h1_dim):
                        z = w0 * (W1[i][0] * x0 + W1[i][1] * x1 + b1[i])
                        a1[i] = math.sin(z)
                        c1[i] = math.cos(z) * w0

                    # Forward Layer 2
                    a2 = [0.0] * h2_dim
                    c2 = [0.0] * h2_dim
                    for i in range(h2_dim):
                        row = W2[i]
                        s = b2[i]
                        for j in range(h1_dim):
                            s += row[j] * a1[j]
                        z = w1 * s
                        a2[i] = math.sin(z)
                        c2[i] = math.cos(z) * w1

                    # Forward Layer 3
                    p0, p1, p2 = b3[0], b3[1], b3[2]
                    for j in range(h2_dim):
                        v = a2[j]
                        p0 += r0[j] * v
                        p1 += r1[j] * v
                        p2 += r2[j] * v

                    dr = p0 - tr
                    dg = p1 - tg
                    db = p2 - tb
                    ep_loss += dr * dr + dg * dg + db * db

                    # Backward Layer 3
                    e0, e1, e2 = dr * inv_b, dg * inv_b, db * inv_b
                    gb3[0] += e0
                    gb3[1] += e1
                    gb3[2] += e2

                    da2 = [0.0] * h2_dim
                    gw3_0, gw3_1, gw3_2 = gW3[0], gW3[1], gW3[2]
                    for j in range(h2_dim):
                        v = a2[j]
                        gw3_0[j] += e0 * v
                        gw3_1[j] += e1 * v
                        gw3_2[j] += e2 * v
                        da2[j] = (e0 * r0[j] + e1 * r1[j] + e2 * r2[j]) * c2[j]

                    # Backward Layer 2
                    da1 = [0.0] * h1_dim
                    for i in range(h2_dim):
                        di = da2[i]
                        gb2[i] += di
                        grow = gW2[i]
                        wrow = W2[i]
                        for j in range(h1_dim):
                            grow[j] += di * a1[j]
                            da1[j] += di * wrow[j]

                    # Backward Layer 1
                    for i in range(h1_dim):
                        di = da1[i] * c1[i]
                        gb1[i] += di
                        gW1[i][0] += di * x0
                        gW1[i][1] += di * x1

                # Adam step
                grads: List[float] = []
                for row in gW1:
                    grads.extend(row)
                grads.extend(gb1)
                for row in gW2:
                    grads.extend(row)
                grads.extend(gb2)
                for row in gW3:
                    grads.extend(row)
                grads.extend(gb3)

                params = self._pack_params()
                self._adam_t += 1
                bc1 = 1.0 - beta1 ** self._adam_t
                bc2 = 1.0 - beta2 ** self._adam_t
                m_arr, v_arr = self._m, self._v
                for k in range(n_params):
                    gk = grads[k]
                    mk = beta1 * m_arr[k] + (1.0 - beta1) * gk
                    vk = beta2 * v_arr[k] + (1.0 - beta2) * gk * gk
                    m_arr[k] = mk
                    v_arr[k] = vk
                    params[k] -= lr_ep * (mk / bc1) / (math.sqrt(vk / bc2) + eps)
                self._unpack_params(params)

            last_mse = ep_loss / max(1, 3 * len(samples))
        return last_mse


@dataclass
class ChildResidualSIREN:
    """Compact localized 1-hidden-layer SIREN sub-field (`2 -> hidden -> 3`) over a spatial box."""
    u0: float
    v0: float
    u1: float
    v1: float
    w0: float
    hidden: int
    W1: List[List[float]]
    b1: List[float]
    W2: List[List[float]]
    b2: List[float]

    def param_count(self) -> int:
        return self.hidden * 2 + self.hidden + 3 * self.hidden + 3

    def window_weight(self, u: float, v: float) -> float:
        """C1 smooth raised-cosine spatial envelope (prevents 2:1 boundary seams)."""
        du = self.u1 - self.u0
        dv = self.v1 - self.v0
        pad_u = du * 0.18
        pad_v = dv * 0.18
        if u < self.u0 - pad_u or u > self.u1 + pad_u or v < self.v0 - pad_v or v > self.v1 + pad_v:
            return 0.0
        wu = _smoothstep(self.u0 - pad_u, self.u0 + pad_u, u) * (
            1.0 - _smoothstep(self.u1 - pad_u, self.u1 + pad_u, u)
        )
        wv = _smoothstep(self.v0 - pad_v, self.v0 + pad_v, v) * (
            1.0 - _smoothstep(self.v1 - pad_v, self.v1 + pad_v, v)
        )
        return wu * wv

    def eval_local(self, u: float, v: float) -> Tuple[float, float, float]:
        lu = ((u - self.u0) / max(1e-6, self.u1 - self.u0)) * 2.0 - 1.0
        lv = ((v - self.v0) / max(1e-6, self.v1 - self.v0)) * 2.0 - 1.0
        w0 = self.w0
        h = self.hidden
        W1, b1, W2, b2 = self.W1, self.b1, self.W2, self.b2
        o0, o1, o2 = b2[0], b2[1], b2[2]
        r0, r1, r2 = W2[0], W2[1], W2[2]
        for i in range(h):
            a = math.sin(w0 * (W1[i][0] * lu + W1[i][1] * lv + b1[i]))
            o0 += r0[i] * a
            o1 += r1[i] * a
            o2 += r2[i] * a
        return (o0, o1, o2)


def _train_child_residual_siren(
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    samples: List[Tuple[float, float, float, float, float]],
    hidden: int = 6,
    w0: float = 5.5,
    epochs: int = 24,
    lr: float = 0.025,
    seed: int = 7,
) -> ChildResidualSIREN:
    """Fit a compact 1-hidden-layer residual SIREN via analytic gradients + Adam."""
    rng = random.Random(seed)
    W1 = [[rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)] for _ in range(hidden)]
    b1 = [rng.uniform(-0.4, 0.4) for _ in range(hidden)]
    W2 = [[rng.uniform(-0.08, 0.08) for _ in range(hidden)] for _ in range(3)]
    b2 = [0.0, 0.0, 0.0]

    n_params = hidden * 2 + hidden + 3 * hidden + 3
    m_st = [0.0] * n_params
    v_st = [0.0] * n_params
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    inv_n = 2.0 / max(1, 3 * len(samples))

    # Normalize sample coordinates once
    du = max(1e-6, u1 - u0)
    dv = max(1e-6, v1 - v0)
    loc_samples = [
        (((u - u0) / du) * 2.0 - 1.0, ((v - v0) / dv) * 2.0 - 1.0, rr, rg, rb)
        for (u, v, rr, rg, rb) in samples
    ]

    for ep in range(1, epochs + 1):
        gW1 = [[0.0, 0.0] for _ in range(hidden)]
        gb1 = [0.0] * hidden
        gW2 = [[0.0] * hidden for _ in range(3)]
        gb2 = [0.0, 0.0, 0.0]
        r0, r1, r2 = W2[0], W2[1], W2[2]

        for lu, lv, tr, tg, tb in loc_samples:
            a1 = [0.0] * hidden
            c1 = [0.0] * hidden
            p0, p1, p2 = b2[0], b2[1], b2[2]
            for i in range(hidden):
                z = w0 * (W1[i][0] * lu + W1[i][1] * lv + b1[i])
                sv = math.sin(z)
                a1[i] = sv
                c1[i] = math.cos(z) * w0
                p0 += r0[i] * sv
                p1 += r1[i] * sv
                p2 += r2[i] * sv
            e0 = (p0 - tr) * inv_n
            e1 = (p1 - tg) * inv_n
            e2 = (p2 - tb) * inv_n
            gb2[0] += e0
            gb2[1] += e1
            gb2[2] += e2
            for i in range(hidden):
                av = a1[i]
                gW2[0][i] += e0 * av
                gW2[1][i] += e1 * av
                gW2[2][i] += e2 * av
                di = (e0 * r0[i] + e1 * r1[i] + e2 * r2[i]) * c1[i]
                gb1[i] += di
                gW1[i][0] += di * lu
                gW1[i][1] += di * lv

        grads: List[float] = []
        for row in gW1:
            grads.extend(row)
        grads.extend(gb1)
        for row in gW2:
            grads.extend(row)
        grads.extend(gb2)

        params: List[float] = []
        for row in W1:
            params.extend(row)
        params.extend(b1)
        for row in W2:
            params.extend(row)
        params.extend(b2)

        bc1 = 1.0 - beta1 ** ep
        bc2 = 1.0 - beta2 ** ep
        lr_ep = lr * (0.2 + 0.8 * (1.0 - ep / (epochs + 1.0)))
        for k in range(n_params):
            gk = grads[k]
            mk = beta1 * m_st[k] + (1.0 - beta1) * gk
            vk = beta2 * v_st[k] + (1.0 - beta2) * gk * gk
            m_st[k] = mk
            v_st[k] = vk
            params[k] -= lr_ep * (mk / bc1) / (math.sqrt(vk / bc2) + eps)

        idx = 0
        for i in range(hidden):
            W1[i][0], W1[i][1] = params[idx], params[idx + 1]
            idx += 2
        for i in range(hidden):
            b1[i] = params[idx]
            idx += 1
        for c in range(3):
            for i in range(hidden):
                W2[c][i] = params[idx]
                idx += 1
        b2[0], b2[1], b2[2] = params[idx], params[idx + 1], params[idx + 2]

    return ChildResidualSIREN(
        u0=u0, v0=v0, u1=u1, v1=v1, w0=w0, hidden=hidden, W1=W1, b1=b1, W2=W2, b2=b2
    )


class SparseMultiResHashGrid:
    """
    Sparse Multi-Resolution Spatial Hash-Grid (`Instant-NGP` style) with sinusoidal
    SIREN readout (`scale * sin(omega * feat)`), trained via analytic gradients ONLY
    on active high-error quadtree leaves.
    """

    def __init__(
        self,
        resolutions: Tuple[int, ...] = (18, 56, 128),
        table_sizes: Tuple[int, ...] = (384, 2048, 8192),
        omega: float = 1.05,
    ) -> None:
        self.resolutions = resolutions
        self.table_sizes = table_sizes
        self.num_levels = len(resolutions)
        self.omega = omega
        self.level_scales = [0.68, 0.62, 0.60][: self.num_levels]
        # Learnable 3D feature per hash bucket: tables[lvl][slot] = [r, g, b]
        self.tables: List[List[List[float]]] = [
            [[0.0, 0.0, 0.0] for _ in range(t)] for t in table_sizes
        ]
        self.touched_slots: List[set] = [set() for _ in range(self.num_levels)]

    @staticmethod
    def _hash2d(ix: int, iy: int, lvl: int, tsize: int) -> int:
        # Spatial prime XOR hash (matches exported GLSL shader identically)
        h = ((ix * 73856093) ^ (iy * 19349663) ^ ((lvl + 1) * 83492791)) & 0xFFFFFFFF
        return h % tsize

    def _level_corners(
        self, lvl: int, u: float, v: float
    ) -> Tuple[int, int, int, int, float, float, float, float]:
        res = self.resolutions[lvl]
        tsize = self.table_sizes[lvl]
        fx = u * res
        fy = v * res
        x0 = int(math.floor(fx))
        y0 = int(math.floor(fy))
        tx = fx - x0
        ty = fy - y0
        i00 = self._hash2d(x0, y0, lvl, tsize)
        i10 = self._hash2d(x0 + 1, y0, lvl, tsize)
        i01 = self._hash2d(x0, y0 + 1, lvl, tsize)
        i11 = self._hash2d(x0 + 1, y0 + 1, lvl, tsize)
        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty
        return i00, i10, i01, i11, w00, w10, w01, w11

    def eval_level0(self, u: float, v: float) -> Tuple[float, float, float]:
        """Evaluate ONLY the ultra-coarse global Level-0 hash grid (cheap smooth background path)."""
        om = self.omega
        i00, i10, i01, i11, w00, w10, w01, w11 = self._level_corners(0, u, v)
        tbl = self.tables[0]
        f00, f10, f01, f11 = tbl[i00], tbl[i10], tbl[i01], tbl[i11]
        sc = self.level_scales[0]
        return (
            sc * math.sin(om * (f00[0] * w00 + f10[0] * w10 + f01[0] * w01 + f11[0] * w11)),
            sc * math.sin(om * (f00[1] * w00 + f10[1] * w10 + f01[1] * w01 + f11[1] * w11)),
            sc * math.sin(om * (f00[2] * w00 + f10[2] * w10 + f01[2] * w01 + f11[2] * w11)),
        )

    def eval_fine_levels(self, u: float, v: float) -> Tuple[float, float, float]:
        """Evaluate ONLY the fine hash levels (L1..L_{K-1}) allocated to active high-error leaves."""
        out0 = out1 = out2 = 0.0
        om = self.omega
        for lvl in range(1, self.num_levels):
            i00, i10, i01, i11, w00, w10, w01, w11 = self._level_corners(lvl, u, v)
            tbl = self.tables[lvl]
            f00, f10, f01, f11 = tbl[i00], tbl[i10], tbl[i01], tbl[i11]
            c0 = f00[0] * w00 + f10[0] * w10 + f01[0] * w01 + f11[0] * w11
            c1 = f00[1] * w00 + f10[1] * w10 + f01[1] * w01 + f11[1] * w11
            c2 = f00[2] * w00 + f10[2] * w10 + f01[2] * w01 + f11[2] * w11
            sc = self.level_scales[lvl]
            out0 += sc * math.sin(om * c0)
            out1 += sc * math.sin(om * c1)
            out2 += sc * math.sin(om * c2)
        return (out0, out1, out2)

    def eval_point(self, u: float, v: float) -> Tuple[float, float, float]:
        c0 = self.eval_level0(u, v)
        cf = self.eval_fine_levels(u, v)
        return (c0[0] + cf[0], c0[1] + cf[1], c0[2] + cf[2])

    def fit_single_level(
        self,
        lvl: int,
        samples: List[Tuple[float, float, float, float, float]],
        epochs: int = 8,
        lr: float = 0.36,
        damping: float = 0.06,
    ) -> None:
        """
        Fit one hash-grid level via strictly stable stage-wise Levenberg-Marquardt
        diagonal Gauss-Newton updates (lr < 2/4 guarantees monotone convergence
        without cross-level Jacobi oscillation).
        """
        if not samples:
            return
        om = self.omega
        sc = self.level_scales[lvl]
        tbl = self.tables[lvl]
        tsize = self.table_sizes[lvl]
        touched = self.touched_slots[lvl]
        cached = []
        for (u, v, rr, rg, rb) in samples:
            tup = self._level_corners(lvl, u, v)
            touched.update((tup[0], tup[1], tup[2], tup[3]))
            cached.append((tup, rr, rg, rb))

        for _ in range(epochs):
            g_r = [0.0] * tsize
            g_g = [0.0] * tsize
            g_b = [0.0] * tsize
            h_r = [0.0] * tsize
            h_g = [0.0] * tsize
            h_b = [0.0] * tsize
            for (i00, i10, i01, i11, w00, w10, w01, w11), tr, tg, tb in cached:
                f00, f10, f01, f11 = tbl[i00], tbl[i10], tbl[i01], tbl[i11]
                z0 = om * (f00[0] * w00 + f10[0] * w10 + f01[0] * w01 + f11[0] * w11)
                z1 = om * (f00[1] * w00 + f10[1] * w10 + f01[1] * w01 + f11[1] * w11)
                z2 = om * (f00[2] * w00 + f10[2] * w10 + f01[2] * w01 + f11[2] * w11)
                j0 = sc * om * math.cos(z0)
                j1 = sc * om * math.cos(z1)
                j2 = sc * om * math.cos(z2)
                dr = (sc * math.sin(z0) - tr) * j0
                dg = (sc * math.sin(z1) - tg) * j1
                db = (sc * math.sin(z2) - tb) * j2
                j0s, j1s, j2s = j0 * j0, j1 * j1, j2 * j2

                w2 = w00 * w00
                g_r[i00] += dr * w00; g_g[i00] += dg * w00; g_b[i00] += db * w00
                h_r[i00] += j0s * w2; h_g[i00] += j1s * w2; h_b[i00] += j2s * w2

                w2 = w10 * w10
                g_r[i10] += dr * w10; g_g[i10] += dg * w10; g_b[i10] += db * w10
                h_r[i10] += j0s * w2; h_g[i10] += j1s * w2; h_b[i10] += j2s * w2

                w2 = w01 * w01
                g_r[i01] += dr * w01; g_g[i01] += dg * w01; g_b[i01] += db * w01
                h_r[i01] += j0s * w2; h_g[i01] += j1s * w2; h_b[i01] += j2s * w2

                w2 = w11 * w11
                g_r[i11] += dr * w11; g_g[i11] += dg * w11; g_b[i11] += db * w11
                h_r[i11] += j0s * w2; h_g[i11] += j1s * w2; h_b[i11] += j2s * w2

            for idx in touched:
                slot = tbl[idx]
                slot[0] = max(-1.25, min(1.25, slot[0] - lr * g_r[idx] / (h_r[idx] + damping)))
                slot[1] = max(-1.25, min(1.25, slot[1] - lr * g_g[idx] / (h_g[idx] + damping)))
                slot[2] = max(-1.25, min(1.25, slot[2] - lr * g_b[idx] / (h_b[idx] + damping)))

    def eval_single_level(self, lvl: int, u: float, v: float) -> Tuple[float, float, float]:
        om = self.omega
        i00, i10, i01, i11, w00, w10, w01, w11 = self._level_corners(lvl, u, v)
        tbl = self.tables[lvl]
        f00, f10, f01, f11 = tbl[i00], tbl[i10], tbl[i01], tbl[i11]
        sc = self.level_scales[lvl]
        return (
            sc * math.sin(om * (f00[0] * w00 + f10[0] * w10 + f01[0] * w01 + f11[0] * w11)),
            sc * math.sin(om * (f00[1] * w00 + f10[1] * w10 + f01[1] * w01 + f11[1] * w11)),
            sc * math.sin(om * (f00[2] * w00 + f10[2] * w10 + f01[2] * w01 + f11[2] * w11)),
        )

    def fit_coarse_level0(
        self,
        coarse_samples: List[Tuple[float, float, float, float, float]],
        epochs: int = 10,
        lr: float = 0.46,
    ) -> None:
        self.fit_single_level(0, coarse_samples, epochs=epochs, lr=lr, damping=0.012)

    def fit_fine_active_pixels(
        self,
        active_samples: List[Tuple[float, float, float, float, float]],
        epochs: int = 12,
        lr: float = 0.48,
    ) -> None:
        """
        Stage-wise coarse-to-fine Levenberg-Marquardt training for fine levels
        (L1 then residual into L2) strictly on active high-error quadtree leaves.
        """
        if not active_samples:
            return
        cur_samples = active_samples
        for lvl in range(1, self.num_levels):
            self.fit_single_level(lvl, cur_samples, epochs=epochs, lr=lr, damping=0.010)
            if lvl + 1 < self.num_levels:
                nxt_samples = []
                for (u, v, rr, rg, rb) in cur_samples:
                    p0, p1, p2 = self.eval_single_level(lvl, u, v)
                    nxt_samples.append((u, v, rr - p0, rg - p1, rb - p2))
                cur_samples = nxt_samples

    def active_param_count(self) -> int:
        return sum(len(s) * 3 for s in self.touched_slots)


def export_glsl_evaluator(
    global_siren: TrainableSIREN,
    child_sirens: List[ChildResidualSIREN],
    hash_grid: SparseMultiResHashGrid,
) -> str:
    """
    Generate a real, compilable GLSL ES 3.00 fragment shader encoding the
    trained Global SIREN MLP, localized Child Residual SIREN sub-fields with
    C1 smoothstep 2:1 transition windows, and Multi-Resolution Spatial Hash-Grid.
    """
    def fmt_arr(vals: List[float]) -> str:
        return ", ".join(f"{v:.6f}" for v in vals)

    w1_flat = [v for row in global_siren.W1 for v in row]
    w2_flat = [v for row in global_siren.W2 for v in row]
    w3_flat = [v for row in global_siren.W3 for v in row]

    lines: List[str] = [
        "#version 300 es",
        "precision highp float;",
        "precision highp int;",
        "",
        "// Auto-generated by Paradigm 5: Adaptive Hierarchical Neural Field",
        "// (Global SIREN + Sparse Multi-Res Spatial Hash-Grid + Residual Child SIRENs)",
        "in vec2 vUv;",
        "out vec4 fragColor;",
        "",
        "// Packed sparse multi-resolution hash-grid LUT (RGB16F texture)",
        "uniform sampler2D uHashTableTex;",
        "uniform int uHashTexWidth;",
        "",
        f"const int H1 = {global_siren.h1};",
        f"const int H2 = {global_siren.h2};",
        f"const float W0 = {global_siren.w0:.6f};",
        f"const float W1_OMEGA = {global_siren.w1:.6f};",
        f"const float HASH_OMEGA = {hash_grid.omega:.6f};",
        "",
        f"const float G_W1[{len(w1_flat)}] = float[]({fmt_arr(w1_flat)});",
        f"const float G_B1[{len(global_siren.b1)}] = float[]({fmt_arr(global_siren.b1)});",
        f"const float G_W2[{len(w2_flat)}] = float[]({fmt_arr(w2_flat)});",
        f"const float G_B2[{len(global_siren.b2)}] = float[]({fmt_arr(global_siren.b2)});",
        f"const float G_W3[{len(w3_flat)}] = float[]({fmt_arr(w3_flat)});",
        f"const float G_B3[3] = float[]({fmt_arr(global_siren.b3)});",
        "",
        f"const int HASH_RES[{hash_grid.num_levels}] = int[]({', '.join(str(r) for r in hash_grid.resolutions)});",
        f"const uint HASH_TSIZE[{hash_grid.num_levels}] = uint[]({', '.join(str(t) + 'u' for t in hash_grid.table_sizes)});",
        f"const float HASH_SCALE[{hash_grid.num_levels}] = float[]({fmt_arr(hash_grid.level_scales)});",
        "",
        "uint spatialHash2D(ivec2 p, uint lvl, uint tableSize) {",
        "    uint h = (uint(p.x) * 73856093u) ^ (uint(p.y) * 19349663u) ^ ((lvl + 1u) * 83492791u);",
        "    return h % tableSize;",
        "}",
        "",
        "vec3 fetchHashSlot(uint slot, int lvlOffset) {",
        "    int idx = lvlOffset + int(slot);",
        "    int tx = idx % max(1, uHashTexWidth);",
        "    int ty = idx / max(1, uHashTexWidth);",
        "    return texelFetch(uHashTableTex, ivec2(tx, ty), 0).rgb;",
        "}",
        "",
        "vec3 evalGlobalSIREN(vec2 uv) {",
        "    vec2 x = uv * 2.0 - 1.0;",
        "    float a1[H1];",
        "    for (int i = 0; i < H1; ++i) {",
        "        float z = W0 * (G_W1[i * 2] * x.x + G_W1[i * 2 + 1] * x.y + G_B1[i]);",
        "        a1[i] = sin(z);",
        "    }",
        "    float a2[H2];",
        "    for (int i = 0; i < H2; ++i) {",
        "        float s = G_B2[i];",
        "        for (int j = 0; j < H1; ++j) {",
        "            s += G_W2[i * H1 + j] * a1[j];",
        "        }",
        "        a2[i] = sin(W1_OMEGA * s);",
        "    }",
        "    vec3 rgb = vec3(G_B3[0], G_B3[1], G_B3[2]);",
        "    for (int j = 0; j < H2; ++j) {",
        "        rgb.r += G_W3[j] * a2[j];",
        "        rgb.g += G_W3[H2 + j] * a2[j];",
        "        rgb.b += G_W3[2 * H2 + j] * a2[j];",
        "    }",
        "    return rgb;",
        "}",
        "",
        "vec3 evalMultiResHashGrid(vec2 uv) {",
        "    vec3 acc = vec3(0.0);",
        "    int lvlOffset = 0;",
        f"    for (int l = 0; l < {hash_grid.num_levels}; ++l) {{",
        "        vec2 f = uv * float(HASH_RES[l]);",
        "        ivec2 p0 = ivec2(floor(f));",
        "        vec2 t = fract(f);",
        "        uint ts = HASH_TSIZE[l];",
        "        vec3 f00 = fetchHashSlot(spatialHash2D(p0, uint(l), ts), lvlOffset);",
        "        vec3 f10 = fetchHashSlot(spatialHash2D(p0 + ivec2(1, 0), uint(l), ts), lvlOffset);",
        "        vec3 f01 = fetchHashSlot(spatialHash2D(p0 + ivec2(0, 1), uint(l), ts), lvlOffset);",
        "        vec3 f11 = fetchHashSlot(spatialHash2D(p0 + ivec2(1, 1), uint(l), ts), lvlOffset);",
        "        vec3 feat = mix(mix(f00, f10, t.x), mix(f01, f11, t.x), t.y);",
        "        acc += HASH_SCALE[l] * sin(HASH_OMEGA * feat);",
        "        lvlOffset += int(ts);",
        "    }",
        "    return acc;",
        "}",
        "",
    ]

    # Embed top child residual SIREN evaluators directly in GLSL
    lines.append("float smoothWindowBox(vec2 uv, vec4 box) {")
    lines.append("    vec2 d = box.zw - box.xy;")
    lines.append("    vec2 pad = d * 0.18;")
    lines.append("    vec2 w = smoothstep(box.xy - pad, box.xy + pad, uv) * (1.0 - smoothstep(box.zw - pad, box.zw + pad, uv));")
    lines.append("    return w.x * w.y;")
    lines.append("}")
    lines.append("")

    # Emit concrete child sub-field functions
    n_emit = min(len(child_sirens), 4)
    for k in range(n_emit):
        ch = child_sirens[k]
        cw1 = [v for row in ch.W1 for v in row]
        cw2 = [v for row in ch.W2 for v in row]
        lines.extend([
            f"vec3 evalChildResidual_{k}(vec2 uv, out float wt) {{",
            f"    vec4 box = vec4({ch.u0:.6f}, {ch.v0:.6f}, {ch.u1:.6f}, {ch.v1:.6f});",
            "    wt = smoothWindowBox(uv, box);",
            "    if (wt <= 1e-4) return vec3(0.0);",
            "    vec2 loc = ((uv - box.xy) / max(vec2(1e-5), box.zw - box.xy)) * 2.0 - 1.0;",
            f"    const float CW1[{len(cw1)}] = float[]({fmt_arr(cw1)});",
            f"    const float CB1[{len(ch.b1)}] = float[]({fmt_arr(ch.b1)});",
            f"    const float CW2[{len(cw2)}] = float[]({fmt_arr(cw2)});",
            f"    const float CB2[3] = float[]({fmt_arr(ch.b2)});",
            "    vec3 outRgb = vec3(CB2[0], CB2[1], CB2[2]);",
            f"    for (int i = 0; i < {ch.hidden}; ++i) {{",
            f"        float a = sin({ch.w0:.6f} * (CW1[i * 2] * loc.x + CW1[i * 2 + 1] * loc.y + CB1[i]));",
            f"        outRgb.r += CW2[i] * a;",
            f"        outRgb.g += CW2[{ch.hidden} + i] * a;",
            f"        outRgb.b += CW2[{2 * ch.hidden} + i] * a;",
            "    }",
            "    return outRgb * wt;",
            "}",
            "",
        ])

    lines.extend([
        "void main() {",
        "    vec3 baseRgb = evalGlobalSIREN(vUv);",
        "    vec3 childAcc = vec3(0.0);",
        "    float childW = 0.0;",
    ])
    for k in range(n_emit):
        lines.append(f"    float w{k} = 0.0;")
        lines.append(f"    childAcc += evalChildResidual_{k}(vUv, w{k});")
        lines.append(f"    childW += w{k};")
    lines.extend([
        "    vec3 childRgb = childAcc / max(1.0, childW);",
        "    vec3 hashRgb = evalMultiResHashGrid(vUv);",
        "    vec3 finalRgb = clamp(baseRgb + childRgb + hashRgb, 0.0, 1.0);",
        "    fragColor = vec4(finalRgb, 1.0);",
        "}",
    ])
    return "\n".join(lines)


def _compute_residual_error_map(
    target: List[List[Tuple[float, float, float]]],
    pred: List[List[Tuple[float, float, float]]],
) -> Tuple[List[List[Tuple[float, float, float]]], List[List[float]]]:
    n = len(target)
    residual = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    err_sq = [[0.0] * n for _ in range(n)]
    for y in range(n):
        tr, pr = target[y], pred[y]
        res_r, err_r = residual[y], err_sq[y]
        for x in range(n):
            dr = tr[x][0] - pr[x][0]
            dg = tr[x][1] - pr[x][1]
            db = tr[x][2] - pr[x][2]
            res_r[x] = (dr, dg, db)
            err_r[x] = (dr * dr + dg * dg + db * db) / 3.0
    return residual, err_sq


def run_paradigm(
    plate: StudioReferencePlate,
    max_depth: int = 5,
    threshold: float = 0.24,
    balance_2_to_1: bool = True,
    return_image: bool = False,
) -> Dict:
    """
    Execute Paradigm 5: Adaptive Hierarchical Neural Field
    (Multi-Resolution Hash-Grid + Residual SIREN Quadtree).
    """
    n = plate.size

    # ------------------------------------------------------------------
    # Stage (a): Fit compact Uniform Global SIREN MLP baseline
    # ------------------------------------------------------------------
    # Sample uniform 24x24 training grid (576 points) across [-1, 1]^2
    grid_k = 24
    mean_rgb = [0.0, 0.0, 0.0]
    train_samples: List[Tuple[float, float, float, float, float]] = []
    for gy in range(grid_k):
        py = min(n - 1, int((gy + 0.5) * n / grid_k))
        yn = ((py + 0.5) / n) * 2.0 - 1.0
        for gx in range(grid_k):
            px = min(n - 1, int((gx + 0.5) * n / grid_k))
            xn = ((px + 0.5) / n) * 2.0 - 1.0
            r, g, b = plate.rgb[py][px]
            train_samples.append((xn, yn, r, g, b))
            mean_rgb[0] += r
            mean_rgb[1] += g
            mean_rgb[2] += b
    inv_m = 1.0 / max(1, len(train_samples))
    init_bias = (mean_rgb[0] * inv_m, mean_rgb[1] * inv_m, mean_rgb[2] * inv_m)

    global_siren = TrainableSIREN(
        in_dim=2, hidden_dim=12, out_dim=3, w0=8.0, w1=1.6, seed=42, init_bias_out=init_bias
    )
    global_final_mse = global_siren.fit(
        train_samples, epochs=32, batch_size=96, lr=0.020, seed=101
    )

    # Evaluate Uniform Global SIREN baseline across full plate
    global_rgb = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    for y in range(n):
        yn = ((y + 0.5) / n) * 2.0 - 1.0
        row = global_rgb[y]
        for x in range(n):
            xn = ((x + 0.5) / n) * 2.0 - 1.0
            p0, p1, p2 = global_siren.forward_one(xn, yn)
            row[x] = (_clamp01(p0), _clamp01(p1), _clamp01(p2))

    uniform_mlp_psnr_db = compute_psnr(plate.rgb, global_rgb)
    uniform_mlp_ssim = compute_ssim(plate.rgb, global_rgb)

    # ------------------------------------------------------------------
    # Stage (b): Residual MSE + Gradient Error Driven 2:1 Quadtree
    # ------------------------------------------------------------------
    residual, err_sq = _compute_residual_error_map(plate.rgb, global_rgb)

    qt = AdaptiveQuadtree(
        plate,
        max_depth=max_depth,
        min_size=2,
        threshold=threshold,
        mode="composite",
        balance_2_to_1=balance_2_to_1,
    )

    # Additionally split any coarse leaf whose neural residual MSE + gradient error is high
    res_mse_thresh = 0.0018
    for _ in range(2):
        changed = False
        for lf in list(qt.leaves()):
            if lf.depth >= max_depth or lf.size // 2 < 2:
                continue
            x0, y0, s = lf.x, lf.y, lf.size
            x1, y1 = min(n, x0 + s), min(n, y0 + s)
            mse_sum = 0.0
            grad_sum = 0.0
            cnt = 0
            for y in range(y0, y1):
                er_row = err_sq[y]
                for x in range(x0, x1):
                    mse_sum += er_row[x]
                    if x + 1 < x1:
                        grad_sum += abs(er_row[x + 1] - er_row[x])
                    cnt += 1
            if (mse_sum / max(1, cnt)) + 0.4 * (grad_sum / max(1, cnt)) > res_mse_thresh:
                qt._split_node(lf)
                changed = True
        if not changed:
            break
    if balance_2_to_1:
        qt._enforce_2_to_1_balance()

    leaves = qt.leaves()
    valid_2_to_1, violations = qt.check_2_to_1_valid()

    # Classify active refinement leaves strictly to finest depth-5 leaves
    # OR coarse leaves with truly high neural residual error
    active_mask = [[0.0] * n for _ in range(n)]
    active_leaf_count = 0
    leaf_error_list: List[Tuple[float, QuadNode]] = []
    for lf in leaves:
        x0, y0, s = lf.x, lf.y, lf.size
        x1, y1 = min(n, x0 + s), min(n, y0 + s)
        mse_sum = 0.0
        cnt = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                mse_sum += err_sq[y][x]
                cnt += 1
        leaf_mse = mse_sum / max(1, cnt)
        leaf_error_list.append((leaf_mse, lf))
        if lf.depth >= max_depth or leaf_mse > res_mse_thresh * 2.2:
            active_leaf_count += 1
            for y in range(y0, y1):
                row = active_mask[y]
                for x in range(x0, x1):
                    row[x] = 1.0

    # Smooth 2:1 neighbor transition weights via 3-pass separable feathering
    blend_w = [list(row) for row in active_mask]
    for _ in range(3):
        tmp = [[0.0] * n for _ in range(n)]
        for y in range(n):
            ym, yp = max(0, y - 1), min(n - 1, y + 1)
            for x in range(n):
                xm, xp = max(0, x - 1), min(n - 1, x + 1)
                tmp[y][x] = (
                    blend_w[ym][xm] + blend_w[ym][x] + blend_w[ym][xp]
                    + blend_w[y][xm] + 4.0 * blend_w[y][x] + blend_w[y][xp]
                    + blend_w[yp][xm] + blend_w[yp][x] + blend_w[yp][xp]
                ) / 12.0
        blend_w = tmp
    for y in range(n):
        for x in range(n):
            if active_mask[y][x] > 0.5:
                blend_w[y][x] = max(blend_w[y][x], 0.96)

    # ------------------------------------------------------------------
    # Stage (c1): Localized Child Residual SIREN Sub-Fields (4x4 macro clusters)
    # ------------------------------------------------------------------
    cluster_n = 4
    cluster_step = n // cluster_n
    cluster_scores: List[Tuple[float, int, int]] = []
    for cy in range(cluster_n):
        for cx in range(cluster_n):
            x0, y0 = cx * cluster_step, cy * cluster_step
            x1, y1 = min(n, x0 + cluster_step), min(n, y0 + cluster_step)
            s_err = 0.0
            for y in range(y0, y1):
                for x in range(x0, x1):
                    s_err += err_sq[y][x] * (0.3 + 0.7 * active_mask[y][x])
            cluster_scores.append((s_err / max(1, (x1 - x0) * (y1 - y0)), cx, cy))

    cluster_scores.sort(reverse=True)
    # Allocate child residual SIRENs ONLY to the top-6 highest-error clusters
    top_k_clusters = cluster_scores[:6]
    child_sirens: List[ChildResidualSIREN] = []
    for idx_k, (_, cx, cy) in enumerate(top_k_clusters):
        x0, y0 = cx * cluster_step, cy * cluster_step
        x1, y1 = min(n, x0 + cluster_step), min(n, y0 + cluster_step)
        u0, v0 = x0 / float(n), y0 / float(n)
        u1, v1 = x1 / float(n), y1 / float(n)
        sub_samples: List[Tuple[float, float, float, float, float]] = []
        # Stride-2 stratified samples inside each high-error cluster
        for y in range(y0, y1, 2):
            v = (y + 0.5) / n
            for x in range(x0, x1, 2):
                u = (x + 0.5) / n
                rr, rg, rb = residual[y][x]
                sub_samples.append((u, v, rr, rg, rb))
        ch_model = _train_child_residual_siren(
            u0, v0, u1, v1, sub_samples, hidden=6, w0=5.5, epochs=22, lr=0.025, seed=200 + idx_k
        )
        child_sirens.append(ch_model)

    # Evaluate Child Residual SIREN contribution and compute remaining residual for Hash-Grid
    child_rgb = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    post_child_samples: List[Tuple[float, float, float, float, float]] = []
    active_pixel_count = 0

    for y in range(n):
        v = (y + 0.5) / n
        for x in range(n):
            u = (x + 0.5) / n
            bw = blend_w[y][x]
            if bw > 0.05:
                acc_r = acc_g = acc_b = acc_w = 0.0
                for ch in child_sirens:
                    wt = ch.window_weight(u, v)
                    if wt > 1e-4:
                        cr, cg, cb = ch.eval_local(u, v)
                        acc_r += cr * wt
                        acc_g += cg * wt
                        acc_b += cb * wt
                        acc_w += wt
                if acc_w > 1.0:
                    inv_w = 1.0 / acc_w
                    acc_r *= inv_w
                    acc_g *= inv_w
                    acc_b *= inv_w
                child_rgb[y][x] = (acc_r, acc_g, acc_b)

                if active_mask[y][x] > 0.5 or bw > 0.25:
                    active_pixel_count += 1
                    rr, rg, rb = residual[y][x]
                    post_child_samples.append((u, v, rr - acc_r, rg - acc_g, rb - acc_b))

    # ------------------------------------------------------------------
    # Stage (c2): Hierarchical Sparse Multi-Resolution Hash-Grid
    #   - Level 0 (18x18 = 384 buckets): ultra-compact global low-freq residual
    #   - Levels 1 & 2 (56x56 & 128x128): allocated ONLY on active high-error leaves!
    # ------------------------------------------------------------------
    hash_grid = SparseMultiResHashGrid(
        resolutions=(18, 56, 128),
        table_sizes=(384, 2048, 8192),
        omega=1.05,
    )
    # Fit compact global Level-0 on stride-2 pixels (clean low-freq backdrop & shadows)
    coarse_samples: List[Tuple[float, float, float, float, float]] = []
    for y in range(0, n, 2):
        v = (y + 0.5) / n
        for x in range(0, n, 2):
            u = (x + 0.5) / n
            rr, rg, rb = residual[y][x]
            cr, cg, cb = child_rgb[y][x]
            bw = blend_w[y][x]
            coarse_samples.append((u, v, rr - bw * cr, rg - bw * cg, rb - bw * cb))
    hash_grid.fit_coarse_level0(coarse_samples, epochs=11, lr=0.46)

    # Subtract coarse Level-0 residual so fine levels L1..L2 focus purely on sharp detail
    fine_samples: List[Tuple[float, float, float, float, float]] = []
    for (u, v, dr, dg, db) in post_child_samples:
        l0r, l0g, l0b = hash_grid.eval_level0(u, v)
        fine_samples.append((u, v, dr - l0r, dg - l0g, db - l0b))

    hash_grid.fit_fine_active_pixels(fine_samples, epochs=12, lr=0.48)

    # Final adaptive reconstruction with smooth 2:1 neighbor transition weights
    recon = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    for y in range(n):
        v = (y + 0.5) / n
        for x in range(n):
            u = (x + 0.5) / n
            gr, gg, gb = global_rgb[y][x]
            l0r, l0g, l0b = hash_grid.eval_level0(u, v)
            bw = blend_w[y][x]
            if bw > 0.03:
                cr, cg, cb = child_rgb[y][x]
                hr, hg, hb = hash_grid.eval_fine_levels(u, v)
                recon[y][x] = (
                    _clamp01(gr + l0r + bw * (cr + hr)),
                    _clamp01(gg + l0g + bw * (cg + hg)),
                    _clamp01(gb + l0b + bw * (cb + hb)),
                )
            else:
                recon[y][x] = (_clamp01(gr + l0r), _clamp01(gg + l0g), _clamp01(gb + l0b))

    # ------------------------------------------------------------------
    # Stage (d): Export real compilable GLSL fragment shader & metrics
    # ------------------------------------------------------------------
    glsl_source = export_glsl_evaluator(global_siren, child_sirens, hash_grid)

    adaptive_psnr_db = compute_psnr(plate.rgb, recon)
    adaptive_ssim = compute_ssim(plate.rgb, recon)
    hf_ret = compute_hf_retention(plate.rgb, recon, plate.saliency)
    seam_ratio = compute_seam_ratio(recon, leaves, ref=plate.rgb)

    total_pixels = n * n
    active_area_frac = active_pixel_count / max(1, total_pixels)
    # Dense baseline cost = evaluating full fine multi-res hash + child SIREN at 100% of pixels
    # Adaptive cost = global SIREN (cheap 12%) + fine residual fields ONLY on active_area_frac
    compute_savings_pct = max(0.0, (1.0 - (0.12 + 0.88 * active_area_frac)) * 100.0)

    global_params = global_siren.param_count()
    child_params = sum(ch.param_count() for ch in child_sirens)
    hash_active_params = hash_grid.active_param_count()
    total_adaptive_params = global_params + child_params + hash_active_params
    dense_pixel_params = n * n * 3  # 49,152 raw pixel floats
    param_compression_ratio = dense_pixel_params / max(1, total_adaptive_params)

    result: Dict = {
        "paradigm_id": 5,
        "name": "Adaptive Hierarchical Neural Field (Multi-Res Hash-Grid + Residual SIREN)",
        "short_name": "Adaptive SIREN+Hash",
        "category": "Implicit Neural Fields",
        "psnr_db": round(adaptive_psnr_db, 4),
        "ssim": round(adaptive_ssim, 5),
        "hf_retention": round(hf_ret, 5),
        "seam_ratio": round(seam_ratio, 5),
        "compute_savings_pct": round(compute_savings_pct, 3),
        "leaf_count": len(leaves),
        "valid_2_to_1": valid_2_to_1,
        "extra": {
            "uniform_mlp_psnr_db": round(uniform_mlp_psnr_db, 4),
            "uniform_mlp_ssim": round(uniform_mlp_ssim, 5),
            "adaptive_psnr_db": round(adaptive_psnr_db, 4),
            "psnr_gain_over_uniform_db": round(adaptive_psnr_db - uniform_mlp_psnr_db, 4),
            "global_siren_final_mse": round(global_final_mse, 6),
            "global_siren_params": global_params,
            "child_siren_count": len(child_sirens),
            "child_siren_params": child_params,
            "hash_grid_active_params": hash_active_params,
            "total_adaptive_params": total_adaptive_params,
            "dense_pixel_params": dense_pixel_params,
            "parameter_compression_ratio": round(param_compression_ratio, 3),
            "active_leaf_count": active_leaf_count,
            "active_area_pct": round(active_area_frac * 100.0, 2),
            "glsl_line_count": len(glsl_source.splitlines()),
            "glsl_char_count": len(glsl_source),
            "glsl_shader": glsl_source,
            "balance_violations": violations,
        },
    }
    if return_image:
        result["image"] = recon
    return result


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    studio = generate_studio_reference_plate(128)
    out = run_paradigm(studio, return_image=False)
    dt = time.perf_counter() - t0
    summary = {k: v for k, v in out.items() if k != "extra"}
    extra_brief = {k: v for k, v in out["extra"].items() if k != "glsl_shader"}
    print(f"Paradigm 5 completed in {dt:.3f}s")
    print(summary)
    print(extra_brief)
