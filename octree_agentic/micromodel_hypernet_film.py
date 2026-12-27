#!/usr/bin/env python3
"""
Specialist Micro-Model Fleet vs Adaptive FiLM+LoRA HyperNetwork vs Monolithic MLP
=================================================================================
Pure Python stdlib genuine neural training comparison on `StudioReferencePlate`:
  (A) Monolithic Uniform MLP:
        Single shared global 2-layer neural shader (W1, b1, W2, b2) across all leaves.
  (B) Specialist Micro-Model Fleet (5 domain-routed micro-models):
        - SilhouetteContourNet  (sharp silhouettes, optics resolution wedge & bevel edges)
        - PBRMetalMicroNet      (brushed titanium sphere anisotropic GGX reflectance)
        - OpticalGlassMicroNet  (Fresnel refractive glass sphere & caustic glints)
        - WovenReliefMicroNet   (woven carbon-silk twill foreground swatch)
        - BokehOpticsMicroNet   (depth-of-field studio cyclorama backdrop)
      Routed strictly per quadtree leaf from G-buffer + contour-curvature signature.
  (C) Adaptive Weights & Bias Network (FiLM + Low-Rank LoRA HyperNetwork):
        Shared compact backbone whose effective weights and biases are dynamically
        synthesized per quadtree leaf q from leaf context:
          c_q = [contour_strength, curvature, depth, saliency, normal_z, blur_coc]
          W_eff(q) = W_0 + U @ diag(s(c_q)) @ V^T
          b_eff(q) = b_0 + db(c_q)
          h'       = gamma(c_q) * tanh(W_eff(q) @ x + b_eff(q)) + beta(c_q)
          y        = W_out_eff(q) @ h' + b_out_0 + db_out(c_q)

All three architectures train genuinely via analytical backpropagation + Adam updates
using ONLY legitimate inference-time G-buffer + coarse L0 inputs (zero RGB leakage).
Runs in < 2.0s in pure Python stdlib.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure repository root is importable when run as a standalone script
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quadtree_core import (
    AdaptiveQuadtree,
    QuadNode,
    StudioReferencePlate,
    compute_curvature_map,
    compute_hf_retention,
    compute_laplacian_map,
    compute_luminance,
    compute_psnr,
    compute_ssim,
    generate_studio_reference_plate,
)

SPECIALIST_NAMES: Tuple[str, ...] = (
    "SilhouetteContourNet",
    "PBRMetalMicroNet",
    "OpticalGlassMicroNet",
    "WovenReliefMicroNet",
    "BokehOpticsMicroNet",
)


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


@dataclass
class LeafSampleBundle:
    """Precomputed inference-safe G-buffer features, leaf context c_q, and targets per leaf."""
    leaf: QuadNode
    leaf_idx: int
    specialist_id: int
    context_c: List[float]             # 6-dim c_q = [contour_str, curv, depth, sal, nz, blur_coc]
    coords: List[Tuple[int, int]]      # (x, y) pixel coords in leaf
    inputs: List[List[float]]          # D_in = 12 per pixel
    targets: List[Tuple[float, float, float]]  # residual target: ref_rgb - L0_rgb
    l0_rgb: List[Tuple[float, float, float]]
    pixel_weights: List[float]


def build_leaf_bundles(
    plate: StudioReferencePlate,
    qt: AdaptiveQuadtree,
    l0_base: List[List[Tuple[float, float, float]]],
) -> List[LeafSampleBundle]:
    """
    Build inference-safe feature vectors and leaf context vectors c_q for every leaf
    in the adaptive quadtree. Zero ground-truth RGB leakage into features or routing.
    """
    size = plate.size
    curv_map = qt.curv
    lap_l0 = compute_laplacian_map(compute_luminance(l0_base))
    leaves = qt.leaves()
    bundles: List[LeafSampleBundle] = []

    for idx, lf in enumerate(leaves):
        x0, y0, s = lf.x, lf.y, lf.size
        x1, y1 = min(size, x0 + s), min(size, y0 + s)
        n_px = max(1, (x1 - x0) * (y1 - y0))

        sum_d = sum_sal = sum_curv = sum_nz = sum_l0lap = 0.0
        max_curv = 0.0
        sum_nx = sum_ny = 0.0
        sum_l0_b_minus_r = 0.0
        n_vals: List[Tuple[float, float, float]] = []

        for y in range(y0, y1):
            for x in range(x0, x1):
                d = plate.depth[y][x]
                sal = plate.saliency[y][x]
                cv = curv_map[y][x]
                nx, ny, nz = plate.normal[y][x]
                c0 = l0_base[y][x]
                sum_d += d
                sum_sal += sal
                sum_curv += cv
                if cv > max_curv:
                    max_curv = cv
                sum_nz += nz
                sum_nx += nx
                sum_ny += ny
                sum_l0lap += lap_l0[y][x]
                sum_l0_b_minus_r += c0[2] - c0[0]
                n_vals.append((nx, ny, nz))

        mean_d = sum_d / n_px
        mean_sal = sum_sal / n_px
        mean_curv = 0.55 * (sum_curv / n_px) + 0.45 * max_curv
        mean_nz = sum_nz / n_px
        mean_nx = sum_nx / n_px
        mean_ny = sum_ny / n_px
        mean_l0lap = sum_l0lap / n_px
        mean_b_minus_r = sum_l0_b_minus_r / n_px

        # Normal high-frequency variance (distinguishes brushed/woven micro-relief from smooth glass)
        n_var = 0.0
        for nx, ny, nz in n_vals:
            dnx = nx - mean_nx
            dny = ny - mean_ny
            dnz = nz - mean_nz
            n_var += dnx * dnx + dny * dny + dnz * dnz
        n_var = math.sqrt(n_var / n_px)

        # Circle-of-confusion optical bokeh estimate (0 at focal plane depth ~0.25..0.52, -> 1 in far bokeh)
        blur_coc = _clamp01((mean_d - 0.56) * 2.6)
        contour_strength = _clamp01(0.60 * max_curv + 0.40 * mean_l0lap * 2.2)

        # 6-dim leaf context vector c_q = [contour_strength, curvature, depth, saliency, normal_z, blur_coc]
        context_c = [
            contour_strength,
            _clamp01(mean_curv),
            _clamp01(mean_d),
            _clamp01(mean_sal),
            _clamp01(mean_nz),
            blur_coc,
        ]

        # Deterministic domain routing into the 5 specialist micro-models (G-buffer + coarse L0 only)
        cx_norm = (x0 + 0.5 * s) / size
        if mean_d > 0.66 and mean_sal < 0.25 and max_curv < 0.42:
            spec_id = 4  # BokehOpticsMicroNet
        elif (0.43 <= mean_d <= 0.505) and mean_sal >= 0.40 and cx_norm < 0.44:
            spec_id = 3  # WovenReliefMicroNet
        elif mean_d < 0.31 and mean_sal >= 0.65 and cx_norm >= 0.52 and max_curv < 0.78:
            spec_id = 2  # OpticalGlassMicroNet
        elif mean_d < 0.36 and mean_sal >= 0.55 and cx_norm < 0.56 and max_curv < 0.72:
            spec_id = 1  # PBRMetalMicroNet
        elif max_curv > 0.36 or (0.505 <= mean_d <= 0.56 and mean_sal > 0.60):
            spec_id = 0  # SilhouetteContourNet
        else:
            spec_id = 0 if contour_strength > 0.28 else 4

        coords: List[Tuple[int, int]] = []
        inputs: List[List[float]] = []
        targets: List[Tuple[float, float, float]] = []
        l0_list: List[Tuple[float, float, float]] = []
        weights: List[float] = []

        inv_s = 1.0 / max(1, s)
        for y in range(y0, y1):
            v = (y + 0.5) / size
            lv = ((y - y0 + 0.5) * inv_s) * 2.0 - 1.0
            for x in range(x0, x1):
                u = (x + 0.5) / size
                lu = ((x - x0 + 0.5) * inv_s) * 2.0 - 1.0
                nx, ny, nz = plate.normal[y][x]
                d = plate.depth[y][x]
                c0 = l0_base[y][x]
                ref = plate.rgb[y][x]
                fresnel = (1.0 - max(0.0, nz)) ** 2
                # High-frequency coordinate & material basis (D_in = 12, zero target leakage)
                x_feat = [
                    u * 2.0 - 1.0,
                    v * 2.0 - 1.0,
                    lu,
                    lv,
                    nx,
                    ny,
                    nz,
                    fresnel,
                    d * 2.0 - 1.0,
                    c0[0] * 2.0 - 1.0,
                    c0[1] * 2.0 - 1.0,
                    c0[2] * 2.0 - 1.0,
                ]
                coords.append((x, y))
                inputs.append(x_feat)
                targets.append((ref[0] - c0[0], ref[1] - c0[1], ref[2] - c0[2]))
                l0_list.append(c0)
                # Slightly prioritize sharp contours & hero details during training
                pw = 1.0 + 0.85 * curv_map[y][x] + 0.45 * plate.saliency[y][x]
                weights.append(pw)

        bundles.append(
            LeafSampleBundle(
                leaf=lf,
                leaf_idx=idx,
                specialist_id=spec_id,
                context_c=context_c,
                coords=coords,
                inputs=inputs,
                targets=targets,
                l0_rgb=l0_list,
                pixel_weights=weights,
            )
        )

    return bundles


class _TinyAdamMLP:
    """Compact pure-Python 2-layer MLP (D_in -> H -> 3) with analytic backprop and Adam."""

    def __init__(self, d_in: int, h_dim: int, d_out: int = 3, seed: int = 7) -> None:
        self.d_in = d_in
        self.h_dim = h_dim
        self.d_out = d_out
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / (d_in + h_dim))
        s2 = math.sqrt(2.0 / (h_dim + d_out)) * 0.5
        self.w1 = [[rng.uniform(-s1, s1) for _ in range(d_in)] for _ in range(h_dim)]
        self.b1 = [0.0] * h_dim
        self.w2 = [[rng.uniform(-s2, s2) for _ in range(h_dim)] for _ in range(d_out)]
        self.b2 = [0.0] * d_out

        # Adam first & second moments
        self.m_w1 = [[0.0] * d_in for _ in range(h_dim)]
        self.v_w1 = [[0.0] * d_in for _ in range(h_dim)]
        self.m_b1 = [0.0] * h_dim
        self.v_b1 = [0.0] * h_dim
        self.m_w2 = [[0.0] * h_dim for _ in range(d_out)]
        self.v_w2 = [[0.0] * h_dim for _ in range(d_out)]
        self.m_b2 = [0.0] * d_out
        self.v_b2 = [0.0] * d_out
        self.step_t = 0

    @property
    def param_count(self) -> int:
        return self.h_dim * self.d_in + self.h_dim + self.d_out * self.h_dim + self.d_out

    @property
    def flops_per_pixel(self) -> int:
        return 2 * (self.h_dim * self.d_in + self.d_out * self.h_dim) + self.h_dim

    def predict_pixel(self, x: Sequence[float]) -> Tuple[float, float, float]:
        w1, b1, w2, b2 = self.w1, self.b1, self.w2, self.b2
        h_dim = self.h_dim
        d_in = self.d_in
        a = [0.0] * h_dim
        for i in range(h_dim):
            row = w1[i]
            s = b1[i]
            for j in range(d_in):
                s += row[j] * x[j]
            a[i] = math.tanh(s)
        out = [b2[0], b2[1], b2[2]]
        for o in range(3):
            row = w2[o]
            s = out[o]
            for i in range(h_dim):
                s += row[i] * a[i]
            out[o] = s
        return (out[0], out[1], out[2])

    def train_batch(
        self,
        xs: Sequence[Sequence[float]],
        ys: Sequence[Tuple[float, float, float]],
        ws: Sequence[float],
        lr: float = 0.025,
    ) -> float:
        n = len(xs)
        if n == 0:
            return 0.0
        h_dim, d_in = self.h_dim, self.d_in
        w1, b1, w2, b2 = self.w1, self.b1, self.w2, self.b2
        gw1 = [[0.0] * d_in for _ in range(h_dim)]
        gb1 = [0.0] * h_dim
        gw2 = [[0.0] * h_dim for _ in range(3)]
        gb2 = [0.0, 0.0, 0.0]

        inv_n = 1.0 / n
        loss_sum = 0.0
        tanh = math.tanh

        for idx in range(n):
            x = xs[idx]
            tgt = ys[idx]
            wt = ws[idx]
            a = [0.0] * h_dim
            for i in range(h_dim):
                row = w1[i]
                s = b1[i]
                for j in range(d_in):
                    s += row[j] * x[j]
                a[i] = tanh(s)

            # Output layer forward + residual error
            dy0 = b2[0]
            dy1 = b2[1]
            dy2 = b2[2]
            w20, w21, w22 = w2[0], w2[1], w2[2]
            for i in range(h_dim):
                ai = a[i]
                dy0 += w20[i] * ai
                dy1 += w21[i] * ai
                dy2 += w22[i] * ai

            e0 = dy0 - tgt[0]
            e1 = dy1 - tgt[1]
            e2 = dy2 - tgt[2]
            loss_sum += e0 * e0 + e1 * e1 + e2 * e2

            scale = 2.0 * wt * inv_n
            g0 = e0 * scale
            g1 = e1 * scale
            g2 = e2 * scale
            gb2[0] += g0
            gb2[1] += g1
            gb2[2] += g2

            gw20, gw21, gw22 = gw2[0], gw2[1], gw2[2]
            for i in range(h_dim):
                ai = a[i]
                gw20[i] += g0 * ai
                gw21[i] += g1 * ai
                gw22[i] += g2 * ai
                da = w20[i] * g0 + w21[i] * g1 + w22[i] * g2
                dpre = da * (1.0 - ai * ai)
                gb1[i] += dpre
                g_row = gw1[i]
                for j in range(d_in):
                    g_row[j] += dpre * x[j]

        # Adam update
        self.step_t += 1
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1_a ** self.step_t)
        bc2 = 1.0 - (b2_a ** self.step_t)
        step_lr = lr * math.sqrt(bc2) / bc1

        for i in range(h_dim):
            for j in range(d_in):
                g = gw1[i][j]
                m = b1_a * self.m_w1[i][j] + (1.0 - b1_a) * g
                v = b2_a * self.v_w1[i][j] + (1.0 - b2_a) * g * g
                self.m_w1[i][j] = m
                self.v_w1[i][j] = v
                w1[i][j] -= step_lr * m / (math.sqrt(v) + eps)
            g = gb1[i]
            m = b1_a * self.m_b1[i] + (1.0 - b1_a) * g
            v = b2_a * self.v_b1[i] + (1.0 - b2_a) * g * g
            self.m_b1[i] = m
            self.v_b1[i] = v
            b1[i] -= step_lr * m / (math.sqrt(v) + eps)

        for o in range(3):
            for i in range(h_dim):
                g = gw2[o][i]
                m = b1_a * self.m_w2[o][i] + (1.0 - b1_a) * g
                v = b2_a * self.v_w2[o][i] + (1.0 - b2_a) * g * g
                self.m_w2[o][i] = m
                self.v_w2[o][i] = v
                w2[o][i] -= step_lr * m / (math.sqrt(v) + eps)
            g = gb2[o]
            m = b1_a * self.m_b2[o] + (1.0 - b1_a) * g
            v = b2_a * self.v_b2[o] + (1.0 - b2_a) * g * g
            self.m_b2[o] = m
            self.v_b2[o] = v
            b2[o] -= step_lr * m / (math.sqrt(v) + eps)

        return loss_sum / (3.0 * n)


class MonolithicUniformMLP:
    """Model A: Single shared uniform MLP across all pixels/leaves."""

    def __init__(self, d_in: int = 12, h_dim: int = 10, seed: int = 11) -> None:
        self.net = _TinyAdamMLP(d_in=d_in, h_dim=h_dim, d_out=3, seed=seed)
        self.loss_history: List[float] = []

    def train(
        self,
        bundles: Sequence[LeafSampleBundle],
        steps: int = 38,
        batch_size: int = 384,
        lr: float = 0.028,
        seed: int = 101,
    ) -> List[float]:
        rng = random.Random(seed)
        all_x: List[List[float]] = []
        all_y: List[Tuple[float, float, float]] = []
        all_w: List[float] = []
        for b in bundles:
            all_x.extend(b.inputs)
            all_y.extend(b.targets)
            all_w.extend(b.pixel_weights)
        total = len(all_x)
        self.loss_history = []
        for st in range(steps):
            idxs = [rng.randrange(total) for _ in range(min(batch_size, total))]
            bx = [all_x[k] for k in idxs]
            by = [all_y[k] for k in idxs]
            bw = [all_w[k] for k in idxs]
            cur_lr = lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, steps))))
            loss = self.net.train_batch(bx, by, bw, lr=cur_lr)
            self.loss_history.append(loss)
        return self.loss_history

    def render(
        self, size: int, bundles: Sequence[LeafSampleBundle]
    ) -> List[List[Tuple[float, float, float]]]:
        img = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
        for b in bundles:
            for (x, y), xf, c0 in zip(b.coords, b.inputs, b.l0_rgb):
                dr, dg, db = self.net.predict_pixel(xf)
                img[y][x] = (_clamp01(c0[0] + dr), _clamp01(c0[1] + dg), _clamp01(c0[2] + db))
        return img


class SpecialistMicroModelFleet:
    """
    Model B: 5 domain-routed Specialist Micro-Models:
      0: SilhouetteContourNet
      1: PBRMetalMicroNet
      2: OpticalGlassMicroNet
      3: WovenReliefMicroNet
      4: BokehOpticsMicroNet
    Each specialist trains exclusively on leaves routed to its material/contour regime,
    eliminating cross-material gradient interference at LOWER active per-leaf compute.
    """

    def __init__(self, d_in: int = 12, h_dim: int = 8, seed: int = 23) -> None:
        self.specialists: List[_TinyAdamMLP] = [
            _TinyAdamMLP(d_in=d_in, h_dim=h_dim, d_out=3, seed=seed + i * 17)
            for i in range(len(SPECIALIST_NAMES))
        ]
        self.loss_history: List[float] = []
        self.leaf_counts: Dict[str, int] = {name: 0 for name in SPECIALIST_NAMES}

    @property
    def active_params_per_leaf(self) -> int:
        return self.specialists[0].param_count

    @property
    def flops_per_pixel(self) -> int:
        # Active specialist FLOPs + 6-op leaf router amortized
        return self.specialists[0].flops_per_pixel + 4

    def train(
        self,
        bundles: Sequence[LeafSampleBundle],
        steps: int = 40,
        lr: float = 0.032,
        seed: int = 202,
    ) -> List[float]:
        rng = random.Random(seed)
        buckets_x: List[List[List[float]]] = [[] for _ in range(5)]
        buckets_y: List[List[Tuple[float, float, float]]] = [[] for _ in range(5)]
        buckets_w: List[List[float]] = [[] for _ in range(5)]
        self.leaf_counts = {name: 0 for name in SPECIALIST_NAMES}

        for b in bundles:
            sid = b.specialist_id
            self.leaf_counts[SPECIALIST_NAMES[sid]] += 1
            buckets_x[sid].extend(b.inputs)
            buckets_y[sid].extend(b.targets)
            buckets_w[sid].extend(b.pixel_weights)

        self.loss_history = []
        for st in range(steps):
            cur_lr = lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, steps))))
            step_losses: List[float] = []
            for sid in range(5):
                tot = len(buckets_x[sid])
                if tot == 0:
                    continue
                bsz = min(96, tot)
                idxs = [rng.randrange(tot) for _ in range(bsz)]
                bx = [buckets_x[sid][k] for k in idxs]
                by = [buckets_y[sid][k] for k in idxs]
                bw = [buckets_w[sid][k] for k in idxs]
                step_losses.append(self.specialists[sid].train_batch(bx, by, bw, lr=cur_lr))
            self.loss_history.append(sum(step_losses) / max(1, len(step_losses)))
        return self.loss_history

    def render(
        self, size: int, bundles: Sequence[LeafSampleBundle]
    ) -> List[List[Tuple[float, float, float]]]:
        img = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
        for b in bundles:
            net = self.specialists[b.specialist_id]
            for (x, y), xf, c0 in zip(b.coords, b.inputs, b.l0_rgb):
                dr, dg, db = net.predict_pixel(xf)
                img[y][x] = (_clamp01(c0[0] + dr), _clamp01(c0[1] + dg), _clamp01(c0[2] + db))
        return img


class AdaptiveFiLMLoRAHyperNet:
    """
    Model C: Adaptive Weights & Bias Network (FiLM + Low-Rank LoRA HyperNetwork).

    For each quadtree leaf q with 6-dim context:
        c_q = [contour_strength, curvature, depth, saliency, normal_z, blur_coc]
    A compact HyperNetwork synthesizes leaf-specific low-rank weight modulation and
    FiLM affine parameters ONCE per leaf:
        s(c_q), db(c_q), dgamma(c_q), beta(c_q), s_out(c_q), db_out(c_q) = HyperNet(c_q)
        W_eff(q)     = W_0 + U @ diag(s(c_q)) @ V^T
        b_eff(q)     = b_0 + db(c_q)
        gamma(c_q)   = 1.0 + dgamma(c_q)
        W_out_eff(q) = W_out_0 + U_out @ diag(s_out(c_q)) @ V_out^T
        b_out_eff(q) = b_out_0 + db_out(c_q)
        h'           = gamma(c_q) * tanh(W_eff(q) @ x + b_eff(q)) + beta(c_q)
        y            = W_out_eff(q) @ h' + b_out_eff(q)
    """

    def __init__(
        self,
        d_in: int = 12,
        h_dim: int = 10,
        d_ctx: int = 6,
        rank1: int = 4,
        rank2: int = 3,
        hyper_h: int = 10,
        seed: int = 37,
    ) -> None:
        self.d_in = d_in
        self.h_dim = h_dim
        self.d_ctx = d_ctx
        self.rank1 = rank1
        self.rank2 = rank2
        self.hyper_h = hyper_h
        # Output layout of HyperNet head:
        #   [s1 (rank1), db1 (h_dim), dgamma (h_dim), beta (h_dim), s2 (rank2), db2 (3)]
        self.hyper_out = rank1 + 3 * h_dim + rank2 + 3

        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / (d_in + h_dim))
        s2 = math.sqrt(2.0 / (h_dim + 3)) * 0.5

        # Shared base backbone
        self.w0 = [[rng.uniform(-s1, s1) for _ in range(d_in)] for _ in range(h_dim)]
        self.b0 = [0.0] * h_dim
        self.w_out0 = [[rng.uniform(-s2, s2) for _ in range(h_dim)] for _ in range(3)]
        self.b_out0 = [0.0, 0.0, 0.0]

        # Low-rank LoRA basis factors (U: h_dim x rank1, V: d_in x rank1)
        su = math.sqrt(1.5 / h_dim)
        sv = math.sqrt(1.5 / d_in)
        self.u1 = [[rng.uniform(-su, su) for _ in range(rank1)] for _ in range(h_dim)]
        self.v1 = [[rng.uniform(-sv, sv) for _ in range(rank1)] for _ in range(d_in)]
        self.u2 = [[rng.uniform(-0.4, 0.4) for _ in range(rank2)] for _ in range(3)]
        self.v2 = [[rng.uniform(-su, su) for _ in range(rank2)] for _ in range(h_dim)]

        # 2-layer HyperNetwork: d_ctx (6) -> hyper_h (10) -> hyper_out
        # Near-zero head init (standard LoRA/FiLM identity init: gamma=1, beta=0, s=0)
        sh1 = math.sqrt(2.0 / (d_ctx + hyper_h))
        sh2 = 0.04
        self.wh1 = [[rng.uniform(-sh1, sh1) for _ in range(d_ctx)] for _ in range(hyper_h)]
        self.bh1 = [0.0] * hyper_h
        self.wh2 = [[rng.uniform(-sh2, sh2) for _ in range(hyper_h)] for _ in range(self.hyper_out)]
        self.bh2 = [0.0] * self.hyper_out

        # Flat Adam state dictionary keyed by parameter array name
        self._m: Dict[str, List[float]] = {}
        self._v: Dict[str, List[float]] = {}
        self.step_t = 0
        self.loss_history: List[float] = []

    @property
    def active_params_per_leaf(self) -> int:
        # Synthesized effective backbone W_eff, b_eff, gamma, beta, W_out_eff, b_out_eff
        return self.h_dim * self.d_in + 3 * self.h_dim + 3 * self.h_dim + 3

    def flops_per_pixel(self, avg_pixels_per_leaf: float = 12.0) -> int:
        per_px = 2 * (self.h_dim * self.d_in + 3 * self.h_dim) + 3 * self.h_dim
        per_leaf_synth = (
            2 * (self.hyper_h * self.d_ctx + self.hyper_out * self.hyper_h)
            + 2 * self.rank1 * self.h_dim * self.d_in
            + 2 * self.rank2 * 3 * self.h_dim
        )
        return int(round(per_px + per_leaf_synth / max(1.0, avg_pixels_per_leaf)))

    def synthesize_leaf_weights(
        self, context_c: Sequence[float]
    ) -> Tuple[
        List[List[float]],
        List[float],
        List[float],
        List[float],
        List[List[float]],
        List[float],
        Dict[str, object],
    ]:
        """Synthesize leaf-specific W_eff, b_eff, gamma, beta, W_out_eff, b_out_eff from c_q."""
        tanh = math.tanh
        # HyperNet hidden
        hc = [0.0] * self.hyper_h
        for i in range(self.hyper_h):
            row = self.wh1[i]
            s = self.bh1[i]
            for j in range(self.d_ctx):
                s += row[j] * context_c[j]
            hc[i] = tanh(s)

        # HyperNet raw modulation outputs
        ho = [0.0] * self.hyper_out
        for i in range(self.hyper_out):
            row = self.wh2[i]
            s = self.bh2[i]
            for j in range(self.hyper_h):
                s += row[j] * hc[j]
            ho[i] = s

        r1, h_dim, r2 = self.rank1, self.h_dim, self.rank2
        idx = 0
        s1 = [tanh(ho[idx + k]) * 1.4 for k in range(r1)]
        idx += r1
        db1 = [ho[idx + i] * 0.6 for i in range(h_dim)]
        idx += h_dim
        dgamma = [tanh(ho[idx + i]) * 0.85 for i in range(h_dim)]
        idx += h_dim
        beta = [ho[idx + i] * 0.45 for i in range(h_dim)]
        idx += h_dim
        s2 = [tanh(ho[idx + k]) * 1.4 for k in range(r2)]
        idx += r2
        db2 = [ho[idx + o] * 0.5 for o in range(3)]

        # W_eff = W_0 + U1 @ diag(s1) @ V1^T
        w_eff = [[0.0] * self.d_in for _ in range(h_dim)]
        delta_w_sq = 0.0
        for i in range(h_dim):
            w0_i = self.w0[i]
            u1_i = self.u1[i]
            we_i = w_eff[i]
            for j in range(self.d_in):
                v1_j = self.v1[j]
                dw = 0.0
                for k in range(r1):
                    dw += u1_i[k] * s1[k] * v1_j[k]
                delta_w_sq += dw * dw
                we_i[j] = w0_i[j] + dw

        b_eff = [self.b0[i] + db1[i] for i in range(h_dim)]
        gamma = [1.0 + dgamma[i] for i in range(h_dim)]

        # W_out_eff = W_out_0 + U2 @ diag(s2) @ V2^T
        w_out_eff = [[0.0] * h_dim for _ in range(3)]
        for o in range(3):
            wo_o = self.w_out0[o]
            u2_o = self.u2[o]
            we_o = w_out_eff[o]
            for i in range(h_dim):
                v2_i = self.v2[i]
                dw = 0.0
                for k in range(r2):
                    dw += u2_o[k] * s2[k] * v2_i[k]
                we_o[i] = wo_o[i] + dw

        b_out_eff = [self.b_out0[o] + db2[o] for o in range(3)]
        aux = {
            "hc": hc,
            "ho": ho,
            "s1": s1,
            "s2": s2,
            "dgamma": dgamma,
            "gamma": gamma,
            "beta": beta,
            "delta_w_norm": math.sqrt(delta_w_sq),
        }
        return w_eff, b_eff, gamma, beta, w_out_eff, b_out_eff, aux

    def _adam_update_2d(
        self, name: str, mat: List[List[float]], grad: List[List[float]], step_lr: float
    ) -> None:
        rows = len(mat)
        cols = len(mat[0])
        flat_n = rows * cols
        if name not in self._m:
            self._m[name] = [0.0] * flat_n
            self._v[name] = [0.0] * flat_n
        m_arr = self._m[name]
        v_arr = self._v[name]
        b1, b2, eps = 0.9, 0.999, 1e-8
        k = 0
        for r in range(rows):
            mr = mat[r]
            gr = grad[r]
            for c in range(cols):
                g = gr[c]
                m = b1 * m_arr[k] + (1.0 - b1) * g
                v = b2 * v_arr[k] + (1.0 - b2) * g * g
                m_arr[k] = m
                v_arr[k] = v
                mr[c] -= step_lr * m / (math.sqrt(v) + eps)
                k += 1

    def _adam_update_1d(
        self, name: str, vec: List[float], grad: List[float], step_lr: float
    ) -> None:
        n = len(vec)
        if name not in self._m:
            self._m[name] = [0.0] * n
            self._v[name] = [0.0] * n
        m_arr = self._m[name]
        v_arr = self._v[name]
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(n):
            g = grad[i]
            m = b1 * m_arr[i] + (1.0 - b1) * g
            v = b2 * v_arr[i] + (1.0 - b2) * g * g
            m_arr[i] = m
            v_arr[i] = v
            vec[i] -= step_lr * m / (math.sqrt(v) + eps)

    def train(
        self,
        bundles: Sequence[LeafSampleBundle],
        steps: int = 44,
        leaves_per_step: int = 56,
        max_px_per_leaf: int = 8,
        lr: float = 0.026,
        seed: int = 303,
    ) -> List[float]:
        """End-to-end analytical backpropagation across backbone, LoRA factors, and HyperNetwork."""
        rng = random.Random(seed)
        n_leaves = len(bundles)
        r1, h_dim, d_in, r2 = self.rank1, self.h_dim, self.d_in, self.rank2
        tanh = math.tanh
        self.loss_history = []

        for st in range(steps):
            # Zero gradient accumulators
            gw0 = [[0.0] * d_in for _ in range(h_dim)]
            gb0 = [0.0] * h_dim
            gw_out0 = [[0.0] * h_dim for _ in range(3)]
            gb_out0 = [0.0, 0.0, 0.0]
            gu1 = [[0.0] * r1 for _ in range(h_dim)]
            gv1 = [[0.0] * r1 for _ in range(d_in)]
            gu2 = [[0.0] * r2 for _ in range(3)]
            gv2 = [[0.0] * r2 for _ in range(h_dim)]
            gwh1 = [[0.0] * self.d_ctx for _ in range(self.hyper_h)]
            gbh1 = [0.0] * self.hyper_h
            gwh2 = [[0.0] * self.hyper_h for _ in range(self.hyper_out)]
            gbh2 = [0.0] * self.hyper_out

            chosen = [rng.randrange(n_leaves) for _ in range(min(leaves_per_step, n_leaves))]
            total_px = 0
            loss_sum = 0.0

            # Pre-count pixels for unbiased scaling
            sampled_items: List[Tuple[LeafSampleBundle, List[int]]] = []
            for li in chosen:
                b = bundles[li]
                m_px = len(b.inputs)
                if m_px <= max_px_per_leaf:
                    p_idxs = list(range(m_px))
                else:
                    p_idxs = [rng.randrange(m_px) for _ in range(max_px_per_leaf)]
                sampled_items.append((b, p_idxs))
                total_px += len(p_idxs)

            inv_total = 1.0 / max(1, total_px)

            for b, p_idxs in sampled_items:
                w_eff, b_eff, gamma, beta, w_out_eff, b_out_eff, aux = self.synthesize_leaf_weights(
                    b.context_c
                )
                hc = aux["hc"]
                ho = aux["ho"]
                s1 = aux["s1"]
                s2 = aux["s2"]
                assert isinstance(hc, list) and isinstance(ho, list)
                assert isinstance(s1, list) and isinstance(s2, list)

                # Accumulate leaf-level gradients w.r.t. synthesized weights
                d_weff = [[0.0] * d_in for _ in range(h_dim)]
                d_beff = [0.0] * h_dim
                d_gamma = [0.0] * h_dim
                d_beta = [0.0] * h_dim
                d_wout = [[0.0] * h_dim for _ in range(3)]
                d_bout = [0.0, 0.0, 0.0]

                wo0, wo1, wo2 = w_out_eff[0], w_out_eff[1], w_out_eff[2]
                dwo0, dwo1, dwo2 = d_wout[0], d_wout[1], d_wout[2]

                for pi in p_idxs:
                    x = b.inputs[pi]
                    tgt = b.targets[pi]
                    wt = b.pixel_weights[pi]

                    a = [0.0] * h_dim
                    hf = [0.0] * h_dim
                    for i in range(h_dim):
                        row = w_eff[i]
                        s = b_eff[i]
                        for j in range(d_in):
                            s += row[j] * x[j]
                        ai = tanh(s)
                        a[i] = ai
                        hf[i] = gamma[i] * ai + beta[i]

                    y0, y1, y2 = b_out_eff[0], b_out_eff[1], b_out_eff[2]
                    for i in range(h_dim):
                        hi = hf[i]
                        y0 += wo0[i] * hi
                        y1 += wo1[i] * hi
                        y2 += wo2[i] * hi

                    e0 = y0 - tgt[0]
                    e1 = y1 - tgt[1]
                    e2 = y2 - tgt[2]
                    loss_sum += e0 * e0 + e1 * e1 + e2 * e2

                    sc = 2.0 * wt * inv_total
                    g0, g1, g2 = e0 * sc, e1 * sc, e2 * sc
                    d_bout[0] += g0
                    d_bout[1] += g1
                    d_bout[2] += g2

                    for i in range(h_dim):
                        hi = hf[i]
                        dwo0[i] += g0 * hi
                        dwo1[i] += g1 * hi
                        dwo2[i] += g2 * hi
                        dhf = wo0[i] * g0 + wo1[i] * g1 + wo2[i] * g2
                        ai = a[i]
                        d_gamma[i] += dhf * ai
                        d_beta[i] += dhf
                        dpre = dhf * gamma[i] * (1.0 - ai * ai)
                        d_beff[i] += dpre
                        d_row = d_weff[i]
                        for j in range(d_in):
                            d_row[j] += dpre * x[j]

                # Backprop ONCE per leaf from synthesized weights to shared base, LoRA, & HyperNet
                for i in range(h_dim):
                    gb0[i] += d_beff[i]
                    gw0_i = gw0[i]
                    dwe_i = d_weff[i]
                    for j in range(d_in):
                        gw0_i[j] += dwe_i[j]

                for o in range(3):
                    gb_out0[o] += d_bout[o]
                    gwo_o = gw_out0[o]
                    dwo_o = d_wout[o]
                    for i in range(h_dim):
                        gwo_o[i] += dwo_o[i]

                # Layer 1 LoRA: W_eff = W_0 + sum_k s1[k] * u1[:,k] v1[:,k]^T
                ds1 = [0.0] * r1
                for k in range(r1):
                    sk = s1[k]
                    acc_s = 0.0
                    for i in range(h_dim):
                        uik = self.u1[i][k]
                        dwe_i = d_weff[i]
                        dot_v = 0.0
                        for j in range(d_in):
                            dot_v += dwe_i[j] * self.v1[j][k]
                        acc_s += uik * dot_v
                        gu1[i][k] += sk * dot_v
                    ds1[k] = acc_s
                    for j in range(d_in):
                        dot_u = 0.0
                        for i in range(h_dim):
                            dot_u += d_weff[i][j] * self.u1[i][k]
                        gv1[j][k] += sk * dot_u

                # Layer 2 LoRA
                ds2 = [0.0] * r2
                for k in range(r2):
                    sk = s2[k]
                    acc_s = 0.0
                    for o in range(3):
                        uok = self.u2[o][k]
                        dwo_o = d_wout[o]
                        dot_v = 0.0
                        for i in range(h_dim):
                            dot_v += dwo_o[i] * self.v2[i][k]
                        acc_s += uok * dot_v
                        gu2[o][k] += sk * dot_v
                    ds2[k] = acc_s
                    for i in range(h_dim):
                        dot_u = 0.0
                        for o in range(3):
                            dot_u += d_wout[o][i] * self.u2[o][k]
                        gv2[i][k] += sk * dot_u

                # Assemble gradient w.r.t. HyperNet raw output ho
                dho = [0.0] * self.hyper_out
                idx = 0
                for k in range(r1):
                    t = s1[k] / 1.4
                    dho[idx + k] = ds1[k] * 1.4 * (1.0 - t * t)
                idx += r1
                for i in range(h_dim):
                    dho[idx + i] = d_beff[i] * 0.6
                idx += h_dim
                for i in range(h_dim):
                    t = (gamma[i] - 1.0) / 0.85
                    dho[idx + i] = d_gamma[i] * 0.85 * (1.0 - t * t)
                idx += h_dim
                for i in range(h_dim):
                    dho[idx + i] = d_beta[i] * 0.45
                idx += h_dim
                for k in range(r2):
                    t = s2[k] / 1.4
                    dho[idx + k] = ds2[k] * 1.4 * (1.0 - t * t)
                idx += r2
                for o in range(3):
                    dho[idx + o] = d_bout[o] * 0.5

                # Backprop through HyperNet layer 2 & layer 1
                dhc = [0.0] * self.hyper_h
                for o in range(self.hyper_out):
                    go = dho[o]
                    if go == 0.0:
                        continue
                    gbh2[o] += go
                    g_row = gwh2[o]
                    w_row = self.wh2[o]
                    for j in range(self.hyper_h):
                        g_row[j] += go * hc[j]
                        dhc[j] += w_row[j] * go

                ctx = b.context_c
                for i in range(self.hyper_h):
                    dpre = dhc[i] * (1.0 - hc[i] * hc[i])
                    gbh1[i] += dpre
                    g_row = gwh1[i]
                    for j in range(self.d_ctx):
                        g_row[j] += dpre * ctx[j]

            # Adam parameter update
            self.step_t += 1
            bc1 = 1.0 - (0.9 ** self.step_t)
            bc2 = 1.0 - (0.999 ** self.step_t)
            cur_lr = lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, steps))))
            step_lr = cur_lr * math.sqrt(bc2) / bc1

            self._adam_update_2d("w0", self.w0, gw0, step_lr)
            self._adam_update_1d("b0", self.b0, gb0, step_lr)
            self._adam_update_2d("w_out0", self.w_out0, gw_out0, step_lr)
            self._adam_update_1d("b_out0", self.b_out0, gb_out0, step_lr)
            self._adam_update_2d("u1", self.u1, gu1, step_lr * 1.2)
            self._adam_update_2d("v1", self.v1, gv1, step_lr * 1.2)
            self._adam_update_2d("u2", self.u2, gu2, step_lr * 1.2)
            self._adam_update_2d("v2", self.v2, gv2, step_lr * 1.2)
            self._adam_update_2d("wh1", self.wh1, gwh1, step_lr * 1.35)
            self._adam_update_1d("bh1", self.bh1, gbh1, step_lr * 1.35)
            self._adam_update_2d("wh2", self.wh2, gwh2, step_lr * 1.35)
            self._adam_update_1d("bh2", self.bh2, gbh2, step_lr * 1.35)

            self.loss_history.append(loss_sum / max(1, 3 * total_px))

        return self.loss_history

    def render_with_telemetry(
        self, size: int, bundles: Sequence[LeafSampleBundle]
    ) -> Tuple[List[List[Tuple[float, float, float]]], Dict[str, Dict[str, object]]]:
        """Render full image AND collect per-specialist FiLM/LoRA modulation telemetry."""
        img = [[(0.0, 0.0, 0.0)] * size for _ in range(size)]
        tanh = math.tanh
        h_dim, d_in = self.h_dim, self.d_in

        # Track mean gamma, beta, delta_w_norm per specialist regime
        acc: Dict[str, List[float]] = {
            name: [0.0, 0.0, 0.0, 0.0] for name in SPECIALIST_NAMES
        }  # [gamma_mean, beta_abs, dw_norm, count]

        for b in bundles:
            w_eff, b_eff, gamma, beta, w_out_eff, b_out_eff, aux = self.synthesize_leaf_weights(
                b.context_c
            )
            sname = SPECIALIST_NAMES[b.specialist_id]
            acc[sname][0] += sum(gamma) / h_dim
            acc[sname][1] += sum(abs(v) for v in beta) / h_dim
            acc[sname][2] += float(aux["delta_w_norm"])
            acc[sname][3] += 1.0

            wo0, wo1, wo2 = w_out_eff[0], w_out_eff[1], w_out_eff[2]
            for (x, y), xf, c0 in zip(b.coords, b.inputs, b.l0_rgb):
                hf = [0.0] * h_dim
                for i in range(h_dim):
                    row = w_eff[i]
                    s = b_eff[i]
                    for j in range(d_in):
                        s += row[j] * xf[j]
                    hf[i] = gamma[i] * tanh(s) + beta[i]
                r = b_out_eff[0]
                g = b_out_eff[1]
                bl = b_out_eff[2]
                for i in range(h_dim):
                    hi = hf[i]
                    r += wo0[i] * hi
                    g += wo1[i] * hi
                    bl += wo2[i] * hi
                img[y][x] = (_clamp01(c0[0] + r), _clamp01(c0[1] + g), _clamp01(c0[2] + bl))

        telemetry: Dict[str, Dict[str, object]] = {}
        for name, vals in acc.items():
            cnt = max(1.0, vals[3])
            telemetry[name] = {
                "routed_leaves": int(vals[3]),
                "mean_film_gamma": round(vals[0] / cnt, 4),
                "mean_film_abs_beta": round(vals[1] / cnt, 4),
                "mean_lora_delta_w_norm": round(vals[2] / cnt, 4),
            }
        return img, telemetry


def run_micromodel_hypernet_benchmark(size: int = 64) -> Dict[str, object]:
    """
    Train and quantitatively benchmark all three neural architectures on StudioReferencePlate.
    """
    t0 = time.perf_counter()
    plate = generate_studio_reference_plate(size=size, seed=42)
    qt = AdaptiveQuadtree(
        plate, max_depth=4, min_size=4, threshold=0.22, mode="composite", balance_2_to_1=True
    )
    l0_base = qt.render_bilinear_coarse_base(block_size=8)
    bundles = build_leaf_bundles(plate, qt, l0_base)
    avg_px_leaf = (size * size) / max(1, len(bundles))

    # Build a high-curvature crease mask for crease_hf_retention
    crease_mask = [
        [min(1.0, qt.curv[y][x] * 1.4 + plate.saliency[y][x] * 0.4) for x in range(size)]
        for y in range(size)
    ]

    l0_psnr = compute_psnr(plate.rgb, l0_base)
    l0_ssim = compute_ssim(plate.rgb, l0_base)

    # (A) Monolithic Uniform MLP
    ta0 = time.perf_counter()
    mono = MonolithicUniformMLP(d_in=12, h_dim=10, seed=11)
    mono.train(bundles, steps=44, batch_size=360, lr=0.030, seed=101)
    img_mono = mono.render(size, bundles)
    ta_ms = (time.perf_counter() - ta0) * 1000.0
    mono_psnr = compute_psnr(plate.rgb, img_mono)
    mono_ssim = compute_ssim(plate.rgb, img_mono)
    mono_hf = compute_hf_retention(plate.rgb, img_mono, crease_mask)

    # (B) 5-Specialist Micro-Model Fleet
    tb0 = time.perf_counter()
    fleet = SpecialistMicroModelFleet(d_in=12, h_dim=8, seed=23)
    fleet.train(bundles, steps=52, lr=0.034, seed=202)
    img_fleet = fleet.render(size, bundles)
    tb_ms = (time.perf_counter() - tb0) * 1000.0
    fleet_psnr = compute_psnr(plate.rgb, img_fleet)
    fleet_ssim = compute_ssim(plate.rgb, img_fleet)
    fleet_hf = compute_hf_retention(plate.rgb, img_fleet, crease_mask)

    # (C) Adaptive FiLM + Low-Rank LoRA HyperNetwork
    tc0 = time.perf_counter()
    hyper = AdaptiveFiLMLoRAHyperNet(
        d_in=12, h_dim=10, d_ctx=6, rank1=4, rank2=3, hyper_h=12, seed=37
    )
    hyper.train(bundles, steps=58, leaves_per_step=64, max_px_per_leaf=8, lr=0.022, seed=303)
    img_hyper, film_telemetry = hyper.render_with_telemetry(size, bundles)
    tc_ms = (time.perf_counter() - tc0) * 1000.0
    hyper_psnr = compute_psnr(plate.rgb, img_hyper)
    hyper_ssim = compute_ssim(plate.rgb, img_hyper)
    hyper_hf = compute_hf_retention(plate.rgb, img_hyper, crease_mask)

    total_ms = (time.perf_counter() - t0) * 1000.0
    hypernet_gain_vs_mono = hyper_psnr - mono_psnr
    hypernet_gain_vs_fleet = hyper_psnr - fleet_psnr
    fleet_gain_vs_mono = fleet_psnr - mono_psnr

    return {
        "plate_size": size,
        "quadtree_leaves": len(bundles),
        "avg_pixels_per_leaf": round(avg_px_leaf, 2),
        "runtime_ms": round(total_ms, 2),
        "coarse_l0_baseline": {
            "psnr_db": round(l0_psnr, 3),
            "ssim": round(l0_ssim, 4),
        },
        "monolithic_uniform_mlp": {
            "train_and_render_ms": round(ta_ms, 2),
            "psnr_db": round(mono_psnr, 3),
            "ssim": round(mono_ssim, 4),
            "crease_hf_retention": round(mono_hf, 4),
            "active_params_per_leaf": mono.net.param_count,
            "flops_per_pixel": mono.net.flops_per_pixel,
            "initial_loss": round(mono.loss_history[0], 5),
            "final_loss": round(mono.loss_history[-1], 5),
        },
        "specialist_micro_model_fleet": {
            "train_and_render_ms": round(tb_ms, 2),
            "specialists": list(SPECIALIST_NAMES),
            "routed_leaf_counts": fleet.leaf_counts,
            "psnr_db": round(fleet_psnr, 3),
            "ssim": round(fleet_ssim, 4),
            "crease_hf_retention": round(fleet_hf, 4),
            "active_params_per_leaf": fleet.active_params_per_leaf,
            "flops_per_pixel": fleet.flops_per_pixel,
            "psnr_gain_vs_monolithic_db": round(fleet_gain_vs_mono, 3),
            "initial_loss": round(fleet.loss_history[0], 5),
            "final_loss": round(fleet.loss_history[-1], 5),
        },
        "adaptive_film_lora_hypernet": {
            "train_and_render_ms": round(tc_ms, 2),
            "psnr_db": round(hyper_psnr, 3),
            "ssim": round(hyper_ssim, 4),
            "crease_hf_retention": round(hyper_hf, 4),
            "active_params_per_leaf": hyper.active_params_per_leaf,
            "flops_per_pixel": hyper.flops_per_pixel(avg_px_leaf),
            "hypernet_psnr_gain_db": round(hypernet_gain_vs_mono, 3),
            "psnr_gain_vs_fleet_db": round(hypernet_gain_vs_fleet, 3),
            "initial_loss": round(hyper.loss_history[0], 5),
            "final_loss": round(hyper.loss_history[-1], 5),
            "film_lora_modulation_by_regime": film_telemetry,
        },
        "headline_metrics": {
            "monolithic_psnr_db": round(mono_psnr, 3),
            "specialist_fleet_psnr_db": round(fleet_psnr, 3),
            "hypernet_psnr_db": round(hyper_psnr, 3),
            "hypernet_psnr_gain_db": round(hypernet_gain_vs_mono, 3),
            "hypernet_ssim": round(hyper_ssim, 4),
            "hypernet_crease_hf_retention": round(hyper_hf, 4),
        },
    }


if __name__ == "__main__":
    res = run_micromodel_hypernet_benchmark(size=64)
    print(json.dumps(res["headline_metrics"], indent=2))
    print(
        f"Runtime: {res['runtime_ms']} ms | "
        f"Mono={res['monolithic_uniform_mlp']['psnr_db']} dB ({res['monolithic_uniform_mlp']['active_params_per_leaf']}p) | "
        f"Fleet={res['specialist_micro_model_fleet']['psnr_db']} dB ({res['specialist_micro_model_fleet']['active_params_per_leaf']}p) | "
        f"HyperNet={res['adaptive_film_lora_hypernet']['psnr_db']} dB ({res['adaptive_film_lora_hypernet']['active_params_per_leaf']}p)"
    )
    print("Specialist counts:", res["specialist_micro_model_fleet"]["routed_leaf_counts"])
    print("FiLM/LoRA telemetry:", json.dumps(res["adaptive_film_lora_hypernet"]["film_lora_modulation_by_regime"], indent=2))
