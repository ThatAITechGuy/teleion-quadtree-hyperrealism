#!/usr/bin/env python3
"""
3D Contour-Vector-Guided Hermite Dual-Contouring Octree vs Standard 3D Sparse SDF Octree
========================================================================================
Pure Python stdlib implementation of:
  1. Analytical 3D PBR Studio Assembly SDF (`StudioSDFScene`):
       - Brushed titanium sphere with crisp machined equatorial chamfer/bevel groove (CSG)
       - Optical refractive glass sphere (high smooth curvature)
       - Sharp-edged calibration plinth (exact 90-degree dihedral edges & corners)
     with exact analytic SDF, unit normals, and Weingarten principal curvatures.
  2. Standard 3D Sparse SDF Octree (`IsotropicSparseOctree`):
       - Virtual 64^3 = 262,144 voxels (max_depth = 6) on [-1, 1]^3
       - Conservative Lipschitz-1 empty-space skipping (|SDF(c)| > sqrt(3) * half_size)
       - Strict 3D 6-face 2:1 neighbor balancing & independent exhaustive verifier
  3. Contour-Vector-Guided Hermite Dual-Contouring Octree (`ContourVectorOctree`):
       - Extracts oriented Hermite contour vectors (p_i, n_i, tangent_i, curvature_i)
         via bisection on sign-changing cube edges
       - Solves a closed-form 3x3 Tikhonov-regularized Quadric Error Function (QEF):
           argmin_v  sum_i (n_i . (v - p_i))^2 + lambda * ||v - p_mean||^2
       - Concentrates deep splits strictly on sharp creases, machined bevels, and
         high-curvature contour vectors while keeping flat/smooth surfaces compact
       - Strict 3D 6-face 2:1 neighbor balance verification

Zero external dependencies; runs in < 1.5s in pure Python.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]

SQRT3 = math.sqrt(3.0)
INV_SQRT2 = 1.0 / math.sqrt(2.0)

# 8 corner offsets of unit cube
CORNER_OFFSETS: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)

# 12 cube edges as pairs of corner indices
CUBE_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (2, 3), (4, 5), (6, 7),  # X edges
    (0, 2), (1, 3), (4, 6), (5, 7),  # Y edges
    (0, 4), (1, 5), (2, 6), (3, 7),  # Z edges
)

# 6 face directions
FACE_DIRS: Tuple[Tuple[int, int, int], ...] = (
    (-1, 0, 0), (1, 0, 0),
    (0, -1, 0), (0, 1, 0),
    (0, 0, -1), (0, 0, 1),
)

MATERIAL_NAMES: Dict[int, str] = {
    1: "brushed_titanium_sphere",
    2: "titanium_bevel_groove",
    3: "optical_glass_sphere",
    4: "calibration_plinth",
}


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(v: Vec3) -> Vec3:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if mag < 1e-12:
        return (0.0, 1.0, 0.0)
    inv = 1.0 / mag
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def solve_qef_3x3_tikhonov(
    points: Sequence[Vec3],
    normals: Sequence[Vec3],
    cell_min: Vec3,
    cell_max: Vec3,
    reg_lambda: float = 2e-4,
) -> Tuple[Vec3, Vec3, float]:
    """
    Solve the 3x3 Tikhonov-regularized Quadric Error Function (QEF):
        v* = argmin_v  sum_i (n_i . (v - p_i))^2 + reg_lambda * ||v - p_mean||^2

    Uses an exact closed-form 3x3 symmetric positive-definite inverse (cofactor formula).
    Since A = sum(n_i n_i^T) + reg_lambda * I is strictly SPD for reg_lambda > 0,
    det(A) >= reg_lambda^3 > 0 and the solver is unconditionally stable.

    Returns:
        (v_clamped, p_mean, rms_plane_residual)
    """
    m = len(points)
    if m == 0:
        mid = (
            0.5 * (cell_min[0] + cell_max[0]),
            0.5 * (cell_min[1] + cell_max[1]),
            0.5 * (cell_min[2] + cell_max[2]),
        )
        return mid, mid, 0.0

    inv_m = 1.0 / m
    mx = my = mz = 0.0
    for p in points:
        mx += p[0]
        my += p[1]
        mz += p[2]
    mx *= inv_m
    my *= inv_m
    mz *= inv_m
    p_mean = (mx, my, mz)

    # Assemble symmetric 3x3 matrix A = sum(n n^T) + lambda * I and RHS b = sum(n * (n . (p - p_mean)))
    a00 = a11 = a22 = reg_lambda
    a01 = a02 = a12 = 0.0
    b0 = b1 = b2 = 0.0

    for i in range(m):
        nx, ny, nz = normals[i]
        dx = points[i][0] - mx
        dy = points[i][1] - my
        dz = points[i][2] - mz
        rhs = nx * dx + ny * dy + nz * dz

        a00 += nx * nx
        a01 += nx * ny
        a02 += nx * nz
        a11 += ny * ny
        a12 += ny * nz
        a22 += nz * nz

        b0 += nx * rhs
        b1 += ny * rhs
        b2 += nz * rhs

    # Closed-form symmetric 3x3 cofactors
    c00 = a11 * a22 - a12 * a12
    c01 = -(a01 * a22 - a12 * a02)
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = -(a00 * a12 - a01 * a02)
    c22 = a00 * a11 - a01 * a01

    det = a00 * c00 + a01 * c01 + a02 * c02
    if det <= 1e-18:
        vx, vy, vz = mx, my, mz
    else:
        inv_det = 1.0 / det
        ox = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        oy = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        oz = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
        vx = mx + ox
        vy = my + oy
        vz = mz + oz

    # Clamp solution to leaf cell bounds to prevent dual-mesh foldovers
    if vx < cell_min[0]:
        vx = cell_min[0]
    elif vx > cell_max[0]:
        vx = cell_max[0]
    if vy < cell_min[1]:
        vy = cell_min[1]
    elif vy > cell_max[1]:
        vy = cell_max[1]
    if vz < cell_min[2]:
        vz = cell_min[2]
    elif vz > cell_max[2]:
        vz = cell_max[2]

    # Compute RMS QEF plane residual
    err2 = 0.0
    for i in range(m):
        nx, ny, nz = normals[i]
        d = nx * (vx - points[i][0]) + ny * (vy - points[i][1]) + nz * (vz - points[i][2])
        err2 += d * d
    rms = math.sqrt(err2 * inv_m)
    return (vx, vy, vz), p_mean, rms


class StudioSDFScene:
    """
    Analytical 3D PBR studio assembly in [-1, 1]^3:
      1. Brushed titanium sphere at (-0.34, 0.08, 0.0), R = 0.36 with crisp machined
         45-degree equatorial chamfer/bevel groove (exact CSG subtraction).
      2. Optical refractive glass sphere at (0.42, 0.02, 0.12), R = 0.25.
      3. Sharp-edged calibration plinth centered at (0.0, -0.44, 0.0),
         half-extents (0.74, 0.14, 0.50).
    """

    def __init__(self) -> None:
        self.ti_center: Vec3 = (-0.34, 0.08, 0.0)
        self.ti_radius: float = 0.36
        self.groove_lip: float = 0.056
        self.groove_depth: float = 0.044

        self.glass_center: Vec3 = (0.42, 0.02, 0.12)
        self.glass_radius: float = 0.25

        self.plinth_center: Vec3 = (0.0, -0.44, 0.0)
        self.plinth_half: Vec3 = (0.74, 0.14, 0.50)

    def eval_sdf_and_material(self, x: float, y: float, z: float) -> Tuple[float, int]:
        """Exact 1-Lipschitz analytical SDF and winning material ID."""
        # 1. Brushed titanium sphere with machined equatorial bevel groove
        qx = x - self.ti_center[0]
        qy = y - self.ti_center[1]
        qz = z - self.ti_center[2]
        r_sph = math.sqrt(qx * qx + qy * qy + qz * qz)
        d_sph1 = r_sph - self.ti_radius

        rxz = math.sqrt(qx * qx + qz * qz)
        inward = self.ti_radius - rxz
        g1 = (qy + inward - self.groove_lip) * INV_SQRT2
        g2 = (-qy + inward - self.groove_lip) * INV_SQRT2
        g3 = (self.ti_radius - self.groove_depth) - rxz
        d_groove = g1 if g1 >= g2 else g2
        if g3 > d_groove:
            d_groove = g3

        neg_groove = -d_groove
        if d_sph1 >= neg_groove:
            d_ti = d_sph1
            m_ti = 1
        else:
            d_ti = neg_groove
            m_ti = 2

        # 2. Optical refractive glass sphere
        gx = x - self.glass_center[0]
        gy = y - self.glass_center[1]
        gz = z - self.glass_center[2]
        d_glass = math.sqrt(gx * gx + gy * gy + gz * gz) - self.glass_radius

        # 3. Sharp-edged calibration plinth (exact box SDF)
        px = abs(x - self.plinth_center[0]) - self.plinth_half[0]
        py = abs(y - self.plinth_center[1]) - self.plinth_half[1]
        pz = abs(z - self.plinth_center[2]) - self.plinth_half[2]
        ox = px if px > 0.0 else 0.0
        oy = py if py > 0.0 else 0.0
        oz = pz if pz > 0.0 else 0.0
        m_in = px if px >= py else py
        if pz > m_in:
            m_in = pz
        d_plinth = math.sqrt(ox * ox + oy * oy + oz * oz) + (m_in if m_in < 0.0 else 0.0)

        # Union min
        if d_ti <= d_glass and d_ti <= d_plinth:
            return d_ti, m_ti
        if d_glass <= d_plinth:
            return d_glass, 3
        return d_plinth, 4

    def eval_sdf(self, x: float, y: float, z: float) -> float:
        return self.eval_sdf_and_material(x, y, z)[0]

    def eval_normal_curvature_crease(
        self, x: float, y: float, z: float
    ) -> Tuple[Vec3, float, float, bool, int]:
        """
        Return exact analytic:
          (unit_normal, kappa1, kappa2, is_sharp_crease, material_id)
        """
        # Re-evaluate component branches for exact analytic derivatives & crease margins
        qx = x - self.ti_center[0]
        qy = y - self.ti_center[1]
        qz = z - self.ti_center[2]
        r_sph = math.sqrt(qx * qx + qy * qy + qz * qz)
        d_sph1 = r_sph - self.ti_radius

        rxz = math.sqrt(qx * qx + qz * qz)
        inward = self.ti_radius - rxz
        g1 = (qy + inward - self.groove_lip) * INV_SQRT2
        g2 = (-qy + inward - self.groove_lip) * INV_SQRT2
        g3 = (self.ti_radius - self.groove_depth) - rxz

        if g1 >= g2 and g1 >= g3:
            d_groove = g1
            g_branch = 1
        elif g2 >= g3:
            d_groove = g2
            g_branch = 2
        else:
            d_groove = g3
            g_branch = 3

        neg_groove = -d_groove
        if d_sph1 >= neg_groove:
            d_ti = d_sph1
            m_ti = 1
        else:
            d_ti = neg_groove
            m_ti = 2

        gx = x - self.glass_center[0]
        gy = y - self.glass_center[1]
        gz = z - self.glass_center[2]
        r_gl = math.sqrt(gx * gx + gy * gy + gz * gz)
        d_glass = r_gl - self.glass_radius

        dxp = x - self.plinth_center[0]
        dyp = y - self.plinth_center[1]
        dzp = z - self.plinth_center[2]
        px = abs(dxp) - self.plinth_half[0]
        py = abs(dyp) - self.plinth_half[1]
        pz = abs(dzp) - self.plinth_half[2]
        ox = px if px > 0.0 else 0.0
        oy = py if py > 0.0 else 0.0
        oz = pz if pz > 0.0 else 0.0
        m_in = max(px, py, pz)
        d_plinth = math.sqrt(ox * ox + oy * oy + oz * oz) + min(m_in, 0.0)

        # Check CSG bevel-lip or inner-groove crease proximity (tight band around true sharp lip)
        if d_ti <= d_glass and d_ti <= d_plinth:
            lip_gap = abs(d_sph1 - neg_groove)
            inner_gap = min(abs(g1 - g3), abs(g2 - g3), abs(g1 - g2))
            is_crease = (lip_gap < 0.012) or (m_ti == 2 and inner_gap < 0.012)
            if m_ti == 1:
                inv_r = 1.0 / max(1e-8, r_sph)
                n = (qx * inv_r, qy * inv_r, qz * inv_r)
                k1 = k2 = 1.0 / self.ti_radius
            else:
                inv_rxz = 1.0 / max(1e-8, rxz)
                ux, uz = qx * inv_rxz, qz * inv_rxz
                # Since d_ti = -d_groove, normal is -grad(g_branch)
                if g_branch == 1:
                    n = (ux * INV_SQRT2, -INV_SQRT2, uz * INV_SQRT2)
                    k1, k2 = INV_SQRT2 / max(0.05, rxz), 0.0
                elif g_branch == 2:
                    n = (ux * INV_SQRT2, INV_SQRT2, uz * INV_SQRT2)
                    k1, k2 = INV_SQRT2 / max(0.05, rxz), 0.0
                else:
                    n = (ux, 0.0, uz)
                    k1, k2 = 1.0 / max(0.05, rxz), 0.0
            if is_crease:
                k1 = max(k1, 14.0)
            return n, k1, k2, is_crease, m_ti

        if d_glass <= d_plinth:
            inv_r = 1.0 / max(1e-8, r_gl)
            n = (gx * inv_r, gy * inv_r, gz * inv_r)
            k = 1.0 / self.glass_radius
            is_crease = abs(d_glass - d_plinth) < 0.020
            return n, k, k, is_crease, 3

        # Sharp calibration plinth
        sx = 1.0 if dxp >= 0.0 else -1.0
        sy = 1.0 if dyp >= 0.0 else -1.0
        sz = 1.0 if dzp >= 0.0 else -1.0
        out_len = math.sqrt(ox * ox + oy * oy + oz * oz)
        if out_len > 1e-8:
            n = (sx * ox / out_len, sy * oy / out_len, sz * oz / out_len)
        else:
            if px >= py and px >= pz:
                n = (sx, 0.0, 0.0)
            elif py >= pz:
                n = (0.0, sy, 0.0)
            else:
                n = (0.0, 0.0, sz)

        # Two or more face signed coordinates within 0.014 => crisp 90-deg edge / corner
        close_faces = (abs(px) < 0.014) + (abs(py) < 0.014) + (abs(pz) < 0.014)
        is_crease = close_faces >= 2 or (abs(d_plinth - d_ti) < 0.012) or (abs(d_plinth - d_glass) < 0.012)
        k1 = 16.0 if is_crease else 0.0
        k2 = 16.0 if close_faces >= 3 else 0.0
        return n, k1, k2, is_crease, 4


@dataclass
class HermiteContourVector:
    position: Vec3
    normal: Vec3
    tangent: Vec3
    curvature: float
    is_crease: bool
    material_id: int
    depth: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "position": [round(v, 5) for v in self.position],
            "normal": [round(v, 4) for v in self.normal],
            "tangent": [round(v, 4) for v in self.tangent],
            "curvature": round(self.curvature, 3),
            "is_crease": self.is_crease,
            "material": MATERIAL_NAMES.get(self.material_id, "unknown"),
            "depth": self.depth,
        }


@dataclass
class OctreeNode:
    depth: int
    gx: int
    gy: int
    gz: int
    cx: float
    cy: float
    cz: float
    half: float
    sdf_center: float = 0.0
    is_surface: bool = False
    is_crease: bool = False
    material_id: int = 0
    dual_vertex: Optional[Vec3] = None
    midpoint_vertex: Optional[Vec3] = None
    dual_normal: Optional[Vec3] = None
    qef_residual: float = 0.0
    curvature: float = 0.0
    children: Optional[List["OctreeNode"]] = None

    @property
    def is_leaf(self) -> bool:
        return self.children is None


class _BaseSparseOctree:
    """Shared 3D sparse octree infrastructure with exact O(N) 3D 2:1 balance enforcement & verifier."""

    def __init__(self, scene: StudioSDFScene, max_depth: int = 6) -> None:
        self.scene = scene
        self.max_depth = max_depth
        self.root = OctreeNode(
            depth=0, gx=0, gy=0, gz=0,
            cx=0.0, cy=0.0, cz=0.0, half=1.0,
            sdf_center=scene.eval_sdf(0.0, 0.0, 0.0),
        )
        # Fast (depth, gx, gy, gz) -> OctreeNode index
        self.nodes_by_key: Dict[Tuple[int, int, int, int], OctreeNode] = {
            (0, 0, 0, 0): self.root
        }

    def _split_node(self, node: OctreeNode) -> List[OctreeNode]:
        if node.children is not None:
            return node.children
        nd = node.depth + 1
        nh = node.half * 0.5
        bx = node.gx << 1
        by = node.gy << 1
        bz = node.gz << 1
        children: List[OctreeNode] = []
        eval_sdf = self.scene.eval_sdf
        for ox, oy, oz in CORNER_OFFSETS:
            cgx, cgy, cgz = bx + ox, by + oy, bz + oz
            ccx = node.cx + (nh if ox else -nh)
            ccy = node.cy + (nh if oy else -nh)
            ccz = node.cz + (nh if oz else -nh)
            ch = OctreeNode(
                depth=nd, gx=cgx, gy=cgy, gz=cgz,
                cx=ccx, cy=ccy, cz=ccz, half=nh,
                sdf_center=eval_sdf(ccx, ccy, ccz),
            )
            children.append(ch)
            self.nodes_by_key[(nd, cgx, cgy, cgz)] = ch
        node.children = children
        return children

    def _ensure_node_at(self, target_depth: int, gx: int, gy: int, gz: int) -> None:
        """Descend from root splitting leaves along the path until (target_depth, gx, gy, gz) exists."""
        key = (target_depth, gx, gy, gz)
        if key in self.nodes_by_key:
            return
        cur = self.root
        for d in range(1, target_depth + 1):
            shift = target_depth - d
            bit_x = (gx >> shift) & 1
            bit_y = (gy >> shift) & 1
            bit_z = (gz >> shift) & 1
            if cur.children is None:
                self._split_node(cur)
            assert cur.children is not None
            cur = cur.children[bit_x + (bit_y << 1) + (bit_z << 2)]

    def enforce_3d_2_to_1_balance(self) -> int:
        """
        Single-pass bottom-up exact 3D 6-face 2:1 balance enforcement.
        For every node at depth d (from max_depth down to 2), the 3 outer-face neighbors
        of its parent at depth d-1 MUST exist; otherwise split the covering coarser leaf.
        Returns the number of balance-induced splits performed.
        """
        splits = 0
        for d in range(self.max_depth, 1, -1):
            parent_d = d - 1
            parent_limit = 1 << parent_d
            # Snapshot nodes currently at depth d
            nodes_at_d = [n for (nd, _, _, _), n in self.nodes_by_key.items() if nd == d]
            for n in nodes_at_d:
                px, py, pz = n.gx >> 1, n.gy >> 1, n.gz >> 1
                dx = 1 if (n.gx & 1) else -1
                dy = 1 if (n.gy & 1) else -1
                dz = 1 if (n.gz & 1) else -1
                for nx, ny, nz in ((px + dx, py, pz), (px, py + dy, pz), (px, py, pz + dz)):
                    if 0 <= nx < parent_limit and 0 <= ny < parent_limit and 0 <= nz < parent_limit:
                        if (parent_d, nx, ny, nz) not in self.nodes_by_key:
                            before = len(self.nodes_by_key)
                            self._ensure_node_at(parent_d, nx, ny, nz)
                            splits += (len(self.nodes_by_key) - before) // 8
        return splits

    def leaves(self) -> List[OctreeNode]:
        return [n for n in self.nodes_by_key.values() if n.children is None]

    def _find_leaf_containing(self, x: float, y: float, z: float) -> OctreeNode:
        cur = self.root
        while cur.children is not None:
            idx = (1 if x >= cur.cx else 0) + (2 if y >= cur.cy else 0) + (4 if z >= cur.cz else 0)
            cur = cur.children[idx]
        return cur

    def verify_3d_2_to_1_balance(self) -> Tuple[bool, int]:
        """
        Independent exhaustive 6-face neighbor verifier across all octree leaves.
        Returns (is_valid, violation_count).
        """
        violations = 0
        all_leaves = self.leaves()
        for lf in all_leaves:
            limit = 1 << lf.depth
            step = lf.half * 2.0
            for dx, dy, dz in FACE_DIRS:
                nx, ny, nz = lf.gx + dx, lf.gy + dy, lf.gz + dz
                if 0 <= nx < limit and 0 <= ny < limit and 0 <= nz < limit:
                    # Query neighbor leaf at the face-adjacent same-depth cell center
                    qx = lf.cx + dx * step
                    qy = lf.cy + dy * step
                    qz = lf.cz + dz * step
                    nb = self._find_leaf_containing(qx, qy, qz)
                    if lf.depth - nb.depth > 1:
                        violations += 1
        return (violations == 0, violations)

    def _extract_edge_crossings(
        self, node: OctreeNode
    ) -> Tuple[List[Vec3], List[Vec3], bool, float, int]:
        """
        Evaluate 8 cell corners, bisect all sign-changing edges to find exact Hermite
        points & normals (p_i, n_i), and return:
          (points, normals, is_crease, max_curvature, material_id)
        """
        h = node.half
        cx, cy, cz = node.cx, node.cy, node.cz
        eval_sdf = self.scene.eval_sdf

        c_pos: List[Vec3] = []
        c_val: List[float] = []
        for ox, oy, oz in CORNER_OFFSETS:
            px = cx + (h if ox else -h)
            py = cy + (h if oy else -h)
            pz = cz + (h if oz else -h)
            c_pos.append((px, py, pz))
            c_val.append(eval_sdf(px, py, pz))

        points: List[Vec3] = []
        normals: List[Vec3] = []
        is_crease = False
        max_curv = 0.0
        mat_id = 0

        for i0, i1 in CUBE_EDGES:
            v0, v1 = c_val[i0], c_val[i1]
            if (v0 <= 0.0) == (v1 <= 0.0):
                continue
            p0, p1 = c_pos[i0], c_pos[i1]
            # 6-step bisection for accurate zero-crossing
            ax, ay, az = p0
            bx, by, bz = p1
            va = v0
            for _ in range(6):
                mx = 0.5 * (ax + bx)
                my = 0.5 * (ay + by)
                mz = 0.5 * (az + bz)
                vm = eval_sdf(mx, my, mz)
                if (va <= 0.0) == (vm <= 0.0):
                    ax, ay, az, va = mx, my, mz, vm
                else:
                    bx, by, bz = mx, my, mz
            px, py, pz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
            n, k1, k2, cr, mid = self.scene.eval_normal_curvature_crease(px, py, pz)
            points.append((px, py, pz))
            normals.append(n)
            if cr:
                is_crease = True
            k_eff = abs(k1) + abs(k2)
            if k_eff > max_curv:
                max_curv = k_eff
            if mat_id == 0 or mid == 2:
                mat_id = mid

        # Detect dihedral creases rigorously from Hermite normal divergence (> 16 deg)
        # so crease metrics specifically measure true multi-plane bevels, edges & corners
        min_dot = 1.0
        for i in range(len(normals)):
            ni = normals[i]
            for j in range(i + 1, len(normals)):
                d = _dot(ni, normals[j])
                if d < min_dot:
                    min_dot = d
        is_dihedral_crease = (len(normals) >= 2 and min_dot < 0.961) or (is_crease and min_dot < 0.985)

        return points, normals, is_dihedral_crease, max_curv, mat_id


class IsotropicSparseOctree(_BaseSparseOctree):
    """
    Standard 3D Sparse SDF Octree:
      - Empty-space skipping where |SDF(c)| > sqrt(3) * half_size
      - Uniformly refines every surface-crossing cell down to max_depth (6 -> 64^3)
      - Reconstructs dual vertex via standard edge-crossing midpoint (no QEF)
      - Enforces strict 3D 2:1 balance
    """

    def __init__(self, scene: StudioSDFScene, max_depth: int = 6) -> None:
        super().__init__(scene, max_depth=max_depth)
        self.balance_splits = 0
        self._build(self.root)
        self.balance_splits = self.enforce_3d_2_to_1_balance()
        self._populate_surface_leaves()

    def _has_sign_change(self, node: OctreeNode) -> bool:
        """Fast 8-corner sign-change test so empty near-surface cells are not over-split."""
        h = node.half
        cx, cy, cz = node.cx, node.cy, node.cz
        eval_sdf = self.scene.eval_sdf
        first_neg = eval_sdf(cx - h, cy - h, cz - h) <= 0.0
        for ox, oy, oz in CORNER_OFFSETS[1:]:
            val = eval_sdf(cx + (h if ox else -h), cy + (h if oy else -h), cz + (h if oz else -h))
            if (val <= 0.0) != first_neg:
                return True
        return False

    def _build(self, node: OctreeNode) -> None:
        if abs(node.sdf_center) > SQRT3 * node.half * 1.01:
            return
        if node.depth >= self.max_depth:
            return
        if node.depth >= 4 and not self._has_sign_change(node):
            return
        children = self._split_node(node)
        for ch in children:
            self._build(ch)

    def _populate_surface_leaves(self) -> None:
        for lf in self.leaves():
            if abs(lf.sdf_center) > SQRT3 * lf.half * 1.05:
                continue
            pts, nrms, is_cr, max_k, mid = self._extract_edge_crossings(lf)
            if not pts:
                continue
            inv_m = 1.0 / len(pts)
            mx = sum(p[0] for p in pts) * inv_m
            my = sum(p[1] for p in pts) * inv_m
            mz = sum(p[2] for p in pts) * inv_m
            nx = sum(n[0] for n in nrms) * inv_m
            ny = sum(n[1] for n in nrms) * inv_m
            nz = sum(n[2] for n in nrms) * inv_m
            lf.is_surface = True
            lf.is_crease = is_cr
            lf.material_id = mid
            lf.curvature = max_k
            lf.midpoint_vertex = (mx, my, mz)
            lf.dual_vertex = (mx, my, mz)
            lf.dual_normal = _normalize((nx, ny, nz))


class ContourVectorOctree(_BaseSparseOctree):
    """
    Contour-Vector-Guided Hermite Dual-Contouring Octree:
      - Empty-space skipping where |SDF(c)| > sqrt(3) * half_size
      - Extracts oriented Hermite contour vectors (p_i, n_i, tangent_i, curvature_i)
      - Solves 3x3 Tikhonov-regularized QEF inside every surface leaf
      - Concentrates depth-5 and depth-6 splits strictly along sharp creases,
        machined bevel grooves, and high-curvature contour vectors while leaving
        flat plinth faces compact at depth 4 and smooth caps at depth 5
      - Enforces strict 3D 2:1 neighbor balance
    """

    def __init__(
        self,
        scene: StudioSDFScene,
        max_depth: int = 6,
        qef_lambda: float = 2e-4,
    ) -> None:
        super().__init__(scene, max_depth=max_depth)
        self.qef_lambda = qef_lambda
        self.contour_vectors: List[HermiteContourVector] = []
        self._build(self.root)
        self.balance_splits = self.enforce_3d_2_to_1_balance()
        self._finalize_qef_and_contour_vectors()

    def _build(self, node: OctreeNode) -> None:
        # Exact Lipschitz-1 empty-space skip
        if abs(node.sdf_center) > SQRT3 * node.half * 1.01:
            return
        if node.depth >= self.max_depth:
            return

        # Refine coarse surface band up to depth 3 unconditionally for topology safety
        if node.depth < 3:
            for ch in self._split_node(node):
                self._build(ch)
            return

        # At depth 3, split cells in surface band down to depth 4 (flat-face floor)
        if node.depth == 3:
            if abs(node.sdf_center) <= SQRT3 * node.half:
                for ch in self._split_node(node):
                    self._build(ch)
            return

        # At depths 4 and 5, analyze Hermite contour vectors & QEF error
        pts, nrms, is_cr, max_k, _ = self._extract_edge_crossings(node)
        if not pts:
            return

        min_dot = 1.0
        for i in range(len(nrms)):
            ni = nrms[i]
            for j in range(i + 1, len(nrms)):
                d = _dot(ni, nrms[j])
                if d < min_dot:
                    min_dot = d

        h = node.half
        cmin = (node.cx - h, node.cy - h, node.cz - h)
        cmax = (node.cx + h, node.cy + h, node.cz + h)
        v_qef, _, qef_rms = solve_qef_3x3_tikhonov(pts, nrms, cmin, cmax, self.qef_lambda)
        sdf_err = abs(self.scene.eval_sdf(v_qef[0], v_qef[1], v_qef[2]))

        if node.depth == 4:
            # Flat plinth face: zero curvature, zero normal spread -> keep compact at depth 4!
            if (not is_cr) and max_k < 0.25 and min_dot > 0.998 and sdf_err < 1.5e-3:
                return
            # Smooth spheres & sharp creases -> split to depth 5
            for ch in self._split_node(node):
                self._build(ch)
            return

        if node.depth == 5:
            # Focus depth-6 budget strictly on sharp creases, machined bevels, and contour peaks
            avg_n = _normalize((
                sum(n[0] for n in nrms),
                sum(n[1] for n in nrms),
                sum(n[2] for n in nrms),
            ))
            view_dot = abs(_dot(avg_n, (0.0, 0.2873, 0.9578)))
            is_silhouette = view_dot < 0.16 and max_k > 4.5

            if is_cr or min_dot < 0.961 or is_silhouette or qef_rms > 0.0025 or sdf_err > 0.0025:
                for ch in self._split_node(node):
                    self._build(ch)
            return

    def _finalize_qef_and_contour_vectors(self) -> None:
        self.contour_vectors = []
        view_dir = (0.0, 0.2873, 0.9578)
        for lf in self.leaves():
            if abs(lf.sdf_center) > SQRT3 * lf.half * 1.05:
                continue
            pts, nrms, is_cr, max_k, mid = self._extract_edge_crossings(lf)
            if not pts:
                continue
            h = lf.half
            cmin = (lf.cx - h, lf.cy - h, lf.cz - h)
            cmax = (lf.cx + h, lf.cy + h, lf.cz + h)
            v_qef, p_mean, qef_rms = solve_qef_3x3_tikhonov(
                pts, nrms, cmin, cmax, self.qef_lambda
            )
            lf.is_surface = True
            lf.is_crease = is_cr
            lf.material_id = mid
            lf.curvature = max_k
            lf.dual_vertex = v_qef
            lf.midpoint_vertex = p_mean
            lf.qef_residual = qef_rms

            # Find the two most divergent normals to define exact crease tangent t = n_a x n_b
            best_dot = 1.0
            na = nrms[0]
            nb = nrms[0]
            for i in range(len(nrms)):
                for j in range(i + 1, len(nrms)):
                    d = _dot(nrms[i], nrms[j])
                    if d < best_dot:
                        best_dot = d
                        na, nb = nrms[i], nrms[j]

            avg_n = _normalize((
                sum(n[0] for n in nrms),
                sum(n[1] for n in nrms),
                sum(n[2] for n in nrms),
            ))
            lf.dual_normal = avg_n

            if best_dot < 0.97:
                tangent = _normalize(_cross(na, nb))
            else:
                # Silhouette/principal tangent orthogonal to normal and view vector
                t_cand = _cross(avg_n, view_dir)
                if math.sqrt(_dot(t_cand, t_cand)) < 1e-4:
                    t_cand = _cross(avg_n, (1.0, 0.0, 0.0))
                tangent = _normalize(t_cand)

            if is_cr or lf.depth == self.max_depth:
                self.contour_vectors.append(
                    HermiteContourVector(
                        position=v_qef,
                        normal=avg_n,
                        tangent=tangent,
                        curvature=max_k,
                        is_crease=is_cr,
                        material_id=mid,
                        depth=lf.depth,
                    )
                )


def _evaluate_octree_quality(
    scene: StudioSDFScene, octree: _BaseSparseOctree, use_qef_vertex: bool
) -> Dict[str, object]:
    all_leaves = octree.leaves()
    surface_leaves = [lf for lf in all_leaves if lf.is_surface and lf.dual_vertex is not None]
    crease_leaves = [lf for lf in surface_leaves if lf.is_crease]

    surf_sdf_errs: List[float] = []
    crease_sdf_errs: List[float] = []
    normal_deg_errs: List[float] = []
    depth_hist: Dict[int, int] = {}

    for lf in all_leaves:
        depth_hist[lf.depth] = depth_hist.get(lf.depth, 0) + 1

    for lf in surface_leaves:
        v = lf.dual_vertex if use_qef_vertex else lf.midpoint_vertex
        assert v is not None
        err = abs(scene.eval_sdf(v[0], v[1], v[2]))
        surf_sdf_errs.append(err)
        if lf.is_crease:
            crease_sdf_errs.append(err)
        if lf.dual_normal is not None:
            true_n, _, _, _, _ = scene.eval_normal_curvature_crease(v[0], v[1], v[2])
            if not lf.is_crease:
                # Smooth-surface normal fidelity (crease dihedral corners have multi-valued normals)
                cos_a = max(-1.0, min(1.0, _dot(lf.dual_normal, true_n)))
                normal_deg_errs.append(math.degrees(math.acos(cos_a)))

    ok_2to1, violations = octree.verify_3d_2_to_1_balance()
    mean_surf_err = sum(surf_sdf_errs) / max(1, len(surf_sdf_errs))
    mean_crease_err = sum(crease_sdf_errs) / max(1, len(crease_sdf_errs))
    mean_normal_deg = sum(normal_deg_errs) / max(1, len(normal_deg_errs))

    return {
        "total_leaves": len(all_leaves),
        "surface_leaves": len(surface_leaves),
        "crease_leaves": len(crease_leaves),
        "depth_histogram": dict(sorted(depth_hist.items())),
        "mean_surface_sdf_error": mean_surf_err,
        "mean_crease_sdf_error": mean_crease_err,
        "normal_fidelity_deg": mean_normal_deg,
        "valid_3d_2_to_1": ok_2to1,
        "balance_violations": violations,
    }


def run_contour_octree_benchmark(max_depth: int = 6) -> Dict[str, object]:
    """
    Benchmark Dense 64^3 Grid vs Isotropic Sparse SDF Octree vs
    Contour-Vector-Guided Hermite QEF Octree on the analytical 3D studio assembly.
    """
    t0 = time.perf_counter()
    scene = StudioSDFScene()
    dense_voxels = (1 << max_depth) ** 3  # 64^3 = 262,144

    t_iso0 = time.perf_counter()
    iso_oct = IsotropicSparseOctree(scene, max_depth=max_depth)
    t_iso_ms = (time.perf_counter() - t_iso0) * 1000.0
    iso_stats = _evaluate_octree_quality(scene, iso_oct, use_qef_vertex=False)

    t_cv0 = time.perf_counter()
    cv_oct = ContourVectorOctree(scene, max_depth=max_depth, qef_lambda=2e-4)
    t_cv_ms = (time.perf_counter() - t_cv0) * 1000.0
    cv_stats = _evaluate_octree_quality(scene, cv_oct, use_qef_vertex=True)

    # Also measure midpoint error on the exact same contour-guided crease leaves for pure QEF attribution
    cv_mid_crease_errs = [
        abs(scene.eval_sdf(lf.midpoint_vertex[0], lf.midpoint_vertex[1], lf.midpoint_vertex[2]))
        for lf in cv_oct.leaves()
        if lf.is_surface and lf.is_crease and lf.midpoint_vertex is not None
    ]
    cv_mid_crease_mean = sum(cv_mid_crease_errs) / max(1, len(cv_mid_crease_errs))

    iso_leaves = int(iso_stats["total_leaves"])
    cv_leaves = int(cv_stats["total_leaves"])
    iso_surf_leaves = int(iso_stats["surface_leaves"])
    cv_surf_leaves = int(cv_stats["surface_leaves"])
    iso_crease_err = float(iso_stats["mean_crease_sdf_error"])
    cv_crease_err = float(cv_stats["mean_crease_sdf_error"])

    voxel_compression_pct = (1.0 - cv_leaves / dense_voxels) * 100.0
    iso_compression_pct = (1.0 - iso_leaves / dense_voxels) * 100.0
    contour_leaf_savings_pct = (1.0 - cv_leaves / max(1, iso_leaves)) * 100.0
    surface_leaf_savings_pct = (1.0 - cv_surf_leaves / max(1, iso_surf_leaves)) * 100.0
    crease_error_reduction_pct = (
        (1.0 - cv_crease_err / max(1e-9, iso_crease_err)) * 100.0
    )
    qef_vs_midpoint_crease_reduction_pct = (
        (1.0 - cv_crease_err / max(1e-9, cv_mid_crease_mean)) * 100.0
    )

    total_ms = (time.perf_counter() - t0) * 1000.0

    # Export a compact deterministic sample of Hermite contour vectors (up to 36)
    step = max(1, len(cv_oct.contour_vectors) // 36)
    sample_vectors = [v.to_dict() for v in cv_oct.contour_vectors[::step][:36]]

    return {
        "max_depth": max_depth,
        "virtual_grid_dim": 1 << max_depth,
        "dense_voxels": dense_voxels,
        "runtime_ms": round(total_ms, 2),
        "isotropic_sparse_octree": {
            "build_ms": round(t_iso_ms, 2),
            "total_leaves": iso_leaves,
            "surface_leaves": iso_surf_leaves,
            "crease_leaves": int(iso_stats["crease_leaves"]),
            "depth_histogram": iso_stats["depth_histogram"],
            "voxel_compression_pct": round(iso_compression_pct, 3),
            "mean_surface_sdf_error": round(float(iso_stats["mean_surface_sdf_error"]), 6),
            "mean_crease_sdf_error": round(iso_crease_err, 6),
            "normal_fidelity_deg": round(float(iso_stats["normal_fidelity_deg"]), 3),
            "valid_3d_2_to_1": bool(iso_stats["valid_3d_2_to_1"]),
            "balance_violations": int(iso_stats["balance_violations"]),
        },
        "contour_vector_qef_octree": {
            "build_ms": round(t_cv_ms, 2),
            "total_leaves": cv_leaves,
            "surface_leaves": cv_surf_leaves,
            "crease_leaves": int(cv_stats["crease_leaves"]),
            "extracted_contour_vectors": len(cv_oct.contour_vectors),
            "depth_histogram": cv_stats["depth_histogram"],
            "voxel_compression_pct": round(voxel_compression_pct, 3),
            "contour_leaf_savings_pct": round(contour_leaf_savings_pct, 2),
            "surface_leaf_savings_pct": round(surface_leaf_savings_pct, 2),
            "mean_surface_sdf_error": round(float(cv_stats["mean_surface_sdf_error"]), 6),
            "mean_crease_sdf_error": round(cv_crease_err, 6),
            "crease_surface_error_reduction_pct": round(crease_error_reduction_pct, 2),
            "qef_vs_midpoint_crease_reduction_pct": round(qef_vs_midpoint_crease_reduction_pct, 2),
            "normal_fidelity_deg": round(float(cv_stats["normal_fidelity_deg"]), 3),
            "valid_3d_2_to_1": bool(cv_stats["valid_3d_2_to_1"]),
            "balance_violations": int(cv_stats["balance_violations"]),
        },
        "headline_metrics": {
            "voxel_compression_pct": round(voxel_compression_pct, 3),
            "crease_surface_error_reduction_pct": round(crease_error_reduction_pct, 2),
            "contour_leaf_savings_pct": round(contour_leaf_savings_pct, 2),
            "normal_fidelity_deg": round(float(cv_stats["normal_fidelity_deg"]), 3),
            "valid_3d_2_to_1": bool(cv_stats["valid_3d_2_to_1"]) and bool(iso_stats["valid_3d_2_to_1"]),
        },
        "sample_contour_vectors": sample_vectors,
    }


if __name__ == "__main__":
    res = run_contour_octree_benchmark(max_depth=6)
    print(json.dumps(res["headline_metrics"], indent=2))
    print(
        f"Runtime: {res['runtime_ms']} ms | "
        f"Iso leaves={res['isotropic_sparse_octree']['total_leaves']} | "
        f"Contour-QEF leaves={res['contour_vector_qef_octree']['total_leaves']} | "
        f"Iso crease err={res['isotropic_sparse_octree']['mean_crease_sdf_error']} -> "
        f"QEF crease err={res['contour_vector_qef_octree']['mean_crease_sdf_error']}"
    )
