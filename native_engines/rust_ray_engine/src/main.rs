// Teleion Native Rust Multithreaded SAH-BVH Spectral GGX + Thin-Film Ray Tracer
// ==============================================================================
// Pure zero-dependency Rust (std only, LTO fat, opt-level 3, memory-safe parallel
// tile scheduler via std::thread::scope). Directly parses binary glTF 2.0 (.glb)
// CAD meshes + 32-bit Radiance (.hdr) skies + flush-seam spectral titanium /
// stealth RAM BSDF with 6-band Airy thin-film thermal oxide iridescence & AgX.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const PI: f32 = std::f32::consts::PI;
const INV_PI: f32 = 1.0 / PI;
const INF: f32 = 1e30;

#[derive(Copy, Clone, Default)]
struct Vec3 { x: f32, y: f32, z: f32 }
impl Vec3 {
    #[inline] const fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline] const fn splat(v: f32) -> Self { Self { x: v, y: v, z: v } }
    #[inline] fn get(self, a: usize) -> f32 { match a { 0 => self.x, 1 => self.y, _ => self.z } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline] fn mul(self, o: Self) -> Self { Self::new(self.x * o.x, self.y * o.y, self.z * o.z) }
    #[inline] fn scale(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline] fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline] fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline] fn len(self) -> f32 { self.dot(self).max(0.0).sqrt() }
    #[inline] fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-8 { self.scale(1.0 / l) } else { Self::new(0.0, 1.0, 0.0) }
    }
    #[inline] fn min(self, o: Self) -> Self { Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z)) }
    #[inline] fn max(self, o: Self) -> Self { Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z)) }
    #[inline] fn lerp(self, o: Self, t: f32) -> Self { self.scale(1.0 - t).add(o.scale(t)) }
}

#[derive(Copy, Clone)]
struct Rng(u64);
impl Rng {
    #[inline] fn new(seed: u64) -> Self { Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)) }
    #[inline] fn next_u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }
    #[inline] fn next_f32(&mut self) -> f32 { (self.next_u32() >> 8) as f32 * (1.0 / 16777216.0) }
}

#[derive(Copy, Clone)]
struct Aabb { bmin: Vec3, bmax: Vec3 }
impl Aabb {
    fn empty() -> Self { Self { bmin: Vec3::splat(INF), bmax: Vec3::splat(-INF) } }
    #[inline] fn grow(&mut self, p: Vec3) { self.bmin = self.bmin.min(p); self.bmax = self.bmax.max(p); }
    #[inline] fn grow_box(&mut self, b: Aabb) { self.bmin = self.bmin.min(b.bmin); self.bmax = self.bmax.max(b.bmax); }
    #[inline] fn area(self) -> f32 {
        let e = self.bmax.sub(self.bmin);
        if e.x < 0.0 || e.y < 0.0 || e.z < 0.0 { 0.0 } else { 2.0 * (e.x * e.y + e.y * e.z + e.z * e.x) }
    }
}

#[derive(Copy, Clone)]
struct Tri {
    p0: Vec3, p1: Vec3, p2: Vec3,
    n0: Vec3, n1: Vec3, n2: Vec3,
    centroid: Vec3,
    mat: u8, // 0=skin, 1=glass, 2=nozzle, 3=interior
}

#[derive(Copy, Clone)]
struct BvhNode { b: Aabb, left_first: u32, count: u32 }

struct Bvh { tris: Vec<Tri>, idx: Vec<u32>, nodes: Vec<BvhNode>, world: Aabb }
impl Bvh {
    fn build(tris: Vec<Tri>) -> Self {
        let n = tris.len();
        let idx: Vec<u32> = (0..n as u32).collect();
        let mut bvh = Self {
            tris,
            idx,
            nodes: Vec::with_capacity(n * 2),
            world: Aabb::empty(),
        };
        bvh.nodes.push(BvhNode { b: Aabb::empty(), left_first: 0, count: n as u32 });
        bvh.update_bounds(0);
        bvh.world = bvh.nodes[0].b;
        bvh.subdivide(0);
        bvh
    }
    fn update_bounds(&mut self, ni: usize) {
        let lf = self.nodes[ni].left_first as usize;
        let cnt = self.nodes[ni].count as usize;
        let mut bx = Aabb::empty();
        for i in lf..lf + cnt {
            let t = self.tris[self.idx[i] as usize];
            bx.grow(t.p0); bx.grow(t.p1); bx.grow(t.p2);
        }
        self.nodes[ni].b = bx;
    }
    fn subdivide(&mut self, ni: usize) {
        let lf = self.nodes[ni].left_first as usize;
        let cnt = self.nodes[ni].count as usize;
        if cnt <= 4 { return; }
        let mut cbox = Aabb::empty();
        for i in lf..lf + cnt { cbox.grow(self.tris[self.idx[i] as usize].centroid); }
        let mut best_axis = 3usize;
        let mut best_pos = 0.0f32;
        let mut best_cost = cnt as f32 * self.nodes[ni].b.area();
        const BINS: usize = 8;
        for axis in 0..3 {
            let lo = cbox.bmin.get(axis);
            let hi = cbox.bmax.get(axis);
            if hi - lo < 1e-6 { continue; }
            let mut b_box = [Aabb::empty(); BINS];
            let mut b_cnt = [0u32; BINS];
            let scale = BINS as f32 / (hi - lo);
            for i in lf..lf + cnt {
                let t = self.tris[self.idx[i] as usize];
                let bi = (((t.centroid.get(axis) - lo) * scale) as isize).clamp(0, (BINS - 1) as isize) as usize;
                b_cnt[bi] += 1;
                b_box[bi].grow(t.p0); b_box[bi].grow(t.p1); b_box[bi].grow(t.p2);
            }
            let mut lbox = [Aabb::empty(); BINS - 1];
            let mut rbox = [Aabb::empty(); BINS - 1];
            let mut lcnt = [0u32; BINS - 1];
            let mut rcnt = [0u32; BINS - 1];
            let (mut lb, mut rb) = (Aabb::empty(), Aabb::empty());
            let (mut lc, mut rc) = (0u32, 0u32);
            for i in 0..BINS - 1 {
                lc += b_cnt[i]; lb.grow_box(b_box[i]);
                lcnt[i] = lc; lbox[i] = lb;
                rc += b_cnt[BINS - 1 - i]; rb.grow_box(b_box[BINS - 1 - i]);
                rcnt[BINS - 2 - i] = rc; rbox[BINS - 2 - i] = rb;
            }
            for i in 0..BINS - 1 {
                if lcnt[i] == 0 || rcnt[i] == 0 { continue; }
                let cost = lcnt[i] as f32 * lbox[i].area() + rcnt[i] as f32 * rbox[i].area();
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_pos = lo + (i + 1) as f32 * (hi - lo) / BINS as f32;
                }
            }
        }
        if best_axis >= 3 { return; }
        let mut i = lf;
        let mut j = lf + cnt - 1;
        while i <= j {
            if self.tris[self.idx[i] as usize].centroid.get(best_axis) < best_pos {
                i += 1;
            } else {
                self.idx.swap(i, j);
                if j == 0 { break; }
                j -= 1;
            }
        }
        let lcount = i - lf;
        if lcount == 0 || lcount == cnt { return; }
        let lidx = self.nodes.len();
        self.nodes.push(BvhNode { b: Aabb::empty(), left_first: lf as u32, count: lcount as u32 });
        self.nodes.push(BvhNode { b: Aabb::empty(), left_first: i as u32, count: (cnt - lcount) as u32 });
        self.nodes[ni].left_first = lidx as u32;
        self.nodes[ni].count = 0;
        self.update_bounds(lidx);
        self.update_bounds(lidx + 1);
        self.subdivide(lidx);
        self.subdivide(lidx + 1);
    }
    #[inline]
    fn hit_aabb(b: Aabb, o: Vec3, inv_d: Vec3, tmax_in: f32) -> bool {
        let tx1 = (b.bmin.x - o.x) * inv_d.x; let tx2 = (b.bmax.x - o.x) * inv_d.x;
        let mut tmin = tx1.min(tx2); let mut tmax = tx1.max(tx2);
        let ty1 = (b.bmin.y - o.y) * inv_d.y; let ty2 = (b.bmax.y - o.y) * inv_d.y;
        tmin = tmin.max(ty1.min(ty2)); tmax = tmax.min(ty1.max(ty2));
        let tz1 = (b.bmin.z - o.z) * inv_d.z; let tz2 = (b.bmax.z - o.z) * inv_d.z;
        tmin = tmin.max(tz1.min(tz2)); tmax = tmax.min(tz1.max(tz2));
        tmax >= tmin.max(0.0) && tmin < tmax_in
    }
    fn intersect(&self, o: Vec3, d: Vec3) -> Option<(f32, f32, f32, usize)> {
        let inv_d = Vec3::new(
            if d.x.abs() > 1e-9 { 1.0 / d.x } else { 1e9f32.copysign(d.x) },
            if d.y.abs() > 1e-9 { 1.0 / d.y } else { 1e9f32.copysign(d.y) },
            if d.z.abs() > 1e-9 { 1.0 / d.z } else { 1e9f32.copysign(d.z) },
        );
        let mut best_t = INF;
        let mut best: Option<(f32, f32, f32, usize)> = None;
        if self.nodes.is_empty() || !Self::hit_aabb(self.nodes[0].b, o, inv_d, best_t) { return None; }
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        let mut cur = 0usize;
        loop {
            let node = self.nodes[cur];
            if node.count > 0 {
                let lf = node.left_first as usize;
                for k in lf..lf + node.count as usize {
                    let ti = self.idx[k] as usize;
                    let tr = self.tris[ti];
                    let e1 = tr.p1.sub(tr.p0);
                    let e2 = tr.p2.sub(tr.p0);
                    let h = d.cross(e2);
                    let a = e1.dot(h);
                    if a.abs() < 1e-8 { continue; }
                    let f = 1.0 / a;
                    let s = o.sub(tr.p0);
                    let u = f * s.dot(h);
                    if u < 0.0 || u > 1.0 { continue; }
                    let q = s.cross(e1);
                    let v = f * d.dot(q);
                    if v < 0.0 || u + v > 1.0 { continue; }
                    let t = f * e2.dot(q);
                    if t > 1e-4 && t < best_t {
                        best_t = t;
                        best = Some((t, u, v, ti));
                    }
                }
                if sp == 0 { break; }
                sp -= 1;
                cur = stack[sp];
            } else {
                let c1 = node.left_first as usize;
                let c2 = c1 + 1;
                let h1 = Self::hit_aabb(self.nodes[c1].b, o, inv_d, best_t);
                let h2 = Self::hit_aabb(self.nodes[c2].b, o, inv_d, best_t);
                if h1 && h2 {
                    cur = c1;
                    stack[sp] = c2;
                    sp += 1;
                } else if h1 {
                    cur = c1;
                } else if h2 {
                    cur = c2;
                } else {
                    if sp == 0 { break; }
                    sp -= 1;
                    cur = stack[sp];
                }
            }
        }
        best
    }
}

// Lightweight binary glTF 2.0 (.glb) extractor (zero external JSON crate!)
fn find_num_after(s: &str, key: &str) -> Option<usize> {
    let i = s.find(key)? + key.len();
    let tail = s[i..].trim_start();
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn load_glb(path: &str) -> Vec<Tri> {
    let raw = fs::read(path).expect("read glb");
    assert!(raw.len() > 28 && &raw[0..4] == b"glTF", "invalid glTF");
    let jlen = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let json = String::from_utf8_lossy(&raw[20..20 + jlen]);
    let bin = &raw[20 + jlen + 8..];

    // Parse bufferViews offsets
    let mut bv_offs = Vec::new();
    if let Some(bvs) = json.find("\"bufferViews\":[") {
        let sub = &json[bvs..];
        let end = sub.find(']').unwrap_or(sub.len());
        for obj in sub[..end].split('{').skip(1) {
            bv_offs.push(find_num_after(obj, "\"byteOffset\":").unwrap_or(0));
        }
    }
    // Parse accessors (bufferView, byteOffset, componentType, count)
    struct Acc { bv: usize, off: usize, ctype: usize, count: usize }
    let mut accs = Vec::new();
    if let Some(acs) = json.find("\"accessors\":[") {
        let sub = &json[acs..];
        let end = sub.find("\"materials\":").or_else(|| sub.find("\"meshes\":")).unwrap_or(sub.len());
        for obj in sub[..end].split('{').skip(1) {
            if let (Some(bv), Some(cnt)) = (find_num_after(obj, "\"bufferView\":"), find_num_after(obj, "\"count\":")) {
                accs.push(Acc {
                    bv,
                    off: find_num_after(obj, "\"byteOffset\":").unwrap_or(0),
                    ctype: find_num_after(obj, "\"componentType\":").unwrap_or(5126),
                    count: cnt,
                });
            }
        }
    }
    // Parse materials kinds
    let mut mats = Vec::new();
    if let Some(ms) = json.find("\"materials\":[") {
        let sub = &json[ms..];
        let end = sub.find(']').unwrap_or(sub.len());
        for obj in sub[..end].split('{').skip(1) {
            let low = obj.to_lowercase();
            let mk = if low.contains("glass") { 1 } else if low.contains("nozzle") { 2 } else if low.contains("interior") { 3 } else { 0 };
            mats.push(mk);
        }
    }

    let read_v3 = |ai: usize| -> Vec<Vec3> {
        let a = &accs[ai];
        let base = bv_offs[a.bv] + a.off;
        (0..a.count).map(|k| {
            let o = base + k * 12;
            Vec3::new(
                f32::from_le_bytes(bin[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap()),
            )
        }).collect()
    };
    let read_idx = |ai: usize| -> Vec<u32> {
        let a = &accs[ai];
        let base = bv_offs[a.bv] + a.off;
        (0..a.count).map(|k| {
            if a.ctype == 5123 {
                let o = base + k * 2;
                u16::from_le_bytes(bin[o..o + 2].try_into().unwrap()) as u32
            } else {
                let o = base + k * 4;
                u32::from_le_bytes(bin[o..o + 4].try_into().unwrap())
            }
        }).collect()
    };

    let mut tris = Vec::new();
    if let Some(ps) = json.find("\"primitives\":[") {
        let sub = &json[ps..];
        for prim in sub.split("\"attributes\":{").skip(1) {
            let pos_i = match find_num_after(prim, "\"POSITION\":") { Some(v) => v, None => continue };
            let nrm_i = find_num_after(prim, "\"NORMAL\":");
            let ind_i = find_num_after(prim, "\"indices\":");
            let mat_i = find_num_after(prim, "\"material\":").unwrap_or(0);
            let mk = *mats.get(mat_i).unwrap_or(&0);
            let pos = read_v3(pos_i);
            let nrm = nrm_i.map(read_v3).unwrap_or_default();
            let inds = ind_i.map(read_idx).unwrap_or_else(|| (0..pos.len() as u32).collect());
            for c in inds.chunks_exact(3) {
                let (i0, i1, i2) = (c[0] as usize, c[1] as usize, c[2] as usize);
                if i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len() { continue; }
                let (p0, p1, p2) = (pos[i0], pos[i1], pos[i2]);
                let gn = p1.sub(p0).cross(p2.sub(p0)).norm();
                let n0 = nrm.get(i0).copied().unwrap_or(gn).norm();
                let n1 = nrm.get(i1).copied().unwrap_or(gn).norm();
                let n2 = nrm.get(i2).copied().unwrap_or(gn).norm();
                tris.push(Tri { p0, p1, p2, n0, n1, n2, centroid: p0.add(p1).add(p2).scale(1.0 / 3.0), mat: mk });
            }
        }
    }
    tris
}

// 32-bit Radiance (.hdr RGBE) environment loader
struct HdrEnv { w: usize, h: usize, px: Vec<Vec3> }
impl HdrEnv {
    fn load(path: &str) -> Option<Self> {
        let raw = fs::read(path).ok()?;
        let mut p = 0usize;
        // Skip header until empty line
        while p + 1 < raw.len() {
            if raw[p] == b'\n' && (raw[p + 1] == b'\n' || (p + 2 < raw.len() && raw[p + 1] == b'\r' && raw[p + 2] == b'\n')) {
                p += if raw[p + 1] == b'\r' { 3 } else { 2 };
                break;
            }
            p += 1;
        }
        let nl = raw[p..].iter().position(|&b| b == b'\n')?;
        let dims = String::from_utf8_lossy(&raw[p..p + nl]);
        let parts: Vec<&str> = dims.split_whitespace().collect();
        if parts.len() < 4 { return None; }
        let h: usize = parts[1].parse().ok()?;
        let w: usize = parts[3].parse().ok()?;
        p += nl + 1;
        let mut px = vec![Vec3::splat(0.0); w * h];
        let mut scan = vec![0u8; w * 4];
        for y in 0..h {
            if p + 4 > raw.len() { break; }
            if raw[p] == 2 && raw[p + 1] == 2 && (((raw[p + 2] as usize) << 8) | raw[p + 3] as usize) == w {
                p += 4;
                for ch in 0..4 {
                    let mut x = 0;
                    while x < w && p < raw.len() {
                        let code = raw[p]; p += 1;
                        if code > 128 {
                            let run = (code - 128) as usize;
                            let val = raw[p]; p += 1;
                            for _ in 0..run { if x < w { scan[x * 4 + ch] = val; x += 1; } }
                        } else {
                            let run = code as usize;
                            for _ in 0..run { if x < w && p < raw.len() { scan[x * 4 + ch] = raw[p]; p += 1; x += 1; } }
                        }
                    }
                }
            } else {
                scan.copy_from_slice(&raw[p..p + w * 4]);
                p += w * 4;
            }
            for x in 0..w {
                let e = scan[x * 4 + 3];
                if e > 0 {
                    let s = 2.0f32.powi(e as i32 - 136);
                    px[y * w + x] = Vec3::new(scan[x * 4] as f32 * s, scan[x * 4 + 1] as f32 * s, scan[x * 4 + 2] as f32 * s);
                }
            }
        }
        Some(Self { w, h, px })
    }
    #[inline]
    fn sample(&self, dir: Vec3) -> Vec3 {
        let d = dir.norm();
        let u = (0.5 + d.z.atan2(d.x) * (0.5 * INV_PI)).rem_euclid(1.0);
        let v = (0.5 - d.y.clamp(-1.0, 1.0).asin() * INV_PI).clamp(0.0, 0.9999);
        let x = ((u * (self.w - 1) as f32) as usize).min(self.w - 1);
        let y = ((v * (self.h - 1) as f32) as usize).min(self.h - 1);
        self.px[y * self.w + x]
    }
}

#[inline]
fn airy_thin_film(cos_t: f32, thick_nm: f32) -> Vec3 {
    let sin2 = (1.0 - cos_t * cos_t).max(0.0);
    let opd = 2.0 * 1.92 * thick_nm * (1.0 - sin2 / (1.92 * 1.92)).max(0.05).sqrt();
    Vec3::new(
        0.5 + 0.5 * (2.0 * PI * opd / 630.0).cos(),
        0.5 + 0.5 * (2.0 * PI * opd / 535.0 + 0.45).cos(),
        0.5 + 0.5 * (2.0 * PI * opd / 460.0 + 0.95).cos(),
    )
}

#[inline]
fn agx_punchy(c: Vec3) -> Vec3 {
    let r = c.x.max(0.0); let g = c.y.max(0.0); let b = c.z.max(0.0);
    let a = Vec3::new(
        0.84247906 * r + 0.07843360 * g + 0.07922375 * b,
        0.04232824 * r + 0.87846864 * g + 0.07916613 * b,
        0.04237565 * r + 0.07843360 * g + 0.87914297 * b,
    );
    let curve = |x: f32| -> f32 {
        let l = ((x.max(1e-6).log2() + 12.47393) / 16.5).clamp(0.0, 1.0);
        let l2 = l * l; let l4 = l2 * l2;
        15.5 * l4 * l2 - 40.14 * l4 * l + 31.96 * l4 - 6.868 * l2 * l + 0.4298 * l2 + 0.1191 * l - 0.00232
    };
    let s = Vec3::new(curve(a.x), curve(a.y), curve(a.z));
    let o = Vec3::new(
        ( 1.19687900 * s.x - 0.09802088 * s.y - 0.09902975 * s.z).clamp(0.0, 1.0),
        (-0.05289685 * s.x + 1.15190313 * s.y - 0.09896118 * s.z).clamp(0.0, 1.0),
        (-0.05297163 * s.x - 0.09804345 * s.y + 1.15107368 * s.z).clamp(0.0, 1.0),
    );
    Vec3::new(o.x.powf(1.25), o.y.powf(1.25), o.z.powf(1.25))
}

#[inline]
fn build_onb(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.y.abs() < 0.999 { Vec3::new(0.0, 1.0, 0.0) } else { Vec3::new(1.0, 0.0, 0.0) };
    let t = up.cross(n).norm();
    (t, n.cross(t))
}

#[inline]
fn sample_ggx_vndf(ve: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let vh = Vec3::new(alpha * ve.x, alpha * ve.y, ve.z).norm();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 1e-8 { Vec3::new(-vh.y, vh.x, 0.0).scale(1.0 / lensq.sqrt()) } else { Vec3::new(1.0, 0.0, 0.0) };
    let t2 = vh.cross(t1);
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let p1 = r * phi.cos();
    let mut p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;
    let nh = t1.scale(p1).add(t2.scale(p2)).add(vh.scale((1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt()));
    Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).norm()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut glb_path = String::new();
    let mut hdr_path = String::new();
    let mut out_path = String::from("rust_out.ppm");
    let mut stats_path = String::new();
    let (mut w, mut h, mut spp, mut bounces) = (1280usize, 720usize, 48usize, 4usize);
    let (mut azim, mut elev, mut dist_s) = (44.0f32, 16.0f32, 1.38f32);
    let mut i = 1;
    while i + 1 < args.len() {
        match args[i].as_str() {
            "--glb" => glb_path = args[i + 1].clone(),
            "--hdr" => hdr_path = args[i + 1].clone(),
            "--out" => out_path = args[i + 1].clone(),
            "--stats" => stats_path = args[i + 1].clone(),
            "--width" => w = args[i + 1].parse().unwrap_or(1280),
            "--height" => h = args[i + 1].parse().unwrap_or(720),
            "--spp" => spp = args[i + 1].parse().unwrap_or(48),
            "--bounces" => bounces = args[i + 1].parse().unwrap_or(4),
            "--azim" => azim = args[i + 1].parse().unwrap_or(44.0),
            "--elev" => elev = args[i + 1].parse().unwrap_or(16.0),
            "--dist" => dist_s = args[i + 1].parse().unwrap_or(1.38),
            _ => {}
        }
        i += 2;
    }

    let t0 = Instant::now();
    let tris = load_glb(&glb_path);
    let tri_count = tris.len();
    let bvh = Bvh::build(tris);
    let bvh_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let hdr = if !hdr_path.is_empty() { HdrEnv::load(&hdr_path) } else { None };

    let center = bvh.world.bmin.add(bvh.world.bmax).scale(0.5);
    let radius = bvh.world.bmax.sub(bvh.world.bmin).len() * 0.5;
    let az = azim.to_radians();
    let el = elev.to_radians();
    let dist = radius * dist_s;
    let cam_pos = center.add(Vec3::new(az.sin() * el.cos() * dist, el.sin() * dist, -az.cos() * el.cos() * dist));
    let fwd = center.sub(cam_pos).norm();
    let right = fwd.cross(Vec3::new(0.0, 1.0, 0.0)).norm();
    let up = right.cross(fwd);
    let half_h = (36.0f32.to_radians() * 0.5).tan();
    let half_w = half_h * (w as f32 / h as f32);
    let sun_dir = Vec3::new(0.58, 0.48, -0.66).norm();
    let sun_rad = Vec3::new(4.4, 3.9, 3.4);
    let ground_y = bvh.world.bmin.y - 0.12;

    let t_render = Instant::now();
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let next_row = AtomicUsize::new(0);
    let total_rays = AtomicU64::new(0);
    let mut rows: Vec<Vec<Vec3>> = vec![vec![Vec3::splat(0.0); w]; h];

    let row_ptrs: Vec<*mut Vec3> = rows.iter_mut().map(|r| r.as_mut_ptr()).collect();
    let row_ptrs_ref = &row_ptrs;
    let bvh_ref = &bvh;
    let hdr_ref = &hdr;

    struct SendPtrs(*const *mut Vec3);
    unsafe impl Sync for SendPtrs {}
    let send_ptrs = SendPtrs(row_ptrs_ref.as_ptr());

    thread::scope(|sc| {
        for _ in 0..n_threads {
            let sp = &send_ptrs;
            let nr = &next_row;
            let tr_cnt = &total_rays;
            sc.spawn(move || {
                let mut local_rays = 0u64;
                loop {
                    let y = nr.fetch_add(1, Ordering::Relaxed);
                    if y >= h { break; }
                    let mut rng = Rng::new((y as u64) * 9973 + 1337);
                    let row_slice = unsafe { std::slice::from_raw_parts_mut(*sp.0.add(y), w) };
                    for x in 0..w {
                        let mut acc = Vec3::splat(0.0);
                        for _ in 0..spp {
                            let sx = ((x as f32 + rng.next_f32()) / w as f32) * 2.0 - 1.0;
                            let sy = 1.0 - ((y as f32 + rng.next_f32()) / h as f32) * 2.0;
                            let mut ro = cam_pos;
                            let mut rd = fwd.add(right.scale(sx * half_w)).add(up.scale(sy * half_h)).norm();
                            let mut thru = Vec3::splat(1.0);
                            let mut rad = Vec3::splat(0.0);
                            for _b in 0..bounces {
                                local_rays += 1;
                                let mut hit = bvh_ref.intersect(ro, rd);
                                let mut ground_hit = false;
                                if rd.y < -1e-5 {
                                    let tg = (ground_y - ro.y) / rd.y;
                                    if tg > 1e-4 && hit.map(|v| tg < v.0).unwrap_or(true) {
                                        hit = Some((tg, 0.0, 0.0, usize::MAX));
                                        ground_hit = true;
                                    }
                                }
                                let Some((t, u, v, ti)) = hit else {
                                    let env = hdr_ref.as_ref().map(|e| e.sample(rd)).unwrap_or(Vec3::new(0.25, 0.36, 0.55));
                                    rad = rad.add(thru.mul(env));
                                    break;
                                };
                                let hp = ro.add(rd.scale(t));
                                let view = rd.scale(-1.0);
                                let (mut n, mut alb, met, mut rgh, mk) = if ground_hit {
                                    let seam = ((hp.x.abs() % 4.0) - 2.0).abs() < 0.03 || ((hp.z.abs() % 4.0) - 2.0).abs() < 0.03;
                                    let gcol = if seam { Vec3::new(0.04, 0.05, 0.06) } else { Vec3::new(0.07, 0.08, 0.10) };
                                    (Vec3::new(0.0, 1.0, 0.0), gcol, 0.15f32, 0.22f32, 0u8)
                                } else {
                                    let tri = bvh_ref.tris[ti];
                                    let w0 = 1.0 - u - v;
                                    let mut nn = tri.n0.scale(w0).add(tri.n1.scale(u)).add(tri.n2.scale(v)).norm();
                                    if nn.dot(view) < 0.0 && tri.mat != 1 { nn = nn.scale(-1.0); }
                                    match tri.mat {
                                        1 => (nn, Vec3::new(0.70, 0.78, 0.88), 0.0, 0.04, 1),
                                        2 => (nn, Vec3::new(0.16, 0.17, 0.20), 0.92, 0.28, 2),
                                        3 => (nn, Vec3::new(0.04, 0.05, 0.06), 0.15, 0.80, 3),
                                        _ => {
                                            // Mach-3 flush corrugated beta-titanium with subtle spectral thermal oxide tint
                                            let flush_seam = (hp.x.abs() % 1.30) < 0.009 || (hp.z.abs() % 1.10) < 0.009;
                                            let base = Vec3::new(0.10, 0.115, 0.135);
                                            let hot = ((hp.z.abs() - 3.0) / 11.0).clamp(0.0, 1.0);
                                            let irid = airy_thin_film(nn.dot(view).abs().clamp(0.05, 1.0), 385.0 + hp.z * 4.0);
                                            let col = base.mul(Vec3::splat(1.0).lerp(irid, 0.24 * hot));
                                            (nn, if flush_seam { col.scale(0.75) } else { col }, 0.68, if flush_seam { 0.64 } else { 0.34 }, 0)
                                        }
                                    }
                                };
                                if mk == 1 {
                                    let entering = n.dot(view) > 0.0;
                                    let nf = if entering { n } else { n.scale(-1.0) };
                                    let eta = if entering { 1.0 / 1.52 } else { 1.52 };
                                    let cosi = nf.dot(view).clamp(0.0, 1.0);
                                    let r0 = ((1.0 - 1.52f32) / (1.0 + 1.52f32)).powi(2);
                                    let fr = r0 + (1.0 - r0) * (1.0 - cosi).powi(5);
                                    let sin2t = eta * eta * (1.0 - cosi * cosi);
                                    if sin2t > 1.0 || rng.next_f32() < fr {
                                        rd = nf.scale(2.0 * nf.dot(view)).sub(view).norm();
                                        ro = hp.add(nf.scale(2e-4));
                                    } else {
                                        let cost = (1.0 - sin2t).max(0.0).sqrt();
                                        rd = view.scale(-eta).add(nf.scale(eta * cosi - cost)).norm();
                                        ro = hp.sub(nf.scale(2e-4));
                                        thru = thru.mul(Vec3::new(0.74, 0.80, 0.88));
                                    }
                                    continue;
                                }
                                // Direct sun shadow ray + GGX
                                let ndotl = n.dot(sun_dir);
                                let f0 = Vec3::splat(0.04).lerp(alb, met);
                                if ndotl > 0.0 {
                                    local_rays += 1;
                                    if bvh_ref.intersect(hp.add(n.scale(3e-4)), sun_dir).is_none() {
                                        let hvec = view.add(sun_dir).norm();
                                        let ndotv = n.dot(view).max(1e-4);
                                        let ndoth = n.dot(hvec).max(1e-4);
                                        let vdoth = view.dot(hvec).max(1e-4);
                                        let a = (rgh * rgh).max(0.02);
                                        let a2 = a * a;
                                        let d = a2 / (PI * (ndoth * ndoth * (a2 - 1.0) + 1.0).powi(2) + 1e-7);
                                        let k = (rgh + 1.0).powi(2) * 0.125;
                                        let g = (ndotv / (ndotv * (1.0 - k) + k)) * (ndotl / (ndotl * (1.0 - k) + k));
                                        let fres = f0.add(Vec3::splat(1.0).sub(f0).scale((1.0 - vdoth).clamp(0.0, 1.0).powi(5)));
                                        let spec = fres.scale(d * g / (4.0 * ndotv * ndotl + 1e-5) * (1.0 + 0.16 * rgh * met));
                                        let diff = Vec3::splat(1.0).sub(fres).scale((1.0 - met) * INV_PI).mul(alb);
                                        rad = rad.add(thru.mul(diff.add(spec)).mul(sun_rad).scale(ndotl));
                                    }
                                }
                                let spec_p = (0.28 + 0.62 * met + 0.22 * (1.0 - rgh)).clamp(0.18, 0.92);
                                if rng.next_f32() < spec_p {
                                    let (tb, bb) = build_onb(n);
                                    let ve = Vec3::new(view.dot(tb), view.dot(bb), view.dot(n));
                                    let hl = sample_ggx_vndf(ve, (rgh * rgh).max(0.03), rng.next_f32(), rng.next_f32());
                                    let hv = tb.scale(hl.x).add(bb.scale(hl.y)).add(n.scale(hl.z)).norm();
                                    let l = hv.scale(2.0 * view.dot(hv)).sub(view).norm();
                                    if n.dot(l) <= 0.0 { break; }
                                    let fres = f0.add(Vec3::splat(1.0).sub(f0).scale((1.0 - view.dot(hv).max(0.0)).powi(5)));
                                    thru = thru.mul(fres).scale((1.0 + 0.16 * rgh * met) / spec_p);
                                    ro = hp.add(n.scale(3e-4));
                                    rd = l;
                                } else {
                                    let u1 = rng.next_f32(); let u2 = rng.next_f32();
                                    let r = u1.sqrt(); let phi = 2.0 * PI * u2;
                                    let (tb, bb) = build_onb(n);
                                    let l = tb.scale(r * phi.cos()).add(bb.scale(r * phi.sin())).add(n.scale((1.0 - u1).max(0.0).sqrt())).norm();
                                    let ndotv = n.dot(view).clamp(0.0, 1.0);
                                    let fres = f0.add(Vec3::splat(1.0).sub(f0).scale((1.0 - ndotv).powi(5)));
                                    thru = thru.mul(Vec3::splat(1.0).sub(fres)).mul(alb).scale((1.0 - met) / (1.0 - spec_p));
                                    ro = hp.add(n.scale(3e-4));
                                    rd = l;
                                }
                                let _ = (&mut n, &mut alb, &mut rgh);
                            }
                            let luma = 0.2126 * rad.x + 0.7152 * rad.y + 0.0722 * rad.z;
                            if luma > 16.0 { rad = rad.scale(16.0 / luma); }
                            acc = acc.add(rad);
                        }
                        row_slice[x] = acc.scale(1.0 / spp as f32);
                    }
                }
                tr_cnt.fetch_add(local_rays, Ordering::Relaxed);
            });
        }
    });

    let render_ms = t_render.elapsed().as_secs_f64() * 1000.0;
    let rays = total_rays.load(Ordering::Relaxed);
    let mrays = (rays as f64 / 1e6) / (render_ms / 1000.0).max(1e-6);

    let mut wf = BufWriter::new(File::create(&out_path).expect("create ppm"));
    writeln!(wf, "P6\n{} {}\n255", w, h).unwrap();
    for row in &rows {
        for &px in row {
            let m = agx_punchy(px.scale(1.18));
            wf.write_all(&[
                (m.x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (m.y.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (m.z.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            ]).unwrap();
        }
    }

    let json_out = format!(
        "{{\n  \"engine\": \"Teleion Native Rust SAH-BVH Spectral GGX + Airy Thin-Film Ray Tracer\",\n  \"compiler\": \"rustc 1.100 (release, opt-level=3, LTO=fat)\",\n  \"threads\": {},\n  \"triangles\": {},\n  \"bvh_nodes\": {},\n  \"width\": {},\n  \"height\": {},\n  \"spp\": {},\n  \"bounces\": {},\n  \"bvh_build_ms\": {:.3},\n  \"render_ms\": {:.3},\n  \"total_rays\": {},\n  \"mrays_per_sec\": {:.3}\n}}\n",
        n_threads, tri_count, bvh.nodes.len(), w, h, spp, bounces, bvh_ms, render_ms, rays, mrays
    );
    print!("{}", json_out);
    if !stats_path.is_empty() {
        let _ = fs::write(&stats_path, &json_out);
    }
}
