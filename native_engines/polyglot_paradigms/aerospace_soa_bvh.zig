// Teleion Polyglot Paradigm Module: Zig Comptime-SIMD & Blood Algebraic Effects
// ==============================================================================
// Zig's `comptime` + explicit ArenaAllocator + `@Vector(4, f32)` shifts LLM and
// systems design cleanly into Struct-of-Arrays (SoA) 4-wide Ray Packet SIMD
// (tracing 4 coherent primary rays simultaneously in 1 NEON/AVX register!).

const std = @import("std");

pub const Vec4f = @Vector(4, f32);

pub const RayPacket4 = struct {
    ox: Vec4f, oy: Vec4f, oz: Vec4f,
    dx: Vec4f, dy: Vec4f, dz: Vec4f,
    inv_dx: Vec4f, inv_dy: Vec4f, inv_dz: Vec4f,
};

pub const AabbSoA = struct {
    min_x: f32, min_y: f32, min_z: f32,
    max_x: f32, max_y: f32, max_z: f32,
};

/// 4-Wide SIMD Slab AABB Test: evaluates 4 rays against 1 BVH node in a single
/// Apple Silicon NEON / x86 AVX vector pass (zero branch divergence!).
pub inline fn intersectAabbPacket4(box: AabbSoA, r: RayPacket4, t_max: Vec4f) @Vector(4, bool) {
    const bmin_x: Vec4f = @splat(box.min_x);
    const bmax_x: Vec4f = @splat(box.max_x);
    const bmin_y: Vec4f = @splat(box.min_y);
    const bmax_y: Vec4f = @splat(box.max_y);
    const bmin_z: Vec4f = @splat(box.min_z);
    const bmax_z: Vec4f = @splat(box.max_z);

    const tx1 = (bmin_x - r.ox) * r.inv_dx;
    const tx2 = (bmax_x - r.ox) * r.inv_dx;
    var tmin = @min(tx1, tx2);
    var tmax = @max(tx1, tx2);

    const ty1 = (bmin_y - r.oy) * r.inv_dy;
    const ty2 = (bmax_y - r.oy) * r.inv_dy;
    tmin = @max(tmin, @min(ty1, ty2));
    tmax = @min(tmax, @max(ty1, ty2));

    const tz1 = (bmin_z - r.oz) * r.inv_dz;
    const tz2 = (bmax_z - r.oz) * r.inv_dz;
    tmin = @max(tmin, @min(tz1, tz2));
    tmax = @min(tmax, @max(tz1, tz2));

    const zero: Vec4f = @splat(0.0);
    return (tmax >= @max(zero, tmin)) & (tmin < t_max);
}
