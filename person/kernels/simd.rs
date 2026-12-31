// Vector helpers and the two elementary functions shared by the kernels.
use core::arch::wasm32::*;

#[inline(always)]
pub unsafe fn ld(p: *const f32) -> v128 { v128_load(p as *const v128) }
#[inline(always)]
pub unsafe fn st(p: *mut f32, v: v128) { v128_store(p as *mut v128, v) }
#[inline(always)]
pub fn splat(x: f32) -> v128 { f32x4_splat(x) }
// V8 rebuilds a literal vector with three instructions at every use. Hide
// the values used in inner loops, so that they stay in registers or memory.
#[inline(always)]
pub fn keep<const N: usize>(x: [f32; N]) -> [v128; N] { core::hint::black_box(x).map(splat) }
#[inline(always)]
pub fn add(a: v128, b: v128) -> v128 { f32x4_add(a, b) }
#[inline(always)]
pub fn sub(a: v128, b: v128) -> v128 { f32x4_sub(a, b) }
#[inline(always)]
pub fn mul(a: v128, b: v128) -> v128 { f32x4_mul(a, b) }

// atan2(y,x)*8/pi, continuous at the borders of the eight sectors.
// The minimax polynomial stays below 1e-6 of a sector.
pub const ANGLE: [f32; 11] = [0.018_717_092, -0.090_059_52, 0.208_422_4, -0.340_427_96, 0.505_427_2, -0.848_552_5, 2.546_474_2, 4., 8., -0., 1e-20];
#[inline(always)]
pub fn sector(y: v128, x: v128, k: &[v128; 11]) -> v128 {
    let (ax, ay) = (v128_andnot(x, k[9]), v128_andnot(y, k[9]));
    let q = f32x4_div(f32x4_pmin(ax, ay), f32x4_pmax(k[10], f32x4_pmax(ax, ay)));
    // Pair the terms: a plain Horner chain waits on every step.
    let z = mul(q, q);
    let z2 = mul(z, z);
    let a = add(mul(k[0], z), k[1]);
    let b = add(mul(k[2], z), k[3]);
    let c = add(mul(k[4], z), k[5]);
    let mut r = mul(add(mul(add(mul(add(mul(a, z2), b), z2), c), z), k[6]), q);
    r = v128_bitselect(sub(k[7], r), r, f32x4_gt(ay, ax));
    r = v128_bitselect(sub(k[8], r), r, i32x4_shr(x, 31));
    v128_or(r, v128_and(y, k[9]))
}

// Byte shuffles that place a pair of votes in bins k and k+1 of eight.
pub const PLACE: [[u8; 32]; 8] = {
    let mut t = [[255u8; 32]; 8];
    let mut k = 0;
    while k < 8 {
        let mut b = 0;
        while b < 4 {
            t[k][4 * k + b] = b as u8;
            t[k][4 * ((k + 1) % 8) + b] = 4 + b as u8;
            b += 1;
        }
        k += 1;
    }
    t
};

/// Add one row of vote pairs to the histograms of cells+1 neighbours.
/// bins holds byte offsets into PLACE.
#[inline(always)]
pub unsafe fn gather(pairs: *const f32, bins: *const u32, cells: usize, sum: *mut f32) {
    // Subcell o gives (5-o)/5 to its own cell and o/5 to the next. Sums of
    // running sums produce both weights without multiplications.
    let place = PLACE.as_ptr() as *const u8;
    let fifth = splat(0.2);
    let (mut l0, mut l1) = (splat(0.), splat(0.));
    for c in 0..cells {
        let (mut t0, mut t1, mut s0, mut s1) = (splat(0.), splat(0.), splat(0.), splat(0.));
        for o in 0..5 {
            let i = 5 * c + o;
            let v = v128_load64_zero(pairs.add(2 * i) as *const u64);
            let k = place.add(*bins.add(i) as usize) as *const v128;
            t0 = add(t0, i8x16_swizzle(v, v128_load(k)));
            t1 = add(t1, i8x16_swizzle(v, v128_load(k.add(1))));
            s0 = add(s0, t0);
            s1 = add(s1, t1);
        }
        let (a, b) = (mul(s0, fifth), mul(s1, fifth));
        let q = sum.add(8 * c);
        st(q, add(ld(q), add(l0, a)));
        st(q.add(4), add(ld(q.add(4)), add(l1, b)));
        l0 = sub(t0, a);
        l1 = sub(t1, b);
    }
    let q = sum.add(8 * cells);
    st(q, add(ld(q), l0));
    st(q.add(4), add(ld(q.add(4)), l1));
}

// ln(1+x) for x >= 0
#[inline(always)]
pub fn log1p(x: v128) -> v128 {
    let y = add(x, splat(1.));
    let e = i32x4_shr(i32x4_sub(y, i32x4_splat(0x3f35_04f3)), 23);
    let m = i32x4_sub(y, i32x4_shl(e, 23));
    let f = sub(m, splat(1.));
    let mut r = splat(7.037_683_6e-2);
    for c in [-1.151_461e-1, 1.167_699_9e-1, -1.242_014_1e-1, 1.424_932_3e-1, -1.666_805_8e-1, 2.000_071_5e-1, -2.499_999_4e-1, 3.333_333_1e-1f32] {
        r = add(mul(r, f), splat(c));
    }
    let z = mul(f, f);
    let r = sub(mul(mul(r, f), z), mul(z, splat(0.5)));
    add(add(f, r), mul(f32x4_convert_i32x4(e), splat(core::f32::consts::LN_2)))
}
