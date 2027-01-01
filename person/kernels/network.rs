// The five convolutions of person/network.js and the choice of the strongest
// cells. Three-tap filters use Winograd's F(4,3), which needs a quarter of the
// multiplications of the direct 3x3 sum.
use crate::simd::*;
use core::arch::wasm32::*;

pub const TOP: usize = 60;
pub const RECORD: usize = 18; // score, 4 regressions, cell index, 12 features

// x/(1+exp(-x)). The power of two is split into an integer and a fraction.
const SILU: [f32; 10] = [-core::f32::consts::LOG2_E, 120., -120., 12_582_912., 0.009_570_102, 0.055_917_863, 0.240_247_44, 0.693_121_8, 0.999_999_3, 1.];
#[inline(always)]
fn silu(x: v128, k: &[v128; 10]) -> v128 {
    let z = f32x4_pmin(k[1], f32x4_pmax(k[2], mul(x, k[0])));
    let t = add(z, k[3]);
    let r = sub(z, sub(t, k[3]));
    let mut e = k[4];
    for i in 5..9 { e = add(mul(e, r), k[i]) }
    f32x4_div(x, add(k[9], i32x4_add(e, i32x4_shl(t, 23))))
}

// Winograd F(4,3): four outputs of a three-tap filter from six products.
const G: [[f64; 3]; 6] = [
    [0.25, 0., 0.],
    [-1. / 6., -1. / 6., -1. / 6.],
    [-1. / 6., 1. / 6., -1. / 6.],
    [1. / 24., 1. / 12., 1. / 6.],
    [1. / 24., -1. / 12., 1. / 6.],
    [0., 0., 1.],
];
#[inline(always)]
fn forward(d: [v128; 6], four: v128, five: v128) -> [v128; 6] {
    let a = sub(d[4], mul(d[2], four));
    let b = sub(d[3], mul(d[1], four));
    let c = sub(d[4], d[2]);
    let e = sub(d[3], d[1]);
    let e = add(e, e);
    [add(sub(mul(d[0], four), mul(d[2], five)), d[4]), add(a, b), sub(a, b), add(c, e), sub(c, e),
     add(sub(mul(d[1], four), mul(d[3], five)), d[5])]
}
#[inline(always)]
fn inverse(m: [v128; 6], four: v128) -> [v128; 4] {
    let (a, b) = (add(m[1], m[2]), sub(m[1], m[2]));
    let (c, d) = (add(m[3], m[4]), sub(m[3], m[4]));
    let d = add(d, d);
    [add(add(m[0], a), c), add(b, d), add(a, mul(c, four)), add(add(b, mul(d, four)), m[5])]
}

// Transform-domain products. The first layer has 15 input channels;
// its 16th lane is padding, with a zero coefficient in every filter.
#[inline(always)]
unsafe fn products(x: *const f32, y: *mut f32, n: usize, m: *const f32, channels: usize) {
    let mut i = 0;
    while i + 1 < n {
        let (a, b) = (x.add(16 * i), x.add(16 * i + 16));
        let mut s = [splat(0.); 8];
        for t in 0..channels {
            let (p, q) = (v128_load32_splat(a.add(t) as *const u32), v128_load32_splat(b.add(t) as *const u32));
            let k = m.add(16 * t);
            for j in 0..4 {
                let w = ld(k.add(4 * j));
                s[j] = add(s[j], mul(p, w));
                s[4 + j] = add(s[4 + j], mul(q, w));
            }
        }
        for j in 0..8 { st(y.add(16 * i + 4 * j), s[j]) }
        i += 2;
    }
    if i < n {
        let a = x.add(16 * i);
        let mut s = [splat(0.); 4];
        for t in 0..channels {
            let p = v128_load32_splat(a.add(t) as *const u32);
            for j in 0..4 { s[j] = add(s[j], mul(p, ld(m.add(16 * t + 4 * j)))) }
        }
        for j in 0..4 { st(y.add(16 * i + 4 * j), s[j]) }
    }
}

/// A network is 4 square layers of 36 matrices and one of 6, then the five
/// biases, the 80 head coefficients and 5 head biases.
const MATRIX: usize = 256;
const LAYER: usize = 36 * MATRIX;
const BIAS: usize = 4 * LAYER + 6 * MATRIX;
const HEAD: usize = BIAS + 80;
#[no_mangle]
pub extern "C" fn network_size() -> usize { HEAD + 85 + 3 }
/// Offset of the biases of all layers, the head and its bias (80, 80 and 5 values).
#[no_mangle]
pub extern "C" fn network_bias() -> usize { BIAS }

/// weights: (row*kw+column)*channels+input, 16 outputs each, as in network.js
#[no_mangle]
pub unsafe extern "C" fn prepare_layer(net: *mut f32, layer: usize, channels: usize, weights: *const f32) {
    let out = net.add(layer * LAYER);
    let kw = if layer == 4 { 1 } else { 3 };
    for t in 0..16 { for j in 0..16 { for a in 0..6 {
        if kw == 1 {
            let mut z = 0.;
            for r in 0..3 { if t < channels { z += G[a][r] * *weights.add((r * channels + t) * 16 + j) as f64 } }
            *out.add(a * MATRIX + 16 * t + j) = z as f32;
            continue;
        }
        for b in 0..6 {
            let mut z = 0.;
            for r in 0..3 { for c in 0..3 { if t < channels {
                z += G[a][r] * G[b][c] * *weights.add(((r * 3 + c) * channels + t) * 16 + j) as f64;
            } } }
            *out.add((6 * a + b) * MATRIX + 16 * t + j) = z as f32;
        }
    } } }
}

// Rows are d apart. work holds 3 blocks of 6 x (width+8) cells.
pub unsafe fn convolve(net: *const f32, layer: usize, src: *const f32, dst: *mut f32, w: usize, h: usize, work: *mut f32) -> (usize, usize) {
    let (kw, d) = (if layer == 4 { 1 } else { 3 }, if layer < 3 { 1 } else { 2 });
    let (u, v) = (w + 1 - kw, h - 2 * d);
    let m = net.add(layer * LAYER);
    let [four, five] = keep([4., 5.]);
    let act = keep(SILU);
    let bias = net.add(BIAS + 16 * layer);
    let bias = [ld(bias), ld(bias.add(4)), ld(bias.add(8)), ld(bias.add(12))];
    let stride = 16 * (w + 8);
    let (rows, wide, prod) = (work, work.add(6 * stride), work.add(12 * stride));
    let zero = work.add(18 * stride);
    core::ptr::write_bytes(zero, 0, 16 * w);
    let tiles = (u + 3) / 4;
    let channels = if layer == 0 { 15 } else { 16 };
    for a in 0..6 { core::ptr::write_bytes(rows.add(a * stride + 16 * w), 0, 16 * 8) }
    let mut top = 0;
    while top < v {
        for phase in 0..d {
            let y = top + phase;
            if y >= v { break }
            let mut line = [zero as *const f32; 6];
            for i in 0..6 { if y + i * d < h { line[i] = src.add((y + i * d) * w * 16) } }
            let mut i = 0;
            while i < 16 * w {
                let t = forward([ld(line[0].add(i)), ld(line[1].add(i)), ld(line[2].add(i)),
                                 ld(line[3].add(i)), ld(line[4].add(i)), ld(line[5].add(i))], four, five);
                for a in 0..6 { st(rows.add(a * stride + i), t[a]) }
                i += 4;
            }
            let count = ((v - y + d - 1) / d).min(4);
            // Only the fourth output of inverse() depends on coefficient 5.
            // Drop that product for a partial tile along either axis. The
            // corresponding padded output is never read by the next layer.
            for a in 0..(if count == 4 { 6 } else { 5 }) {
                let r = rows.add(a * stride);
                if kw == 1 {
                    products(r, wide.add(a * stride), u, m.add(a * MATRIX), 16);
                    continue;
                }
                let step = 16 * tiles;
                for t in 0..tiles { for j in 0..4 {
                    let q = r.add(64 * t + 4 * j);
                    let z = forward([ld(q), ld(q.add(16)), ld(q.add(32)), ld(q.add(48)), ld(q.add(64)), ld(q.add(80))], four, five);
                    for b in 0..6 { st(prod.add(b * step + 16 * t + 4 * j), z[b]) }
                } }
                let out = zero.add(stride);
                for b in 0..6 {
                    let n = tiles - ((b == 5 && u % 4 != 0) as usize);
                    products(prod.add(b * step), out.add(b * step), n, m.add((6 * a + b) * MATRIX), channels);
                }
                let o = wide.add(a * stride);
                for t in 0..tiles { for j in 0..4 {
                    let q = out.add(16 * t + 4 * j);
                    let z = inverse([ld(q), ld(q.add(step)), ld(q.add(2 * step)), ld(q.add(3 * step)), ld(q.add(4 * step)), ld(q.add(5 * step))], four);
                    for b in 0..4 { st(o.add(64 * t + 16 * b + 4 * j), z[b]) }
                } }
            }
            for i in 0..4 * u {
                let q = wide.add(4 * i);
                let z = inverse([ld(q), ld(q.add(stride)), ld(q.add(2 * stride)), ld(q.add(3 * stride)), ld(q.add(4 * stride)), ld(q.add(5 * stride))], four);
                for k in 0..count { st(dst.add((y + k * d) * u * 16 + 4 * i), silu(add(z[k], bias[i & 3]), &act)) }
            }
        }
        top += 4 * d;
    }
    (u, v)
}

// Strongest cells in raster order for equal scores, as in cells().
pub unsafe fn select(net: *const f32, a: *const f32, n: usize, out: *mut f32) -> usize {
    let head = net.add(HEAD);
    let bias = head.add(80);
    let k = [ld(head), ld(head.add(4)), ld(head.add(8)), ld(head.add(12))];
    let mut best = [(0f32, 0usize); TOP];
    let mut count = 0;
    for i in 0..n {
        let q = a.add(16 * i);
        let z = add(add(mul(ld(q), k[0]), mul(ld(q.add(4)), k[1])), add(mul(ld(q.add(8)), k[2]), mul(ld(q.add(12)), k[3])));
        let z = add(z, i64x2_shuffle::<1, 0>(z, z));
        let score = f32x4_extract_lane::<0>(z) + f32x4_extract_lane::<1>(z) + *bias;
        if count == TOP && score <= best[TOP - 1].0 { continue }
        let mut j = count.min(TOP - 1);
        while j > 0 && score > best[j - 1].0 { best[j] = best[j - 1]; j -= 1 }
        best[j] = (score, i);
        if count < TOP { count += 1 }
    }
    for r in 0..count {
        let (score, i) = best[r];
        let (q, o) = (a.add(16 * i), out.add(RECORD * r));
        *o = score;
        for j in 1..5 {
            let mut s = *bias.add(j);
            for t in 0..16 { s += *q.add(t) * *head.add(16 * j + t) }
            *o.add(j) = s;
        }
        *o.add(5) = i as f32;
        for j in 0..8 {
            let (l, r) = (*q.add(j), *q.add(j + 8));
            *o.add(6 + j) = (l + r) * 0.5;
            if j < 4 { *o.add(14 + j) = (l - r).abs() * 0.5 }
        }
    }
    count
}
