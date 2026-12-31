// Features of one candidate box: the symmetric descriptor of
// person/patchrank.js and the colour contrasts of appearance() in post.js.
use crate::simd::*;
use core::arch::wasm32::*;

const W: usize = 50;
const H: usize = 80;
const U: usize = 10;
const V: usize = 16;

#[inline(always)]
fn clamp(z: f64, n: usize) -> usize { z.floor().min(n as f64 - 1.).max(0.) as usize }

#[repr(align(16))]
struct Aligned<T>(T);

/// descriptor: 448 orientation values and 14 rows of 8 contrasts.
/// vector: the 224 combinations read by PatchHead.
#[no_mangle]
pub unsafe extern "C" fn patch(p: *const u8, w: usize, h: usize, x: f64, y: f64, bw: f64, bh: f64, out: *mut f32, vector: *mut f32) {
    let s = bh / 12.;
    let t = s / 5.;
    let (x0, y0) = (x + bw * 0.5 - 5. * s, y - 2. * s);
    let mut column = [0u32; W];
    for i in 0..W { column[i] = clamp(x0 + t * (i as f64 + 0.5), w) as u32 }
    // Three rows of pixels and their planes, padded for whole vectors.
    let mut pixels = Aligned([[0u32; W + 6]; 3]);
    let mut planes = Aligned([[[0f32; W + 6]; 3]; 3]);
    let mut pairs = Aligned([0f32; 2 * 48]);
    let mut bins = Aligned([0u32; 48]);
    let mut hist = Aligned([0f32; 8 * U * V]);
    let mut color = Aligned([0f32; 4 * U * V]);
    let k = keep(ANGLE);
    let [magic, half, fifth] = keep([12_582_912., 0.5, 0.2]);
    let seven = i32x4_splat(core::hint::black_box(7 << 5));
    let low = i32x4_splat(core::hint::black_box(255));
    let zero = f32x4_splat(0.);
    let (mut row, mut all) = (Aligned([0f32; 8 * U]), Aligned([0f32; 8 * U]));
    let (mut tint, mut tints) = ([zero; U], [zero; U]);
    for j in 1..H - 2 {
        let slot = j % 3;
        let src = p.add(4 * w * clamp(y0 + t * (j as f64 + 0.5), h)) as *const u32;
        for i in 0..W { pixels.0[slot][i] = *src.add(column[i] as usize) }
        for i in (0..W).step_by(4) {
            let q = v128_load(pixels.0[slot].as_ptr().add(i) as *const v128);
            let q = [v128_and(q, low), v128_and(u32x4_shr(q, 8), low), v128_and(u32x4_shr(q, 16), low)];
            for c in 0..3 { st(planes.0[slot][c].as_mut_ptr().add(i), f32x4_convert_i32x4(q[c])) }
        }
        if j < 3 { continue }
        // Gradient of the previous row.
        let (up, mid, down) = (&planes.0[(j + 1) % 3], &planes.0[(j + 2) % 3], &planes.0[slot]);
        for i in (0..45).step_by(4) {
            let mut best = (zero, zero, zero);
            for c in 0..3 {
                let dx = sub(ld(mid[c].as_ptr().add(i + 3)), ld(mid[c].as_ptr().add(i + 1)));
                let dy = sub(ld(down[c].as_ptr().add(i + 2)), ld(up[c].as_ptr().add(i + 2)));
                let l = add(mul(dx, dx), mul(dy, dy));
                if c == 0 { best = (dx, dy, l); continue }
                let more = f32x4_gt(l, best.2);
                best = (v128_bitselect(dx, best.0, more), v128_bitselect(dy, best.1, more), f32x4_pmax(best.2, l));
            }
            let m = f32x4_sqrt(best.2);
            let a = sector(best.1, best.0, &k);
            let r = add(sub(a, half), magic);
            let b = mul(m, sub(a, sub(r, magic)));
            let a = sub(m, b);
            st(pairs.0.as_mut_ptr().add(2 * i), i32x4_shuffle::<0, 4, 1, 5>(a, b));
            st(pairs.0.as_mut_ptr().add(2 * i + 4), i32x4_shuffle::<2, 6, 3, 7>(a, b));
            v128_store(bins.0.as_mut_ptr().add(i) as *mut v128, v128_and(i32x4_shl(r, 5), seven));
        }
        let (cy, o) = ((j - 3) / 5, (j - 3) % 5);
        if o == 0 {
            row.0 = [0.; 8 * U];
            all.0 = [0.; 8 * U];
            tint = [zero; U];
            tints = [zero; U];
        }
        gather(pairs.0.as_ptr(), bins.0.as_ptr(), U - 1, row.0.as_mut_ptr());
        for i in 0..2 * U {
            let q = all.0.as_mut_ptr().add(4 * i);
            st(q, add(ld(q), ld(row.0.as_ptr().add(4 * i))));
        }
        let line = &pixels.0[(j + 2) % 3];
        let mut last = zero;
        for c in 0..U - 1 {
            let (mut a, mut b) = (zero, zero);
            for i in 5 * c + 2..5 * c + 7 {
                let q = v128_load32_zero(line.as_ptr().add(i));
                a = add(a, f32x4_convert_i32x4(u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(q))));
                b = add(b, a);
            }
            let b = mul(b, fifth);
            tint[c] = add(tint[c], add(last, b));
            last = sub(a, b);
        }
        tint[U - 1] = add(tint[U - 1], last);
        for c in 0..U { tints[c] = add(tints[c], tint[c]) }
        if o < 4 { continue }
        for i in 0..2 * U {
            let a = mul(ld(all.0.as_ptr().add(4 * i)), fifth);
            let q = hist.0.as_mut_ptr().add(8 * U * cy + 4 * i);
            st(q, add(ld(q), a));
            st(q.add(8 * U), sub(ld(row.0.as_ptr().add(4 * i)), a));
        }
        for c in 0..U {
            let a = mul(tints[c], fifth);
            let q = color.0.as_mut_ptr().add(4 * (U * cy + c));
            st(q, add(ld(q), a));
            st(q.add(4 * U), sub(tint[c], a));
        }
    }
    let n = U * V;
    let (mut pow, mut norm) = ([0f32; U * V], [0f32; U * V]);
    for j in 0..n {
        let (a, b) = (ld(hist.0.as_ptr().add(8 * j)), ld(hist.0.as_ptr().add(8 * j + 4)));
        let z = add(mul(a, a), mul(b, b));
        let z = add(z, i32x4_shuffle::<2, 3, 0, 1>(z, z));
        pow[j] = f32x4_extract_lane::<0>(z) + f32x4_extract_lane::<1>(z);
    }
    for j in 0..n - U - 1 { norm[j] = 1. / (2000. + pow[j] + pow[j + 1] + pow[j + U] + pow[j + U + 1]).sqrt() }
    let quarter = f32x4_splat(0.25);
    for j in 1..V - 1 {
        let o = out.add(32 * (j - 1));
        for i in 1..=4 {
            let side = |c: usize| {
                let c = j * U + c;
                let q = hist.0.as_ptr().add(8 * c);
                let m = [norm[c], norm[c - 1], norm[c - U], norm[c - U - 1]].map(splat);
                [0, 4].map(|k| {
                    let z = ld(q.add(k));
                    let r = |i: usize| f32x4_pmin(quarter, mul(z, m[i]));
                    add(add(r(0), r(1)), add(r(2), r(3)))
                })
            };
            // The right half is reflected: bin b becomes (-b)&7.
            let (l, r) = (side(i), side(9 - i));
            let q = o.add(8 * (i - 1));
            st(q, add(l[0], i32x4_shuffle::<0, 7, 6, 5>(r[0], r[1])));
            st(q.add(4), add(l[1], i32x4_shuffle::<4, 3, 2, 1>(r[0], r[1])));
        }
        let q = color.0.as_ptr().add(4 * j * U);
        let value = |i: usize, c: usize| *q.add(4 * i + c) / 25.;
        let mut z = [0f32; 12];
        for (k, (a, b)) in [(4, 5), (3, 6), (2, 7), (1, 8), (1, 4), (8, 5), (2, 4), (7, 5)].into_iter().enumerate() {
            z[k] = ((value(a, 0) - value(b, 0)).abs() + (value(a, 1) - value(b, 1)).abs() + (value(a, 2) - value(b, 2)).abs()) / 50.;
        }
        let e = |i: usize| pow[j * U + i];
        z[8] = (e(4) + e(5)) / (5000. + e(2) + e(7));
        for k in [0, 4, 8] { st(z.as_mut_ptr().add(k), log1p(ld(z.as_ptr().add(k)))) }
        let o = out.add(448 + 8 * (j - 1));
        for k in 0..4 { *o.add(k) = z[k] }
        *o.add(4) = z[4] + z[5];
        *o.add(5) = z[6] + z[7];
        *o.add(6) = (value(4, 0) + value(5, 0) - value(4, 2) - value(5, 2)) / 80.;
        *o.add(7) = z[8];
    }
    let mut v = vector;
    for j in (0..448).step_by(8) {
        let a = |k: usize| *out.add(j + k);
        *v = a(0);
        *v.add(1) = a(4);
        *v.add(2) = a(1) + a(7) - a(3) - a(5);
        v = v.add(3);
    }
    for j in (448..560).step_by(8) {
        for (k, i) in [0, 1, 4, 6].into_iter().enumerate() { *v.add(k) = *out.add(j + i) }
        v = v.add(4);
    }
}

/// Six contrasts for each quarter of the box.
#[no_mangle]
pub unsafe extern "C" fn appearance(p: *const u8, w: usize, h: usize, cx: f64, y: f64, bw: f64, bh: f64, out: *mut f32) {
    let mut column = [0usize; 20];
    for i in 0..20 { column[i] = clamp(cx + bw * ((i / 2) as f64 + (i % 2) as f64 * 0.5 - 4.75) / 6., w) }
    let zero = f32x4_splat(0.);
    let mut g = [[zero; 10]; 16];
    for j in 2..16 {
        let mut sum = [i32x4_splat(0); 10];
        for v in 0..2 {
            let row = p.add(4 * w * clamp(y + bh * (j as f64 + v as f64 * 0.5 - 1.75) / 12., h)) as *const u32;
            for i in 0..20 {
                let q = v128_load32_zero(row.add(column[i]));
                sum[i / 2] = i32x4_add(sum[i / 2], u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(q)));
            }
        }
        for i in 0..10 { g[j][i] = mul(f32x4_convert_i32x4(sum[i]), splat(0.25)) }
    }
    const PAIRS: [(usize, usize); 9] = [(3, 6), (4, 5), (0, 4), (5, 9), (0, 9), (1, 2), (7, 8), (4, 14), (5, 15)];
    for k in 0..4 {
        let mut z = [0f32; 28];
        let mut red = 0.;
        for r in 0..3 {
            let j = 3 * k + 2 + r;
            for (n, (a, b)) in PAIRS.into_iter().enumerate() {
                let d = f32x4_abs(sub(g[j][a], g[j + b / 10][b % 10]));
                z[9 * r + n] = (f32x4_extract_lane::<0>(d) + f32x4_extract_lane::<1>(d) + f32x4_extract_lane::<2>(d)) / 60.;
            }
            let s = add(g[j][4], g[j][5]);
            red += f32x4_extract_lane::<0>(s) - f32x4_extract_lane::<2>(s);
        }
        for i in (0..28).step_by(4) { st(z.as_mut_ptr().add(i), log1p(ld(z.as_ptr().add(i)))) }
        let sum = |a: usize| z[a] + z[a + 9] + z[a + 18];
        let o = out.add(6 * k);
        *o = (sum(0) + sum(1)) / 3.;
        *o.add(1) = (sum(2) + sum(3)) / 3.;
        *o.add(2) = sum(4) / 1.5;
        *o.add(3) = (sum(5) + sum(6)) / 3.;
        *o.add(4) = (sum(7) + sum(8)) / 3.;
        *o.add(5) = red / 240.;
    }
}
