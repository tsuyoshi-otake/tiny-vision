// The four resampled copies of a photo: wideView() in coverage.js, zoomView()
// and borderView() in context.js, detailView() in detail.js. Geometry comes
// from JavaScript. The alpha byte is not used by any later step.
use crate::simd::keep;
use core::arch::wasm32::*;

#[inline(always)]
unsafe fn color(p: *const u8) -> v128 {
    let q = v128_load32_zero(p as *const u32);
    f32x4_convert_i32x4(u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(q)))
}
#[inline(always)]
fn mix(a: v128, b: v128, t: v128) -> v128 { f32x4_add(a, f32x4_mul(f32x4_sub(b, a), t)) }
struct Rounding { magic: v128, margin: v128, sign: v128 }
fn rounding() -> Rounding {
    let [magic, margin, sign] = keep([12_582_912., 0.499, -0.]);
    Rounding { magic, margin, sign }
}
// Store Math.round of values in 0..255 as bytes. The integers appear in the low
// mantissa bits. Returns false when Float32 cannot decide the direction. The
// caller then repeats the pixel in f64, so every byte equals the JavaScript.
#[inline(always)]
unsafe fn put(o: *mut u8, z: v128, r: &Rounding) -> bool {
    let n = f32x4_add(z, r.magic);
    let error = v128_andnot(f32x4_sub(z, f32x4_sub(n, r.magic)), r.sign);
    let n = i8x16_shuffle::<0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12>(n, n);
    v128_store32_lane::<0>(n, o as *mut u32);
    i32x4_bitmask(f32x4_gt(error, r.margin)) & 7 == 0
}

/// Narrow to width columns and repeat the last row down to height rows.
#[no_mangle]
pub unsafe extern "C" fn warp_wide(p: *const u8, w: usize, h: usize, o: *mut u8, width: usize, height: usize) {
    const N: usize = 64;
    let round = rounding();
    let (mut at, mut part) = ([0usize; N], [0f64; N]);
    for start in (0..width).step_by(N) {
        let n = N.min(width - start);
        for x in 0..n {
            let t = ((start + x) as f64 + 0.5) * w as f64 / width as f64 - 0.5;
            at[x] = 4 * t as usize;
            part[x] = t - t.floor();
        }
        for y in 0..h {
            let (row, d) = (p.add(4 * y * w), o.add(4 * (y * width + start)));
            for x in 0..n {
                let (q, d) = (row.add(at[x]), d.add(4 * x));
                if put(d, mix(color(q), color(q.add(4)), f32x4_splat(part[x] as f32)), &round) { continue }
                for c in 0..3 {
                    let (a, b) = (*q.add(c) as f64, *q.add(c + 4) as f64);
                    *d.add(c) = (a + (b - a) * part[x] + 0.5) as u8;
                }
            }
        }
    }
    let row = o.add(4 * width * (h - 1));
    for y in h..height { core::ptr::copy_nonoverlapping(row, o.add(4 * width * y), 4 * width) }
}

/// Double both sides. Every output is the rounded mean of 1, 2 or 4 pixels.
#[no_mangle]
pub unsafe extern "C" fn warp_double(p: *const u8, w: usize, h: usize, o: *mut u8, width: usize, rows: usize) {
    let two = u16x8_splat(2);
    for y in 0..rows {
        let a = p.add(4 * w * (y >> 1));
        let b = if y & 1 == 1 { p.add(4 * w * ((y >> 1) + 1).min(h - 1)) } else { a };
        let d = o.add(4 * width * y);
        let mut x = 0;
        while x + 5 <= w {
            let (q, r) = (v128_load(a.add(4 * x) as *const v128), v128_load(a.add(4 * x + 4) as *const v128));
            let (s, t) = (v128_load(b.add(4 * x) as *const v128), v128_load(b.add(4 * x + 4) as *const v128));
            let even = u8x16_avgr(q, s);
            let low = u16x8_add(u16x8_add(u16x8_extend_low_u8x16(q), u16x8_extend_low_u8x16(r)), u16x8_add(u16x8_extend_low_u8x16(s), u16x8_extend_low_u8x16(t)));
            let high = u16x8_add(u16x8_add(u16x8_extend_high_u8x16(q), u16x8_extend_high_u8x16(r)), u16x8_add(u16x8_extend_high_u8x16(s), u16x8_extend_high_u8x16(t)));
            let odd = u8x16_narrow_i16x8(u16x8_shr(u16x8_add(low, two), 2), u16x8_shr(u16x8_add(high, two), 2));
            v128_store(d.add(8 * x) as *mut v128, i32x4_shuffle::<0, 4, 1, 5>(even, odd));
            v128_store(d.add(8 * x + 16) as *mut v128, i32x4_shuffle::<2, 6, 3, 7>(even, odd));
            x += 4;
        }
        while x < w {
            let n = (x + 1).min(w - 1);
            for c in 0..4 {
                let v = |q: *const u8, x: usize| *q.add(4 * x + c) as u32;
                *d.add(8 * x + c) = ((v(a, x) + v(b, x) + 1) >> 1) as u8;
                *d.add(8 * x + 4 + c) = ((v(a, x) + v(a, n) + v(b, x) + v(b, n) + 2) >> 2) as u8;
            }
            x += 1;
        }
    }
}

/// Reduce by factor with a mirrored margin of x0 columns and y0 rows.
#[no_mangle]
pub unsafe extern "C" fn warp_border(p: *const u8, w: usize, h: usize, o: *mut u8, width: usize, height: usize, factor: f64, x0: f64, y0: f64) {
    let index = |i: usize, start: f64, n: usize| {
        let t = ((i as f64 - start + 0.5) / factor).floor() as i64;
        let n = n as i64;
        (if t < 0 { -t - 1 } else if t >= n { 2 * n - 1 - t } else { t }).max(0).min(n - 1) as usize
    };
    for y in 0..height {
        let (row, d) = (p.add(4 * w * index(y, y0, h)) as *const u32, (o as *mut u32).add(y * width));
        if y == 0 {
            // Keep the column numbers in the first row until the end.
            for x in 0..width { *(o as *mut u32).add(x) = index(x, x0, w) as u32 }
            continue;
        }
        for x in 0..width { *d.add(x) = *row.add(*(o as *const u32).add(x) as usize) }
    }
    let row = p.add(4 * w * index(0, y0, h)) as *const u32;
    for x in 0..width { *(o as *mut u32).add(x) = *row.add(*(o as *const u32).add(x) as usize) }
}

/// Rotate and enlarge the upper part of the photo with bilinear sampling.
#[no_mangle]
pub unsafe extern "C" fn warp_detail(p: *const u8, w: usize, h: usize, o: *mut u8, width: usize, height: usize, sx: f64, sy: f64, sn: f64, cs: f64) {
    let (fw, fh) = (width as f64, height as f64);
    let (right, bottom) = (w as f64 - 1., h as f64 - 1.);
    let round = rounding();
    let limit = f64x2(right, bottom);
    let slope = f64x2(cs, -sn);
    let whole = f64x2_splat(core::hint::black_box(6_755_399_441_055_744.));
    for y in 0..height {
        let v = (y as f64 + 0.5 - fh / 2.) / sy;
        let origin = f64x2(w as f64 / 2. + sn * v - 0.5, fh / (2. * sy) + cs * v - 0.5);
        let d = o.add(4 * y * width);
        for x in 0..width {
            let u = (x as f64 + 0.5 - fw / 2.) / sx;
            let z = f64x2_add(origin, f64x2_mul(slope, f64x2_splat(u)));
            let z = f64x2_pmax(f64x2_splat(0.), f64x2_pmin(limit, z));
            let n = f64x2_floor(z);
            let part = f32x4_demote_f64x2_zero(f64x2_sub(z, n));
            let n = f64x2_add(n, whole);
            let (l, t) = (i32x4_extract_lane::<0>(n) as usize, i32x4_extract_lane::<2>(n) as usize);
            let a = p.add(4 * (t * w + l));
            let r = if l + 1 < w { 4 } else { 0 };
            let b = if t + 1 < h { 4 * w } else { 0 };
            let fx = i32x4_shuffle::<0, 0, 0, 0>(part, part);
            let fy = i32x4_shuffle::<1, 1, 1, 1>(part, part);
            let z = mix(mix(color(a), color(a.add(r)), fx), mix(color(a.add(b)), color(a.add(b + r)), fx), fy);
            if put(d.add(4 * x), z, &round) { continue }
            // Same order of operations as detailViewSteps().
            let px = (w as f64 / 2. + cs * u + sn * v - 0.5).min(right).max(0.);
            let py = (fh / (2. * sy) - sn * u + cs * v - 0.5).min(bottom).max(0.);
            let (l, t) = (px as usize, py as usize);
            let (fx, fy) = (px - l as f64, py - t as f64);
            let (r, b) = ((l + 1).min(w - 1), (t + 1).min(h - 1));
            for c in 0..3 {
                let at = |x: usize, y: usize| *p.add(4 * (y * w + x) + c) as f64;
                let z = (1. - fy) * ((1. - fx) * at(l, t) + fx * at(r, t)) + fy * ((1. - fx) * at(l, b) + fx * at(r, b));
                *d.add(4 * x + c) = (z + 0.5) as u8;
            }
        }
    }
}

/// Bilinear photo transform with reflected borders, optionally mirrored.
#[no_mangle]
pub unsafe extern "C" fn warp_mix(p: *const u8, w: usize, h: usize, o: *mut u8,
                                width: usize, height: usize, dx: usize, dy: usize, flip: i32) {
    // Preserve the operation order of coords() for the exact fallback.
    fn sample(k: usize, size: usize, pad: usize, n: usize, flip: bool) -> (usize, usize, f64) {
        let u = k as f64 - pad as f64;
        let u = if flip { (n - 1) as f64 - u } else { u };
        let x = (u + 0.5) * size as f64 / n as f64 - 0.5;
        let floor = x.floor();
        let mirror = |i: i32| {
            let j = i.rem_euclid(2 * size as i32) as usize;
            if j < size { j } else { 2 * size - 1 - j }
        };
        (mirror(floor as i32), mirror(floor as i32 + 1), x - floor)
    }
    const N: usize = 512;
    let mut cols = [(0usize, 0usize, 0f64); N];
    let round = rounding();
    for start in (0..width).step_by(N) {
        let count = N.min(width - start);
        for x in 0..count {
            let (a, b, t) = sample(start + x, w, dx, width - 2 * dx, flip != 0);
            cols[x] = (4 * a, 4 * b, t);
        }
        for y in 0..height {
            let (up, down, b) = sample(y, h, dy, height - 2 * dy, false);
            let (top, bottom) = (p.add(4 * w * up), p.add(4 * w * down));
            let out = o.add(4 * (y * width + start));
            let fy = f32x4_splat(b as f32);
            for x in 0..count {
                let (l, r, a) = cols[x];
                let fx = f32x4_splat(a as f32);
                let t = mix(color(top.add(l)), color(top.add(r)), fx);
                let u = mix(color(bottom.add(l)), color(bottom.add(r)), fx);
                let d = out.add(4 * x);
                let ok = put(d, mix(t, u, fy), &round);
                *d.add(3) = 255;
                if ok { continue }
                for c in 0..3 {
                    let row = |q: *const u8| (1. - a) * *q.add(l + c) as f64 + a * *q.add(r + c) as f64;
                    let z = (1. - b) * row(top) + b * row(bottom);
                    // Math.round rounds ties up. Adding 0.5 before truncation
                    // can turn the predecessor of 0.5 into an exact 1.0.
                    let n = z.floor();
                    *d.add(c) = n as u8 + (z - n >= 0.5) as u8;
                }
            }
        }
    }
}
