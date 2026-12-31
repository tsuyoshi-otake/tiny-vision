// Input of the network: luminance integral, subcell samples, orientation
// histograms and the seven other channels of person/grid.js.
//
// The sampled luminance is identical bit for bit, because the gradient
// threshold (length >= 1) is a hard decision. The histograms are equal up to
// Float32 rounding.
use crate::simd::*;
use core::arch::wasm32::*;

const SHIFT: [f32; 16] = [44., 44., 44., 44., 44., 44., 44., 44., 137., 115., 142., 124., 94., 128., 90., 0.];
const DIVISOR: [f32; 16] = [37., 37., 37., 37., 37., 37., 37., 37., 42., 64., 54., 45., 60., 64., 81., 1.];

// Math.round, then clamp to the image like r() in grid.js.
#[inline(always)]
fn pixel(z: f64, max: usize) -> usize {
    (z + 0.5).floor().min(max as f64 - 1.).max(0.) as usize
}
#[inline(always)]
fn byte(x: f64) -> f32 { (x + 0.5).floor().max(0.).min(255.) as f32 }

/// Luminance integral with the same Float32 rounding as integral() in grid.js.
#[no_mangle]
pub unsafe extern "C" fn integral(p: *const u8, w: usize, h: usize, f: *mut f32) {
    for x in 0..=w { *f.add(x) = 0. }
    for y in 0..h {
        let (above, row, src) = (f.add(y * (w + 1)), f.add((y + 1) * (w + 1)), p.add(4 * y * w));
        *row = 0.;
        let mut s = 0u32; // four times the row sum, exact
        for x in 0..w {
            let q = src.add(4 * x);
            s += *q as u32 + 2 * *q.add(1) as u32 + *q.add(2) as u32;
            *row.add(x + 1) = (s as f64 * 0.25 + *above.add(x + 1) as f64) as f32;
        }
    }
}

/// One level: image, integral, size in pixels and cells, cell size, offset.
pub struct View {
    pub p: *const u8,
    pub f: *const f32,
    pub w: usize,
    pub h: usize,
    pub u: usize,
    pub v: usize,
    pub s: f64,
    pub ox: f64,
    pub oy: f64,
}

struct Rows {
    left: *mut u32,
    right: *mut u32,
    cols: *mut f32,
    strip: *mut f32,
    last: (usize, usize),
}

// Average luminance of one row of subcells.
unsafe fn sample(view: &View, t: &mut Rows, y: usize, previous: *const f32, out: *mut f32) {
    let (w, h, n) = (view.w, view.h, view.u * 5);
    let b = pixel((y as f64 / 5. - 2. + view.oy) * view.s, h);
    let d = pixel(((y + 1) as f64 / 5. - 2. + view.oy) * view.s, h).max(b + 1);
    if y > 0 && t.last == (b, d) {
        core::ptr::copy_nonoverlapping(previous, out, n);
        return;
    }
    t.last = (b, d);
    let (top, bottom) = (view.f.add(b * (w + 1)), view.f.add(d * (w + 1)));
    let rows = (d - b) as f32;
    if 2 * n > w && w * 255 * (d - b) < 1 << 22 {
        // Every value is a multiple of 1/4 below 2^22, so Float32 is exact.
        let mut x = 0;
        while x <= w {
            st(t.strip.add(x), sub(ld(bottom.add(x)), ld(top.add(x))));
            x += 4;
        }
        for x in 0..n {
            *out.add(x) = *t.strip.add(*t.right.add(x) as usize) - *t.strip.add(*t.left.add(x) as usize);
        }
        let k = splat(rows);
        let mut x = 0;
        while x < n {
            st(out.add(x), f32x4_div(ld(out.add(x)), mul(k, ld(t.cols.add(x)))));
            x += 4;
        }
    } else {
        for x in 0..n {
            let (u, v) = (*t.left.add(x) as usize, *t.right.add(x) as usize);
            let a = *bottom.add(v) as f64 - *bottom.add(u) as f64 - *top.add(v) as f64 + *top.add(u) as f64;
            *out.add(x) = (a / (rows * *t.cols.add(x)) as f64) as f32;
        }
    }
}

// Add the votes of one row of subcells to sum, weighted horizontally.
unsafe fn votes(up: *const f32, mid: *const f32, down: *const f32, cells: usize, line: *mut f32, sum: *mut f32) {
    let n = cells * 5;
    let (pairs, bins) = (line, line.add(2 * n + 8) as *mut u32);
    let k = keep(ANGLE);
    let [magic, one, half] = keep([12_582_912., 1., 0.5]);
    let seven = i32x4_splat(core::hint::black_box(7 << 5));
    let mut i = 0;
    while i < n {
        let dx = sub(ld(mid.add(i + 3)), ld(mid.add(i + 1)));
        let dy = sub(ld(down.add(i + 2)), ld(up.add(i + 2)));
        let m = f32x4_sqrt(add(mul(dx, dx), mul(dy, dy)));
        let m = v128_and(m, f32x4_ge(m, one));
        let a = sector(dy, dx, &k);
        // Rounding a tie down moves the whole vote to the same bin.
        let t = add(sub(a, half), magic);
        let b = mul(m, sub(a, sub(t, magic)));
        let a = sub(m, b);
        st(pairs.add(2 * i), i32x4_shuffle::<0, 4, 1, 5>(a, b));
        st(pairs.add(2 * i + 4), i32x4_shuffle::<2, 6, 3, 7>(a, b));
        v128_store(bins.add(i) as *mut v128, v128_and(i32x4_shl(t, 5), seven));
        i += 4;
    }
    gather(pairs, bins, cells, sum);
}

/// Network input for one level: 16 Float32 values per cell.
/// See scan_size for the work memory.
pub unsafe fn describe(view: &View, x: *mut f32, work: *mut f32) {
    let (u, v, w, h, s) = (view.u, view.v, view.w, view.h, view.s);
    let (n, cells) = (u * 5, u * v);
    let hist = work;
    let norm = hist.add(8 * cells + 8);
    let block = norm.add(cells + 8);
    let light = block.add(cells + 8);
    let ring = light.add(cells + 8);
    let line = ring.add(3 * (n + 8));
    let row = line.add(3 * n + 24);
    let left = row.add(16 * u + 8) as *mut u32;
    let right = left.add(n + 4);
    let cols = right.add(n + 4) as *mut f32;
    let mut rows = Rows { left, right, cols, strip: cols.add(n + 4), last: (0, 0) };
    for i in 0..n {
        let a = pixel((i as f64 / 5. - 3. + view.ox) * s, w);
        let b = pixel(((i + 1) as f64 / 5. - 3. + view.ox) * s, w).max(a + 1);
        *left.add(i) = a as u32;
        *right.add(i) = b as u32;
        *cols.add(i) = (b - a) as f32;
    }
    core::ptr::write_bytes(hist, 0, 8 * u);
    core::ptr::write_bytes(light, 0, cells);
    let slot = |y: usize| ring.add((y % 3) * (n + 8));
    for y in 0..5 * v {
        let g = slot(y);
        sample(view, &mut rows, y, slot(y + 2), g);
        if y % 5 % 2 == 0 {
            let l = light.add(y / 5 * u);
            for i in 0..u { *l.add(i) += *g.add(5 * i) + *g.add(5 * i + 2) + *g.add(5 * i + 4) }
        }
        if y < 3 || y + 2 >= 5 * v { continue }
        // The same running sums weight the five rows of a cell.
        let (cy, o) = ((y - 3) / 5, (y - 3) % 5);
        if o == 0 { core::ptr::write_bytes(row, 0, 16 * u) }
        votes(slot(y - 2), slot(y - 1), g, u - 1, line, row);
        let all = row.add(8 * u);
        for i in 0..2 * u { st(all.add(4 * i), add(ld(all.add(4 * i)), ld(row.add(4 * i)))) }
        if o < 4 { continue }
        let (q, r) = (hist.add(8 * cy * u), hist.add(8 * (cy + 1) * u));
        for i in 0..2 * u {
            let a = mul(ld(all.add(4 * i)), splat(0.2));
            st(q.add(4 * i), add(ld(q.add(4 * i)), a));
            st(r.add(4 * i), sub(ld(row.add(4 * i)), a));
        }
    }
    let mut i = 0;
    while i < cells {
        let e = |k: usize| {
            let (a, b) = (ld(hist.add(8 * k)), ld(hist.add(8 * k + 4)));
            add(mul(a, a), mul(b, b))
        };
        let (a, b, c, d) = if i + 4 <= cells { (e(i), e(i + 1), e(i + 2), e(i + 3)) } else {
            let z = splat(0.);
            (e(i), if i + 1 < cells { e(i + 1) } else { z }, if i + 2 < cells { e(i + 2) } else { z }, z)
        };
        let (p, q) = (i32x4_shuffle::<0, 4, 1, 5>(a, b), i32x4_shuffle::<2, 6, 3, 7>(a, b));
        let (r, t) = (i32x4_shuffle::<0, 4, 1, 5>(c, d), i32x4_shuffle::<2, 6, 3, 7>(c, d));
        let (p, r) = (add(p, q), add(r, t)); // a02 b02 a13 b13
        st(norm.add(i), add(i64x2_shuffle::<0, 2>(p, r), i64x2_shuffle::<1, 3>(p, r)));
        i += 4;
    }
    core::ptr::write_bytes(block, 0, cells);
    for y in 0..v - 1 {
        let (a, b, o) = (norm.add(y * u), norm.add((y + 1) * u), block.add(y * u));
        let mut i = 0;
        while i < u - 1 {
            let z = add(add(ld(a.add(i)), ld(a.add(i + 1))), add(ld(b.add(i)), ld(b.add(i + 1))));
            let z = f32x4_div(splat(1.), f32x4_sqrt(add(z, splat(2000.))));
            if i + 4 < u { st(o.add(i), z) } else {
                let t: [f32; 4] = core::mem::transmute(z);
                for k in 0..u - 1 - i { *o.add(i + k) = t[k] }
            }
            i += 4;
        }
    }
    // Magnitude channel in place: round(34*log1p(sqrt(norm)/8))
    let (sh, di) = (splat(SHIFT[8]), splat(1. / DIVISOR[8]));
    let mut i = 0;
    while i < cells {
        let z = log1p(mul(f32x4_sqrt(ld(norm.add(i))), splat(0.125)));
        let z = f32x4_floor(add(mul(z, splat(34.)), splat(0.5)));
        st(norm.add(i), mul(sub(f32x4_pmin(z, splat(255.)), sh), di));
        i += 4;
    }
    let scaled = |v: f32, j: usize| (v - SHIFT[j]) / DIVISOR[j];
    let scale = scaled(byte(175. + 52. * (12. * s / h as f64).log2()), 12);
    let (quarter, half, k127) = (splat(0.25), splat(0.5), splat(127.));
    let (sh, di) = (splat(SHIFT[0]), splat(1. / DIVISOR[0]));
    let empty = splat(-SHIFT[0] / DIVISOR[0]);
    for i in 0..u {
        let px = (i as f64 - 2.5 + view.ox) * s;
        *left.add(i) = 4 * pixel(px, w) as u32;
        *cols.add(i) = scaled(byte(350. * (px / w as f64 - 0.5).abs()), 14);
    }
    for y in 0..v {
        let py = (y as f64 - 1.5 + view.oy) * s;
        let src = view.p.add(4 * w * pixel(py, h));
        let pos = scaled(byte(64. + 128. * py / h as f64), 13);
        for i in 0..u {
            let c = y * u + i;
            let o = x.add(16 * c);
            if c > u && c + 1 < u * (v - 1) {
                let q = block.add(c);
                let (b0, b1) = (splat(*q), splat(*q.sub(1)));
                let (b2, b3) = (splat(*q.sub(u)), splat(*q.sub(u + 1)));
                for k in [0, 4] {
                    let a = ld(hist.add(8 * c + k));
                    let z = add(add(add(f32x4_pmin(quarter, mul(a, b0)), f32x4_pmin(quarter, mul(a, b1))),
                                    f32x4_pmin(quarter, mul(a, b2))), f32x4_pmin(quarter, mul(a, b3)));
                    st(o.add(k), mul(sub(f32x4_floor(add(mul(z, k127), half)), sh), di));
                }
            } else {
                st(o, empty);
                st(o.add(4), empty);
            }
            let q = src.add(*left.add(i) as usize);
            let (r, g, b) = (*q as f64, *q.add(1) as f64, *q.add(2) as f64);
            *o.add(8) = *norm.add(c);
            *o.add(9) = scaled(byte(*light.add(c) as f64 / 9.), 9);
            *o.add(10) = scaled(byte(128. + (r - b) * 1.4), 10);
            *o.add(11) = scaled(byte(128. + (2. * g - r - b) * 1.2), 11);
            *o.add(12) = scale;
            *o.add(13) = pos;
            *o.add(14) = *cols.add(i);
            *o.add(15) = 0.;
        }
    }
}
