// SIMD kernels of the CPU engine. JavaScript owns the memory layout and every
// decision. These functions only compute numbers from pixels and weights.
// The plain JavaScript in person/*.js defines the expected results.
mod grid;
mod network;
mod patch;
mod simd;
mod warp;

use grid::View;
use network::{RECORD, TOP};

/// Values of work memory for a level: 4 activation grids plus scratch.
#[no_mangle]
pub extern "C" fn scan_size(w: usize, u: usize, v: usize) -> usize {
    let cells = u * v;
    let describe = 11 * cells + 32 + 3 * (5 * u + 8) + 15 * u + 24 + 16 * u + 8 + 3 * (5 * u + 4) + w + 8;
    let convolve = 26 * 16 * (u + 8);
    64 * cells + 64 + describe.max(convolve)
}

/// Run one level. second branches off after two layers, third after three
/// (null when unused). Each network writes up to 60 records to out.
/// Returns the counts in 8 bits each.
#[no_mangle]
pub unsafe extern "C" fn scan(p: *const u8, f: *const f32, w: usize, h: usize, u: usize, v: usize, s: f64, ox: f64, oy: f64,
                              first: *const f32, second: *const f32, third: *const f32, work: *mut f32, out: *mut f32) -> usize {
    let view = View { p, f, w, h, u, v, s, ox, oy };
    let n = 16 * u * v + 16;
    let (a, b, c, d, tmp) = (work, work.add(n), work.add(2 * n), work.add(3 * n), work.add(4 * n));
    grid::describe(&view, a, tmp);
    network::convolve(first, 0, a, b, u, v, tmp);
    let (u2, v2) = network::convolve(first, 1, b, c, u - 2, v - 2, tmp);
    let (u3, v3) = network::convolve(first, 2, c, d, u2, v2, tmp);
    let finish = |net: *const f32, src: *const f32, out: *mut f32| {
        let (u, v) = network::convolve(net, 3, src, a, u3, v3, tmp);
        let (u, v) = network::convolve(net, 4, a, b, u, v, tmp);
        network::select(net, b, u * v, out)
    };
    let mut counts = finish(first, d, out);
    if !third.is_null() { counts |= finish(third, d, out.add(2 * TOP * RECORD)) << 16 }
    if !second.is_null() {
        network::convolve(second, 2, c, d, u2, v2, tmp);
        counts |= finish(second, d, out.add(TOP * RECORD)) << 8;
    }
    counts
}

/// Test entry: the 16-channel input of one level.
#[no_mangle]
pub unsafe extern "C" fn describe_level(p: *const u8, f: *const f32, w: usize, h: usize, u: usize, v: usize, s: f64, ox: f64, oy: f64, x: *mut f32, work: *mut f32) {
    grid::describe(&View { p, f, w, h, u, v, s, ox, oy }, x, work)
}
