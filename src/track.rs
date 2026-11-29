//! Camera tracking, following what KinectFusion (PCL KinFu), InfiniTAM and ElasticFusion do:
//!
//! * depth is bilateral-filtered and turned into a 3-level pyramid (320x240, 160x120, 80x60),
//!   down-sampling with a 5x5 Gaussian that refuses to mix across depth edges;
//! * frame-to-model point-to-plane ICP, solved coarse-to-fine with Levenberg-Marquardt that
//!   only accepts steps that really improve the fit (the coarsest level solves rotation only);
//! * a frame-to-frame photometric term against the previous camera image, exposure-normalised;
//! * the accelerometer pins pitch/roll; directions the scene can't measure are held still;
//! * every frame is graded GOOD / POOR / FAILED — only GOOD frames are fused;
//! * keyframe relocalisation: when lost, recognise any previously scanned view and verify it.

use crate::fusion::*;
use rayon::prelude::*;

pub fn debug_on() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("KS_DEBUG").is_ok())
}

pub fn tune(k: &str, d: f32) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

// ───────────────────────── frame preprocessing ─────────────────────────

pub struct Level {
    pub w: usize,
    pub h: usize,
    pub f: f32,
    pub cx: f32,
    pub cy: f32,
    pub v: Vec<V3>, // camera-space points (z = 0: none)
    pub n: Vec<V3>, // normals (zero: none)
}

pub struct Frame {
    pub lv: Vec<Level>,
    /// 320x240 brightness, normalised to mean 0.5 (NaN = no colour).
    pub gray: Option<Vec<f32>>,
}

fn bilateral(depth: &[f32]) -> Vec<f32> {
    bilateral_r(depth, tune("KS_BILR", 2.0) as i32)
}

/// Edge-preserving smoothing of the raw 640x480 depth (σ_space 4.5 px, σ_depth 30 mm), radius `r`.
/// Also irons out the Kinect's depth "terraces" (it measures depth in steps of 1-3 cm).
#[allow(non_snake_case)]
pub fn bilateral_r(depth: &[f32], r: i32) -> Vec<f32> {
    let R = r;
    let ss = 4.5f32;
    let sd = 0.03f32;
    let sw: Vec<f32> = (-R..=R).flat_map(|dy| (-R..=R).map(move |dx| (-((dx * dx + dy * dy) as f32) / (2.0 * ss * ss)).exp())).collect();
    // depth-difference weights in 1 mm steps (|dd| up to 3σ = 90 mm)
    let dw: Vec<f32> = (0..=90).map(|mm| (-((mm as f32 / 1000.0).powi(2)) / (2.0 * sd * sd)).exp()).collect();
    let mut out = vec![0f32; W * H];
    out.par_chunks_mut(W).enumerate().for_each(|(y, row)| {
        let y0 = (y as i32 - R).max(0) as usize;
        let y1 = (y as i32 + R).min(H as i32 - 1) as usize;
        for x in 0..W {
            let d0 = depth[y * W + x];
            if d0 <= 0.0 {
                continue;
            }
            let x0 = (x as i32 - R).max(0) as usize;
            let x1 = (x as i32 + R).min(W as i32 - 1) as usize;
            let (mut s, mut ws) = (0f32, 0f32);
            for yy in y0..=y1 {
                let ky = ((yy as i32 - y as i32 + R) * (2 * R + 1)) as usize;
                let rowd = &depth[yy * W..yy * W + W];
                for xx in x0..=x1 {
                    let d = rowd[xx];
                    if d <= 0.0 {
                        continue;
                    }
                    let mm = ((d - d0).abs() * 1000.0) as usize;
                    if mm > 90 {
                        continue;
                    }
                    let w = sw[ky + (xx as i32 - x as i32 + R) as usize] * dw[mm];
                    s += w * d;
                    ws += w;
                }
            }
            row[x] = s / ws;
        }
    });
    out
}

/// Half-size depth: 5x5 Gaussian around (2x, 2y), ignoring samples more than 90 mm from the centre.
fn pyr_down(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (w2, h2) = (w / 2, h / 2);
    let k = [1.0f32, 4.0, 6.0, 4.0, 1.0];
    let mut out = vec![0f32; w2 * h2];
    out.par_chunks_mut(w2).enumerate().for_each(|(y, row)| {
        for x in 0..w2 {
            let c = src[2 * y * w + 2 * x];
            if c <= 0.0 {
                continue;
            }
            let (mut s, mut ws) = (0f32, 0f32);
            for dy in -2i32..=2 {
                let yy = 2 * y as i32 + dy;
                if yy < 0 || yy >= h as i32 {
                    continue;
                }
                for dx in -2i32..=2 {
                    let xx = 2 * x as i32 + dx;
                    if xx < 0 || xx >= w as i32 {
                        continue;
                    }
                    let d = src[yy as usize * w + xx as usize];
                    if d <= 0.0 || (d - c).abs() > 0.09 {
                        continue;
                    }
                    let wt = k[(dy + 2) as usize] * k[(dx + 2) as usize];
                    s += wt * d;
                    ws += wt;
                }
            }
            row[x] = s / ws;
        }
    });
    out
}

fn make_level(d: &[f32], w: usize, h: usize, scale: f32) -> Level {
    let (f, cx, cy) = (F / scale, CX / scale, CY / scale);
    let mut v = vec![[0f32; 3]; w * h];
    v.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let z = d[y * w + x];
            if z > 0.0 {
                row[x] = [(x as f32 - cx) / f * z, (y as f32 - cy) / f * z, z];
            }
        }
    });
    let mut n = vec![[0f32; 3]; w * h];
    n.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if y == 0 || y == h - 1 {
            return;
        }
        for x in 1..w - 1 {
            let (l, r, u, dd, c) = (v[y * w + x - 1], v[y * w + x + 1], v[(y - 1) * w + x], v[(y + 1) * w + x], v[y * w + x]);
            if c[2] == 0.0 || l[2] == 0.0 || r[2] == 0.0 || u[2] == 0.0 || dd[2] == 0.0 {
                continue;
            }
            let lim = 0.05 * c[2];
            if (l[2] - r[2]).abs() > lim || (u[2] - dd[2]).abs() > lim {
                continue;
            }
            let mut nn = norm(cross(sub(r, l), sub(dd, u)));
            if dot(nn, c) > 0.0 {
                nn = mul(nn, -1.0);
            }
            row[x] = nn;
        }
    });
    Level { w, h, f, cx, cy, v, n }
}

/// 3x3 Gaussian blur of a brightness image (NaN-aware) and normalisation to mean 0.5,
/// which cancels the Kinect's auto-exposure changes between frames.
fn finish_gray(g: Vec<f32>) -> Option<Vec<f32>> {
    let mut out = vec![f32::NAN; W2 * H2];
    out.par_chunks_mut(W2).enumerate().for_each(|(y, row)| {
        for x in 0..W2 {
            if !g[y * W2 + x].is_finite() {
                continue;
            }
            let (mut s, mut ws) = (0f32, 0f32);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                    if xx < 0 || yy < 0 || xx >= W2 as i32 || yy >= H2 as i32 {
                        continue;
                    }
                    let v = g[yy as usize * W2 + xx as usize];
                    if v.is_finite() {
                        let wt = if dx == 0 && dy == 0 { 4.0 } else if dx == 0 || dy == 0 { 2.0 } else { 1.0 };
                        s += wt * v;
                        ws += wt;
                    }
                }
            }
            row[x] = s / ws;
        }
    });
    let (sum, n) = out.iter().filter(|v| v.is_finite()).fold((0f64, 0usize), |(s, n), &v| (s + v as f64, n + 1));
    if n < 2000 || sum <= 1e-6 {
        return None;
    }
    let k = (0.5 * n as f64 / sum) as f32;
    for v in out.iter_mut() {
        *v *= k;
    }
    Some(out)
}

/// `rgb`: colour seen by each full-resolution depth pixel (alpha 0 = none).
pub fn make_frame(depth: &[f32], rgb: Option<&[[u8; 4]]>) -> Frame {
    let gray = rgb.and_then(|rgb| {
        let mut g = vec![f32::NAN; W2 * H2];
        g.par_chunks_mut(W2).enumerate().for_each(|(y, row)| {
            for x in 0..W2 {
                let (mut sum, mut n) = (0f32, 0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let c = rgb[(2 * y + dy) * W + 2 * x + dx];
                    if c[3] != 0 {
                        sum += c[0] as f32 + c[1] as f32 + c[2] as f32;
                        n += 1;
                    }
                }
                if n == 4 {
                    row[x] = sum / (765.0 * 4.0);
                }
            }
        });
        finish_gray(g)
    });
    make_frame_with_gray(depth, gray)
}

/// Frame from depth plus an already half-resolution brightness image (recordings).
pub fn make_frame_gray(depth: &[f32], gray: Vec<f32>) -> Frame {
    let gray = if gray.iter().any(|v| v.is_finite()) { finish_gray(gray) } else { None };
    make_frame_with_gray(depth, gray)
}

/// Rebuild a frame from a stored 320x240 depth image (keyframes).
pub fn frame_from_half(d0: &[f32]) -> Frame {
    let d1 = pyr_down(d0, W2, H2);
    let d2 = pyr_down(&d1, W2 / 2, H2 / 2);
    let lv = vec![make_level(d0, W2, H2, 2.0), make_level(&d1, W2 / 2, H2 / 2, 4.0), make_level(&d2, W2 / 4, H2 / 4, 8.0)];
    Frame { lv, gray: None }
}

fn make_frame_with_gray(depth: &[f32], gray: Option<Vec<f32>>) -> Frame {
    let b = if tune("KS_NOBIL", 0.0) > 0.5 { depth.to_vec() } else { bilateral(depth) };
    let d0 = pyr_down(&b, W, H);
    let d1 = pyr_down(&d0, W2, H2);
    let d2 = pyr_down(&d1, W2 / 2, H2 / 2);
    let lv = vec![make_level(&d0, W2, H2, 2.0), make_level(&d1, W2 / 2, H2 / 2, 4.0), make_level(&d2, W2 / 4, H2 / 4, 8.0)];
    Frame { lv, gray }
}

impl Frame {
    /// Raw (unnormalised-looking) brightness for recording; normalised values are fine to replay.
    pub fn gray_for_record(&self) -> Option<&[f32]> {
        self.gray.as_deref()
    }
}

// ───────────────────────── maths helpers ─────────────────────────

pub fn rodrigues(w: [f64; 3]) -> [[f32; 3]; 3] {
    let th = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    if th < 1e-12 {
        return Pose::IDENTITY.r;
    }
    let k = [w[0] / th, w[1] / th, w[2] / th];
    let (s, c) = th.sin_cos();
    let v = 1.0 - c;
    let m = [
        [c + k[0] * k[0] * v, k[0] * k[1] * v - k[2] * s, k[0] * k[2] * v + k[1] * s],
        [k[1] * k[0] * v + k[2] * s, c + k[1] * k[1] * v, k[1] * k[2] * v - k[0] * s],
        [k[2] * k[0] * v - k[1] * s, k[2] * k[1] * v + k[0] * s, c + k[2] * k[2] * v],
    ];
    m.map(|r| r.map(|x| x as f32))
}

fn solve_n<const N: usize>(a: &[[f64; N]; N], b: &[f64; N]) -> Option<[f64; N]> {
    let mut l = [[0f64; N]; N];
    for i in 0..N {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 1e-15 {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0f64; N];
    for i in 0..N {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [0f64; N];
    for i in (0..N).rev() {
        let mut s = y[i];
        for k in i + 1..N {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    Some(x)
}

/// Eigen-decomposition of a symmetric 3x3 matrix (Jacobi). Eigenvectors are columns.
fn sym3_eigen(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-18 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// Rotate `p` (about its own centre) so it maps measured gravity `a` (camera) onto world gravity `g`.
pub fn align_gravity(p: &Pose, a: V3, g: V3) -> Pose {
    let v = p.rot(a);
    let axis = cross(v, g);
    let s = dot(axis, axis).sqrt();
    if s < 1e-6 {
        return *p;
    }
    let ang = s.atan2(dot(v, g)) as f64;
    let k = mul(axis, 1.0 / s);
    let q = Pose { r: rodrigues([k[0] as f64 * ang, k[1] as f64 * ang, k[2] as f64 * ang]), t: [0.0; 3] };
    let mut out = q.then(&Pose { r: p.r, t: [0.0; 3] });
    out.t = p.t;
    out
}

pub fn gravity_error(p: &Pose, a: V3, g: V3) -> f32 {
    dot(p.rot(a), g).clamp(-1.0, 1.0).acos()
}

fn exp_update(x: &[f64; 6], t: &Pose) -> Pose {
    let inc = Pose { r: rodrigues([x[0], x[1], x[2]]), t: [x[3] as f32, x[4] as f32, x[5] as f32] };
    let mut n = inc.then(t);
    n.orthonormalize();
    n
}

// ───────────────────────── alignment ─────────────────────────

/// Previous camera image, for the frame-to-frame photometric term.
#[derive(Clone)]
struct RefImage {
    gray: Vec<f32>,
    grad: Vec<[f32; 2]>,
    depth: Vec<f32>,
    pose: Pose,
}

impl RefImage {
    fn new(frame: &Frame, pose: Pose) -> Option<Self> {
        let gray = frame.gray.clone()?;
        let mut grad = vec![[f32::NAN; 2]; W2 * H2];
        grad.par_chunks_mut(W2).enumerate().for_each(|(y, row)| {
            if y == 0 || y == H2 - 1 {
                return;
            }
            for x in 1..W2 - 1 {
                let g = |dx: i32, dy: i32| gray[(y as i32 + dy) as usize * W2 + (x as i32 + dx) as usize];
                // Sobel / 8
                let gx = (g(1, -1) + 2.0 * g(1, 0) + g(1, 1) - g(-1, -1) - 2.0 * g(-1, 0) - g(-1, 1)) / 8.0;
                let gy = (g(-1, 1) + 2.0 * g(0, 1) + g(1, 1) - g(-1, -1) - 2.0 * g(0, -1) - g(1, -1)) / 8.0;
                if gx.is_finite() && gy.is_finite() {
                    row[x] = [gx, gy];
                }
            }
        });
        let depth = frame.lv[0].v.iter().map(|p| p[2]).collect();
        Some(Self { gray, grad, depth, pose })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quality {
    Good,
    Poor,
    Failed,
}

#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub inliers: f32,
    pub rms: f32,
    pub degenerate: bool,
    /// weakest / strongest measurable movement direction (0 = some direction unmeasurable)
    pub shape_ratio: f32,
    pub quality: Quality,
}

struct Eval {
    h: [[f64; 6]; 6],
    g: [f64; 6],
    cost: f64,
    n_in: f64,
    n_valid: f64,
    e2: f64,
}

struct Ctx<'a> {
    frame: &'a Frame,
    maps: &'a RayMaps,
    maps_pose: Pose,
    vol: &'a Volume,
    max_d: f32,
    grav: Option<(V3, V3)>,
    reference: Option<&'a RefImage>,
    /// largest believable move away from `maps_pose` (metres)
    max_jump: f32,
    /// scale of the matching distance thresholds (bigger = wider search)
    thr_scale: f32,
}

const LEVEL_THR: [f32; 3] = [0.06, 0.12, 0.25]; // max point distance per level (fine .. coarse)
const LEVEL_HUBER: [f64; 3] = [0.006, 0.012, 0.03];
fn normal_cos() -> f32 {
    tune("KS_NCOS", 0.8)
}

impl Ctx<'_> {
    /// `photo`: include the colour term (only used where the shape alone can't pin the camera).
    fn eval(&self, lvl: usize, t: &Pose, photo: bool) -> Eval {
        let lv = &self.frame.lv[lvl];
        let thr = LEVEL_THR[lvl] * self.thr_scale;
        let ncos = normal_cos();
        let hub = LEVEL_HUBER[lvl];
        let photo_w = if photo { tune("KS_PHOTO", 0.0) as f64 } else { 0.0 };
        // [0..21) H upper, [21..27) g, 27 cost, 28 n_in, 29 n_valid, 30 e2, 31..52 Hp, 52..58 gp, 58 cost_p, 59 n_p
        let acc = (0..lv.h)
            .into_par_iter()
            .map(|y| {
                let mut a = [0f64; 60];
                for x in 0..lv.w {
                    let i = y * lv.w + x;
                    let p = lv.v[i];
                    if p[2] <= 0.0 || p[2] > self.max_d {
                        continue;
                    }
                    let pw = t.apply(p);
                    if !self.vol.contains(pw) {
                        continue;
                    }
                    a[29] += 1.0;
                    let trunc_cost = hub * (thr as f64 - 0.5 * hub);
                    let pn = lv.n[i];
                    let pm = self.maps_pose.inv_apply(pw);
                    let mut matched = false;
                    if pm[2] > 0.1 && (pn[0] != 0.0 || pn[2] != 0.0) {
                        let uf = F2 * pm[0] / pm[2] + CX2 + 0.5;
                        let vf = F2 * pm[1] / pm[2] + CY2 + 0.5;
                        if uf >= 0.0 && vf >= 0.0 && uf < W2 as f32 && vf < H2 as f32 {
                            let j = vf as usize * W2 + uf as usize;
                            let q = self.maps.v[j];
                            if !q[0].is_nan() {
                                let nm = self.maps.n[j];
                                let diff = sub(pw, q);
                                if dot(diff, diff) <= thr * thr && dot(t.rot(pn), nm) >= ncos {
                                    matched = true;
                                    let e = dot(nm, diff) as f64;
                                    // Kinect v1 depth noise grows with distance (Nguyen 2012)
                                    let sz = 0.0012 + 0.0019 * ((p[2] - 0.4).max(0.0) as f64).powi(2);
                                    let wd = (0.0025 / sz).min(1.0);
                                    let hub = hub.max(1.5 * sz);
                                    let (hw, cost) = if e.abs() < hub { (1.0, 0.5 * e * e) } else { (hub / e.abs(), hub * (e.abs() - 0.5 * hub)) };
                                    let c = cross(pw, nm);
                                    let jv = [c[0] as f64, c[1] as f64, c[2] as f64, nm[0] as f64, nm[1] as f64, nm[2] as f64];
                                    let w = wd * hw;
                                    let mut k = 0;
                                    for r in 0..6 {
                                        for cc in r..6 {
                                            a[k] += w * jv[r] * jv[cc];
                                            k += 1;
                                        }
                                    }
                                    for r in 0..6 {
                                        a[21 + r] += w * jv[r] * e;
                                    }
                                    a[27] += wd * cost.min(trunc_cost);
                                    a[28] += 1.0;
                                    a[30] += (e / sz).powi(2);
                                }
                            }
                        }
                    }
                    if !matched {
                        a[27] += trunc_cost; // unmatched points count as bad fit
                    }

                    // photometric, frame to frame (levels 0 and 1)
                    if let (Some(r), Some(cur)) = (self.reference, self.frame.gray.as_ref()) {
                        if lvl <= 1 && photo_w > 0.0 {
                            // brightness of this point in the current image (level 0 coords)
                            let (u0, v0) = ((F2 * p[0] / p[2] + CX2).round(), (F2 * p[1] / p[2] + CY2).round());
                            if u0 < 0.0 || v0 < 0.0 || u0 >= W2 as f32 || v0 >= H2 as f32 {
                                continue;
                            }
                            let ic = cur[v0 as usize * W2 + u0 as usize];
                            let pr = r.pose.inv_apply(pw);
                            if !ic.is_finite() || pr[2] < 0.3 {
                                continue;
                            }
                            let u = F2 * pr[0] / pr[2] + CX2;
                            let v = F2 * pr[1] / pr[2] + CY2;
                            let (ui, vi) = (u.round(), v.round());
                            if ui < 1.0 || vi < 1.0 || ui >= (W2 - 1) as f32 || vi >= (H2 - 1) as f32 {
                                continue;
                            }
                            let j = vi as usize * W2 + ui as usize;
                            let g2 = r.grad[j];
                            let ir = r.gray[j];
                            if !ir.is_finite() || !g2[0].is_finite() || (r.depth[j] - pr[2]).abs() > 0.07 {
                                continue;
                            }
                            if (g2[0] * g2[0] + g2[1] * g2[1]).sqrt() < 0.01 {
                                continue;
                            }
                            let im = ir + g2[0] * (u - ui) + g2[1] * (v - vi);
                            let e = (im - ic) as f64;
                            let iz = 1.0 / pr[2];
                            let didq = [g2[0] * F2 * iz, g2[1] * F2 * iz, -(g2[0] * F2 * pr[0] + g2[1] * F2 * pr[1]) * iz * iz];
                            let gw = r.pose.rot(didq);
                            let c = cross(pw, gw);
                            let jp = [c[0] as f64, c[1] as f64, c[2] as f64, gw[0] as f64, gw[1] as f64, gw[2] as f64];
                            let hb = 0.05f64;
                            let (hw, cost) = if e.abs() < hb { (1.0, 0.5 * e * e) } else { (hb / e.abs(), hb * (e.abs() - 0.5 * hb)) };
                            let mut k = 0;
                            for rr in 0..6 {
                                for cc in rr..6 {
                                    a[31 + k] += hw * jp[rr] * jp[cc];
                                    k += 1;
                                }
                            }
                            for rr in 0..6 {
                                a[52 + rr] += hw * jp[rr] * e;
                            }
                            a[58] += cost;
                            a[59] += 1.0;
                        }
                    }
                }
                a
            })
            .reduce(|| [0f64; 60], |mut a, b| {
                for k in 0..60 {
                    a[k] += b[k];
                }
                a
            });

        let mut h = [[0f64; 6]; 6];
        let mut g = [0f64; 6];
        let ng = acc[29].max(1.0);
        let np = acc[59].max(1.0);
        let use_p = acc[59] > 200.0;
        let mut k = 0;
        for r in 0..6 {
            for c in r..6 {
                let v = acc[k] / ng + if use_p { photo_w * acc[31 + k] / np } else { 0.0 };
                h[r][c] = v;
                h[c][r] = v;
                k += 1;
            }
        }
        for r in 0..6 {
            g[r] = acc[21 + r] / ng + if use_p { photo_w * acc[52 + r] / np } else { 0.0 };
        }
        let mut cost = acc[27] / ng + if use_p { photo_w * acc[58] / np } else { 0.0 };
        // accelerometer: pitch and roll must agree with gravity
        if let Some((a, gw)) = self.grav {
            let v = t.rot(a);
            let res = sub(v, gw);
            let lam = tune("KS_GRAV", 0.002) as f64;
            let vv = [v[0] as f64, v[1] as f64, v[2] as f64];
            let n2 = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2];
            for i in 0..3 {
                for j in 0..3 {
                    h[i][j] += lam * ((if i == j { n2 } else { 0.0 }) - vv[i] * vv[j]);
                }
            }
            // d(res)/dω = -[v]x  ⇒  Jᵀ res = v × res
            let vxr = cross(v, res);
            for i in 0..3 {
                g[i] += lam * vxr[i] as f64;
            }
            cost += 0.5 * lam * dot(res, res) as f64;
        }
        Eval { h, g, cost, n_in: acc[28], n_valid: acc[29], e2: acc[30] }
    }

    /// Does the shape alone leave some direction of movement unmeasured?
    fn shape_is_weak(&self, lvl: usize, t: &Pose) -> bool {
        let e = self.eval(lvl, t, false);
        let h = e.h;
        let tb = [[h[3][3], h[3][4], h[3][5]], [h[4][3], h[4][4], h[4][5]], [h[5][3], h[5][4], h[5][5]]];
        let (ev, _) = sym3_eigen(tb);
        let emax = ev.iter().cloned().fold(0.0, f64::max).max(1e-12);
        ev.iter().any(|&v| v < emax * tune("KS_WEAK", 0.1) as f64)
    }

    /// Coarse-to-fine Levenberg-Marquardt from `init`.
    fn align(&self, init: &Pose) -> (Pose, Stats) {
        let mut t = *init;
        let mut degenerate = false;
        let mut shape_ratio = 1.0f32;
        let mut last = None;
        let ro = tune("KS_ROTONLY", 1.0) > 0.5;
        for (lvl, iters, rot_only) in [(2usize, 10, ro), (1, 8, false), (0, 8, false)] {
            let photo = self.reference.is_some() && !rot_only && self.shape_is_weak(lvl, &t);
            let mut cur = self.eval(lvl, &t, photo);
            let mut lam = 1e-4;
            for _ in 0..iters {
                if cur.n_in < 50.0 {
                    break;
                }
                let mut h = cur.h;
                for i in 0..6 {
                    h[i][i] += lam * h[i][i] + 1e-9;
                }
                let x: [f64; 6] = if rot_only {
                    let h3 = [[h[0][0], h[0][1], h[0][2]], [h[1][0], h[1][1], h[1][2]], [h[2][0], h[2][1], h[2][2]]];
                    match solve_n(&h3, &[-cur.g[0], -cur.g[1], -cur.g[2]]) {
                        Some(r) => [r[0], r[1], r[2], 0.0, 0.0, 0.0],
                        None => break,
                    }
                } else {
                    // directions of movement this view can't measure are held still
                    let tb = [[h[3][3], h[3][4], h[3][5]], [h[4][3], h[4][4], h[4][5]], [h[5][3], h[5][4], h[5][5]]];
                    let (ev, evec) = sym3_eigen(tb);
                    let emax = ev.iter().cloned().fold(0.0, f64::max).max(1e-12);
                    let mut weak = false;
                    for k in 0..3 {
                        if ev[k] < emax * tune("KS_DEGEN", 0.03) as f64 {
                            weak = true;
                            for i in 0..3 {
                                for j in 0..3 {
                                    h[3 + i][3 + j] += emax * 100.0 * evec[i][k] * evec[j][k];
                                }
                            }
                        }
                    }
                    if lvl == 0 {
                        degenerate = weak;
                        let emin = ev.iter().cloned().fold(f64::MAX, f64::min).max(0.0);
                        shape_ratio = (emin / emax) as f32;
                    }
                    match solve_n(&h, &cur.g.map(|v| -v)) {
                        Some(r) => r,
                        None => break,
                    }
                };
                let tn = exp_update(&x, &t);
                let next = self.eval(lvl, &tn, photo);
                if next.cost < cur.cost {
                    t = tn;
                    cur = next;
                    lam = (lam * 0.3).max(1e-7);
                    if x.iter().map(|v| v * v).sum::<f64>() < 1e-10 {
                        break;
                    }
                } else {
                    lam *= 10.0;
                    if lam > 1e3 {
                        break;
                    }
                }
            }
            last = Some(cur);
        }
        let e = last.unwrap();
        let inliers = (e.n_in / e.n_valid.max(1.0)) as f32;
        // residual in units of the expected sensor noise
        let rms = (e.e2 / e.n_in.max(1.0)).sqrt() as f32;
        let mut quality = if inliers >= tune("KS_GINL", 0.3) && rms < tune("KS_GOOD", 5.0) {
            Quality::Good
        } else if inliers >= 0.2 && rms < 8.0 {
            Quality::Poor
        } else {
            Quality::Failed
        };
        // sanity: no teleporting, and gravity must agree
        let dt = sub(t.t, self.maps_pose.t);
        if dot(dt, dt) > self.max_jump * self.max_jump || t.angle_to(&self.maps_pose) > 0.6 * self.max_jump / 0.3 {
            quality = Quality::Failed;
        }
        if let Some((a, g)) = self.grav {
            if gravity_error(&t, a, g) > 10f32.to_radians() {
                quality = Quality::Failed;
            }
        }
        if debug_on() {
            eprintln!("align: inliers {inliers:.2} noise-rms {:.2} move {:.0}mm {:?} degen {degenerate}", rms, dot(dt, dt).sqrt() * 1000.0, quality);
        }
        (t, Stats { inliers, rms, degenerate, shape_ratio, quality })
    }
}

// ───────────────────────── tracker ─────────────────────────

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum TrackState {
    /// Tracked; `fuse` = confident enough to add this frame to the map.
    Ok { fuse: bool },
    /// Too little usable depth (too close to something, or pointing at nothing).
    NoDepth,
    /// Couldn't match the map.
    Lost,
}

/// Small depth thumbnail used to recognise places.
#[derive(Clone)]
struct Keyframe {
    thumb: Vec<f32>,
    pose: Pose,
    /// 320x240 depth in mm, for loop-closure checks
    depth: Vec<u16>,
    frame_no: u64,
}

const TW: usize = 40;
const TH: usize = 30;

pub fn thumbnail(frame: &Frame) -> Vec<f32> {
    let lv = &frame.lv[2]; // 80x60
    let mut t = vec![0f32; TW * TH];
    for y in 0..TH {
        for x in 0..TW {
            let (mut s, mut n) = (0f32, 0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let z = lv.v[(2 * y + dy) * lv.w + 2 * x + dx][2];
                if z > 0.0 {
                    s += z;
                    n += 1;
                }
            }
            if n > 0 {
                t[y * TW + x] = s / n as f32;
            }
        }
    }
    t
}

pub fn thumb_dist(a: &[f32], b: &[f32]) -> f32 {
    let (mut s, mut n) = (0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        match (*x > 0.0, *y > 0.0) {
            (true, true) => {
                s += (x - y).abs().min(0.3);
                n += 1.0;
            }
            (false, false) => {}
            _ => {
                s += 0.3;
                n += 1.0;
            }
        }
    }
    if n < 50.0 {
        f32::MAX
    } else {
        s / n
    }
}

#[derive(Clone)]
pub struct Tracker {
    /// frames seen so far
    frame_no: u64,
    /// a drift correction seen once, waiting for a second check to confirm it
    pending: Option<Pose>,
    /// last live drift correction (cm) and when (frame number)
    pub snapped: Option<(f32, u64)>,
    pub pose: Pose,
    /// How much the last tracked frame should count when fused (1..=FULL).
    pub fuse_weight: u16,
    vel: Pose,
    pub lost_for: u32,
    pub degenerate: bool,
    pub last: Option<Stats>,
    pub maps: RayMaps,
    maps_pose: Pose,
    reference: Option<RefImage>,
    keyframes: Vec<Keyframe>,
    since_key: u32,
    hold: u32,
}

impl Tracker {
    pub fn new(pose: Pose) -> Self {
        Self {
            frame_no: 0,
            pending: None,
            snapped: None,
            pose,
            fuse_weight: FULL,
            vel: Pose::IDENTITY,
            lost_for: 0,
            degenerate: false,
            last: None,
            maps: RayMaps::new(W2, H2),
            maps_pose: pose,
            reference: None,
            keyframes: Vec::new(),
            since_key: 0,
            hold: 0,
        }
    }

    pub fn frames(&self) -> u64 {
        self.frame_no
    }

    /// Panorama sweep: the motor only tilts, so the pose has ONE unknown - the tilt angle.
    /// Search for the angle that best fits the map (nothing can slide sideways), starting from
    /// the accelerometer's estimate. `make` turns an angle into a camera pose.
    pub fn refine_tilt(&mut self, frame: &Frame, vol: &Volume, max_d: f32, delta0: f32, make: &dyn Fn(f32) -> Pose) -> f32 {
        self.pose = make(delta0);
        self.refresh(vol);
        let ctx = Ctx { frame, maps: &self.maps, maps_pose: self.maps_pose, vol, max_d, grav: None, reference: None, max_jump: 1.0, thr_scale: 1.0 };
        let cost = |lvl: usize, d: f32| {
            let e = ctx.eval(lvl, &make(d), false);
            if e.n_in < 300.0 {
                f64::MAX
            } else {
                e.cost
            }
        };
        let mut best = delta0;
        // coarse: +-4 degrees in 0.25 degree steps, then fine: +-0.3 in 0.03
        for (lvl, half, step) in [(1usize, 4.0f32, 0.25f32), (0, 0.3, 0.03)] {
            let centre = best;
            let mut best_c = f64::MAX;
            let n = (half / step).round() as i32;
            for k in -n..=n {
                let d = centre + (k as f32 * step).to_radians();
                let c = cost(lvl, d);
                if c < best_c {
                    best_c = c;
                    best = d;
                }
            }
        }
        if debug_on() {
            eprintln!("refine_tilt: accel {:+.2} -> map {:+.2} deg", delta0.to_degrees(), best.to_degrees());
        }
        best
    }

    /// Put the camera at a known pose (panorama sweep: the motor's tilt is measured exactly).
    pub fn seed(&mut self, pose: Pose, vol: &Volume) {
        self.pose = pose;
        self.vel = Pose::IDENTITY;
        self.lost_for = 0;
        self.pending = None;
        self.refresh(vol);
    }

    /// Re-render the model view at the current pose (e.g. after a sensor reconnect).
    pub fn refresh(&mut self, vol: &Volume) {
        vol.raycast(&self.pose, F2, CX2, CY2, &mut self.maps);
        self.maps_pose = self.pose;
    }

    /// Call after fusing (or not) a tracked frame: refresh the model view and the photometric reference.
    pub fn update_model(&mut self, vol: &Volume, frame: &Frame) {
        let t0 = std::time::Instant::now();
        let guide: Vec<f32> = frame.lv[0].v.iter().map(|p| p[2]).collect();
        vol.raycast_guided(&self.pose, F2, CX2, CY2, &mut self.maps, Some(&guide));
        if tune("KS_TIME", 0.0) > 0.5 {
            eprintln!("RAYCAST {:.1}", t0.elapsed().as_secs_f32() * 1000.0);
        }
        self.maps_pose = self.pose;
        self.reference = RefImage::new(frame, self.pose);
        // remember distinct views for relocalisation
        self.since_key += 1;
        if self.lost_for == 0 && self.last.map_or(true, |s| s.quality == Quality::Good) && self.since_key >= 5 {
            let th = thumbnail(frame);
            let novel = self.keyframes.iter().all(|k| thumb_dist(&k.thumb, &th) > 0.06);
            if novel && self.keyframes.len() < 800 {
                let depth = frame.lv[0].v.iter().map(|p| (p[2] * 1000.0) as u16).collect();
                self.keyframes.push(Keyframe { thumb: th, pose: self.pose, depth, frame_no: self.frame_no });
                self.since_key = 0;
            }
        }
    }

    /// Track one frame. Returns whether it was tracked and whether to fuse it.
    /// Live loop closure: is this a place we saw long ago, and does the map disagree with where
    /// we think we are? Returns the corrected pose once two checks in a row agree.
    fn check_loop(&mut self, frame: &Frame, grav: Option<(V3, V3)>) -> Option<Pose> {
        if self.frame_no % 15 != 0 {
            return None;
        }
        let th = thumbnail(frame);
        let pj = self.pose;
        let mut cands: Vec<(f32, usize)> = self
            .keyframes
            .iter()
            .enumerate()
            .filter(|(_, k)| self.frame_no - k.frame_no > 150)
            // recognise by appearance only: after a big drift the tracked position can't be trusted
            .filter(|(_, k)| {
                let d = sub(k.pose.t, pj.t);
                dot(d, d) < 4.0 * 4.0
            })
            .map(|(i, k)| (thumb_dist(&k.thumb, &th), i))
            .filter(|c| c.0 < 0.15)
            .collect();
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut found: Option<Pose> = None;
        for &(_, i) in cands.iter().take(3) {
            let kf = &self.keyframes[i];
            let d: Vec<f32> = kf.depth.iter().map(|&v| v as f32 / 1000.0).collect();
            let fk = frame_from_half(&d);
            let mut best: Option<(Pose, Stats)> = None;
            for init in [pj, kf.pose] {
                let (p, s) = align_frames(&fk, &kf.pose, frame, &init);
                if best.as_ref().map_or(true, |b| s.inliers > b.1.inliers) {
                    best = Some((p, s));
                }
            }
            let (p, s) = best.unwrap();
            // gravity pins tilt: a true match can only differ in heading and position
            let tilt_ok = grav.map_or(true, |(a, g)| gravity_error(&p, a, g) < 4f32.to_radians());
            if s.quality == Quality::Good && s.inliers > 0.55 && s.shape_ratio > 0.1 && tilt_ok {
                if debug_on() {
                    eprintln!("loopcheck matched keyframe from frame {}", kf.frame_no);
                }
                found = Some(p);
                break;
            }
        }
        if debug_on() {
            eprintln!("loopcheck frame {} cands {} found {}", self.frame_no, cands.len(), found.map_or("-".to_string(), |p| format!("{:.1}cm", dot(sub(p.t, pj.t), sub(p.t, pj.t)).sqrt() * 100.0)));
        }
        let Some(p) = found else { return None };
        let dt = sub(p.t, pj.t);
        if dot(dt, dt).sqrt() < 0.03 && p.angle_to(&pj) < 0.03 {
            self.pending = None; // the map agrees: no drift
            return None;
        }
        // correction in world space; confirm it with a second, independent check
        let c = p.then(&pj.inverse());
        if debug_on() {
            eprintln!("loopcheck correction t {:.3} {:.3} {:.3} rot {:.2}deg", c.t[0], c.t[1], c.t[2], c.angle_to(&Pose::IDENTITY).to_degrees());
        }
        if let Some(prev) = self.pending.take() {
            let diff = c.then(&prev.inverse());
            if dot(diff.t, diff.t).sqrt() < 0.05 && diff.angle_to(&Pose::IDENTITY) < 0.06 {
                return Some(c.then(&self.pose));
            }
        }
        self.pending = Some(c);
        None
    }

    pub fn track(&mut self, frame: &Frame, vol: &Volume, max_d: f32, grav: Option<(V3, V3)>) -> TrackState {
        self.frame_no += 1;
        let usable = frame.lv[0].v.iter().filter(|p| p[2] > 0.0 && p[2] <= max_d && vol.contains(self.pose.apply(**p))).count();
        if usable < 2500 {
            self.lost_for += 1;
            self.vel = Pose::IDENTITY;
            return TrackState::NoDepth;
        }
        let align_g = |p: Pose| match grav {
            Some((a, g)) => align_gravity(&p, a, g),
            None => p,
        };
        let ctx = Ctx { frame, maps: &self.maps, maps_pose: self.maps_pose, vol, max_d, grav, reference: self.reference.as_ref(), max_jump: 0.3, thr_scale: tune("KS_THR", 0.6) };

        // normal case: start from the last pose, keep turning the way we were turning
        let mut result = None;
        if self.lost_for == 0 {
            let turn = Pose { r: self.vel.r, t: [0.0; 3] };
            let (p, s) = ctx.align(&align_g(self.pose.then(&turn)));
            if s.quality != Quality::Failed {
                result = Some((p, s));
            } else {
                let (p2, s2) = ctx.align(&align_g(self.pose));
                if s2.quality != Quality::Failed {
                    result = Some((p2, s2));
                }
            }
        }

        // lost: try where we were, then the most similar remembered views
        if result.is_none() && (self.lost_for % 3 == 0 || self.lost_for < 4) {
            let th = thumbnail(frame);
            let mut cands: Vec<(f32, Pose)> = self.keyframes.iter().map(|k| (thumb_dist(&k.thumb, &th), k.pose)).collect();
            cands.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut tries: Vec<Pose> = vec![self.pose];
            tries.extend(cands.iter().take(4).filter(|c| c.0 < 0.12).map(|c| c.1));
            let mut tmp = RayMaps::new(W2, H2);
            for c in tries {
                let c = align_g(c);
                vol.raycast(&c, F2, CX2, CY2, &mut tmp);
                let cctx = Ctx { frame, maps: &tmp, maps_pose: c, vol, max_d, grav, reference: None, max_jump: 0.3, thr_scale: tune("KS_THR", 0.6) };
                let (p, s) = cctx.align(&c);
                // a flat wall matches any flat wall: only trust distinctive, strong matches
                if s.quality == Quality::Good && s.inliers > 0.65 && !s.degenerate {
                    if debug_on() {
                        eprintln!("relocalised");
                    }
                    self.hold = 15; // make sure we're really back before fusing again
                    result = Some((p, s));
                    break;
                }
            }
        }

        match result {
            Some((p, s)) => {
                self.vel = if self.lost_for == 0 { self.pose.inverse().then(&p) } else { Pose::IDENTITY };
                self.pose = p;
                self.lost_for = 0;
                self.degenerate = s.degenerate;
                self.last = Some(s);
                let good = s.quality == Quality::Good;
                if good && self.hold > 0 {
                    self.hold -= 1;
                }
                // ambiguous views (a blank wall) may have slid unnoticed: they still build new
                // areas, but at a small weight so they can't smear what confident frames got right
                let k = (s.shape_ratio / tune("KS_WREF", 0.1)).clamp(1.0 / FULL as f32, 1.0);
                self.fuse_weight = ((k * FULL as f32).round() as u16).max(1);
                // live loop closure: snap back if we've drifted relative to an earlier visit
                if good {
                    if let Some(fixed) = self.check_loop(frame, grav) {
                        let d = sub(fixed.t, self.pose.t);
                        self.snapped = Some((dot(d, d).sqrt() * 100.0, self.frame_no));
                        if debug_on() {
                            eprintln!("live loop closure: snapped {:.1} cm", dot(d, d).sqrt() * 100.0);
                        }
                        self.pose = fixed;
                        self.vel = Pose::IDENTITY;
                        self.hold = 3;
                        self.fuse_weight = 1; // marks the jump as untrusted for Auto-fix
                        return TrackState::Ok { fuse: false };
                    }
                }
                TrackState::Ok { fuse: good && self.hold == 0 }
            }
            None => {
                self.lost_for += 1;
                self.vel = Pose::IDENTITY;
                TrackState::Lost
            }
        }
    }
}

/// Align `frame` to another recorded frame `model` (seen from `model_pose`), starting at `init`.
/// Used to verify loop closures: "is this the same place I saw earlier?"
pub fn align_frames(model: &Frame, model_pose: &Pose, frame: &Frame, init: &Pose) -> (Pose, Stats) {
    let mut maps = RayMaps::new(W2, H2);
    let lv = &model.lv[0];
    for i in 0..W2 * H2 {
        let (p, n) = (lv.v[i], lv.n[i]);
        if p[2] > 0.0 && (n[0] != 0.0 || n[1] != 0.0 || n[2] != 0.0) {
            maps.v[i] = model_pose.apply(p);
            maps.n[i] = model_pose.rot(n);
        }
    }
    let vol = Volume::new_room(0.05); // unbounded: every point counts
    let ctx = Ctx { frame, maps: &maps, maps_pose: *model_pose, vol: &vol, max_d: 4.0, grav: None, reference: None, max_jump: 1.2, thr_scale: 1.6 };
    ctx.align(init)
}
