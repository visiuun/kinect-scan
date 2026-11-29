//! Auto-fix: global drift correction after scanning (the idea behind BundleFusion / ElasticFusion).
//!
//! 1. Read the recorded scan (or re-track it, for old recordings) and pick keyframes.
//! 2. Loop closure: find keyframes that revisit a place seen much earlier, and verify each
//!    candidate with ICP between the two raw frames (strict: distinctive, strong matches only).
//! 3. Pose graph: solve for keyframe poses that agree with the frame-to-frame tracking AND the
//!    loop closures. Stretches that were tracked poorly (blank walls) are allowed to bend most.
//! 4. Rebuild the map from the raw frames with the corrected camera path.

use crate::fusion::*;
use crate::record::{Reader, RecFrame};
use crate::track::*;
use std::path::Path;

// ───────────────────────── f64 rigid transforms ─────────────────────────

#[derive(Clone, Copy, Debug)]
struct P64 {
    r: [[f64; 3]; 3],
    t: [f64; 3],
}

impl P64 {
    fn from(p: &Pose) -> Self {
        P64 { r: p.r.map(|row| row.map(|v| v as f64)), t: p.t.map(|v| v as f64) }
    }
    fn to32(&self) -> Pose {
        let mut p = Pose { r: self.r.map(|row| row.map(|v| v as f32)), t: self.t.map(|v| v as f32) };
        p.orthonormalize();
        p
    }
    fn mul(&self, b: &P64) -> P64 {
        let mut r = [[0f64; 3]; 3];
        let mut t = self.t;
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| self.r[i][k] * b.r[k][j]).sum();
            }
            t[i] += (0..3).map(|k| self.r[i][k] * b.t[k]).sum::<f64>();
        }
        P64 { r, t }
    }
    fn inv(&self) -> P64 {
        let mut r = [[0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.r[j][i];
            }
        }
        let t = [0, 1, 2].map(|i| -(0..3).map(|k| r[i][k] * self.t[k]).sum::<f64>());
        P64 { r, t }
    }
}

fn exp6(x: &[f64; 6]) -> P64 {
    let w = [x[0], x[1], x[2]];
    let th = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    let mut r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if th > 1e-12 {
        let k = [w[0] / th, w[1] / th, w[2] / th];
        let (s, c) = th.sin_cos();
        let v = 1.0 - c;
        r = [
            [c + k[0] * k[0] * v, k[0] * k[1] * v - k[2] * s, k[0] * k[2] * v + k[1] * s],
            [k[1] * k[0] * v + k[2] * s, c + k[1] * k[1] * v, k[1] * k[2] * v - k[0] * s],
            [k[2] * k[0] * v - k[1] * s, k[2] * k[1] * v + k[0] * s, c + k[2] * k[2] * v],
        ];
    }
    P64 { r, t: [x[3], x[4], x[5]] }
}

fn log6(p: &P64) -> [f64; 6] {
    let r = &p.r;
    let c = ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    let th = c.acos();
    let v = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let k = if th < 1e-9 { 0.5 } else { th / (2.0 * th.sin()) };
    [v[0] * k, v[1] * k, v[2] * k, p.t[0], p.t[1], p.t[2]]
}

/// Edge residual: how far Pi⁻¹·Pj is from the measured relative pose z.
fn edge_err(pi: &P64, pj: &P64, z_inv: &P64) -> [f64; 6] {
    log6(&z_inv.mul(&pi.inv().mul(pj)))
}

struct Edge {
    i: usize,
    j: usize,
    z_inv: P64,
    w: f64,
    is_loop: bool,
}

fn cholesky_solve(a: &mut Vec<f64>, b: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= a[j * n + k] * a[j * n + k];
        }
        if s <= 1e-15 {
            return false;
        }
        let d = s.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    true
}

/// Gauss-Newton pose-graph optimisation (node 0 fixed). Loop edges use a Cauchy kernel so a
/// wrong loop closure can't wreck the result.
fn optimise(nodes: &mut [P64], edges: &[Edge]) {
    let n = nodes.len();
    let dim = 6 * n;
    for _ in 0..12 {
        let mut h = vec![0f64; dim * dim];
        let mut b = vec![0f64; dim];
        for e in edges {
            let e0 = edge_err(&nodes[e.i], &nodes[e.j], &e.z_inv);
            let norm = e0.iter().map(|v| v * v).sum::<f64>().sqrt();
            let w = if e.is_loop { e.w / (1.0 + (norm / 0.5).powi(2)) } else { e.w };
            let mut ji = [[0f64; 6]; 6];
            let mut jj = [[0f64; 6]; 6];
            let eps = 1e-6;
            for d in 0..6 {
                let mut x = [0f64; 6];
                x[d] = eps;
                let pi = exp6(&x).mul(&nodes[e.i]);
                let pj = exp6(&x).mul(&nodes[e.j]);
                let ei = edge_err(&pi, &nodes[e.j], &e.z_inv);
                let ej = edge_err(&nodes[e.i], &pj, &e.z_inv);
                for r in 0..6 {
                    ji[r][d] = (ei[r] - e0[r]) / eps;
                    jj[r][d] = (ej[r] - e0[r]) / eps;
                }
            }
            let blocks = [(e.i, &ji), (e.j, &jj)];
            for &(a, ja) in &blocks {
                for &(c, jc) in &blocks {
                    for r in 0..6 {
                        for s in 0..6 {
                            let v: f64 = (0..6).map(|k| ja[k][r] * jc[k][s]).sum();
                            h[(6 * a + r) * dim + 6 * c + s] += w * v;
                        }
                    }
                }
                for r in 0..6 {
                    b[6 * a + r] += w * (0..6).map(|k| ja[k][r] * e0[k]).sum::<f64>();
                }
            }
        }
        for d in 0..dim {
            h[d * dim + d] += if d < 6 { 1e8 } else { 1e-6 };
        }
        let mut x: Vec<f64> = b.iter().map(|v| -v).collect();
        if !cholesky_solve(&mut h, &mut x, dim) {
            return;
        }
        let mut step = 0f64;
        for k in 1..n {
            let dx: [f64; 6] = std::array::from_fn(|d| x[6 * k + d]);
            step = step.max(dx.iter().map(|v| v.abs()).fold(0.0, f64::max));
            nodes[k] = exp6(&dx).mul(&nodes[k]);
        }
        if step < 1e-6 {
            break;
        }
    }
}

// ───────────────────────── pipeline ─────────────────────────

struct Key {
    idx: usize,
    pose: Pose,
    depth: Vec<u16>,
    thumb: Vec<f32>,
    /// weakest fuse weight since the previous keyframe (how trustworthy the tracking was)
    trust: f32,
    /// measured gravity (camera space)
    grav: Option<V3>,
}

pub struct Report {
    pub frames: usize,
    pub keyframes: usize,
    pub loops: usize,
    pub max_shift_cm: f32,
}

fn to_u16(d: &[f32]) -> Vec<u16> {
    d.iter().map(|&m| (m * 1000.0) as u16).collect()
}
fn to_f32(d: &[u16]) -> Vec<f32> {
    d.iter().map(|&v| v as f32 / 1000.0).collect()
}

/// Logical frame list of a recording (rewinds from Undo are applied): (raw index, pose, weight).
fn read_path(path: &Path, template: &Volume, progress: &(dyn Fn(f32, String) + Sync), keys: &mut Vec<Key>) -> Result<(Vec<(usize, Option<Pose>, u16)>, Option<V3>), String> {
    let reader = Reader::open(path).map_err(|e| e.to_string())?;
    let has_poses = reader.has_poses();
    let max_d = if template.is_room() { 4.0 } else { 4.5 };
    let mut out: Vec<(usize, Option<Pose>, u16)> = Vec::new();
    // re-tracking for old recordings without a stored path
    let mut vol = template.empty_like();
    let mut tr = Tracker::new(Pose::IDENTITY);
    let mut grav_world: Option<V3> = None;
    let mut fused = 0usize;
    let mut last_key: Option<(usize, Pose)> = None;
    let mut min_w_since_key = FULL as f32;
    for (raw, f) in reader.enumerate() {
        let RecFrame { depth, gray, grav, pose, weight } = f;
        if weight == u16::MAX {
            // Undo marker: forget everything after frame n
            let n = grav.map(|g| g[0] as usize).unwrap_or(out.len()).min(out.len());
            out.truncate(n);
            keys.retain(|k| k.idx < n);
            last_key = keys.last().map(|k| (k.idx, k.pose));
            continue;
        }
        let k = out.len();
        let (pose, weight) = if has_poses {
            (pose, weight)
        } else {
            let frame = make_frame_gray(&depth, gray);
            if grav_world.is_none() {
                grav_world = grav;
            }
            let g = match (grav, grav_world) {
                (Some(a), Some(w)) if fused > 0 => Some((a, w)),
                _ => None,
            };
            let st = if fused == 0 { TrackState::Ok { fuse: true } } else { tr.track(&frame, &vol, max_d, g) };
            match st {
                TrackState::Ok { fuse } => {
                    let w = if fused == 0 { FULL } else { tr.fuse_weight };
                    if fuse {
                        vol.allocate(&depth, &tr.pose, max_d);
                        vol.integrate(&depth, None, &tr.pose, max_d, w);
                        fused += 1;
                    }
                    tr.update_model(&vol, &frame);
                    (Some(tr.pose), if fuse { w } else { 0 })
                }
                _ => (None, 0),
            }
        };
        // test hook: inject a slow downward drift (what a bad live run looks like)
        let pose = pose.map(|mut p| {
            let drift = tune("KS_DRIFT", 0.0);
            if drift != 0.0 && k > 1000 {
                p.t[1] += drift * ((k - 1000) as f32 / 500.0).min(1.0);
            }
            p
        });
        if let Some(p) = pose {
            if grav_world.is_none() {
                grav_world = grav.map(|g| p.rot(g));
            }
            if weight > 0 {
                min_w_since_key = min_w_since_key.min(weight as f32);
            }
            let moved = last_key.map_or(true, |(i, q)| {
                let d = sub(p.t, q.t);
                k - i >= 30 || (k - i >= 6 && (dot(d, d) > 0.08 * 0.08 || p.angle_to(&q) > 0.12))
            });
            if weight >= FULL / 2 && moved {
                let frame = make_frame(&depth, None);
                keys.push(Key { idx: k, pose: p, depth: to_u16(&depth), thumb: thumbnail(&frame), trust: min_w_since_key / FULL as f32, grav });
                last_key = Some((k, p));
                min_w_since_key = FULL as f32;
            }
        }
        if debug_on() {
            if let Some(p) = pose {
                eprintln!("readpath {k}: pos {:.3} {:.3} {:.3}", p.t[0], p.t[1], p.t[2]);
            }
        }
        out.push((raw, pose, weight));
        if raw % 30 == 0 {
            progress(0.05, format!("Reading scan - {} frames, {} keyframes", raw, keys.len()));
        }
    }
    Ok((out, grav_world))
}

/// Run the whole Auto-fix. Returns the rebuilt map, the corrected latest camera pose and a report.
pub fn auto_fix(path: &Path, template: &Volume, progress: &(dyn Fn(f32, String) + Sync)) -> Result<(Volume, Pose, Report), String> {
    let mut keys: Vec<Key> = Vec::new();
    let (frames, _grav) = read_path(path, template, progress, &mut keys)?;
    // world gravity, from the first keyframe that has a reading
    let g_world = keys.iter().find_map(|k| k.grav.map(|a| k.pose.rot(a)));
    if keys.len() < 3 {
        return Err("Scan too short to fix.".into());
    }
    // keep the pose graph small enough to solve quickly
    while keys.len() > 260 {
        let mut i = 1;
        while i < keys.len() - 1 {
            let t = keys[i].trust.min(keys[i + 1].trust);
            keys[i + 1].trust = t;
            keys.remove(i);
            i += 1;
        }
    }

    // ── loop closures ──
    let mut edges: Vec<Edge> = Vec::new();
    for j in 1..keys.len() {
        let z = P64::from(&keys[j - 1].pose).inv().mul(&P64::from(&keys[j].pose));
        // poorly tracked stretches (blank walls) may bend more
        let w = (keys[j].trust as f64).clamp(0.05, 1.0);
        edges.push(Edge { i: j - 1, j, z_inv: z.inv(), w, is_loop: false });
    }
    let mut loops = 0;
    let n = keys.len();
    for j in 0..n {
        if j % 5 == 0 {
            progress(0.15 + 0.5 * j as f32 / n as f32, format!("Looking for places you came back to - {} found", loops));
        }
        let pj = keys[j].pose;
        if debug_on() && keys[j].idx > 1975 && keys[j].idx < 1995 {
            for i in 0..j {
                if keys[i].idx < 120 {
                    let d = sub(keys[i].pose.t, pj.t);
                    eprintln!("dbg {} vs {}: dist {:.2} ang {:.2} thumb {:.3}", keys[j].idx, keys[i].idx, dot(d, d).sqrt(), keys[i].pose.angle_to(&pj), thumb_dist(&keys[i].thumb, &keys[j].thumb));
                }
            }
        }
        let mut cands: Vec<(f32, usize)> = (0..j)
            .filter(|&i| keys[j].idx - keys[i].idx >= 150)
            .filter(|&i| {
                let d = sub(keys[i].pose.t, pj.t);
                dot(d, d) < 4.0 * 4.0
            })
            .map(|i| (thumb_dist(&keys[i].thumb, &keys[j].thumb), i))
            .filter(|c| c.0 < 0.2)
            .collect();
        let grav_j = keys[j].grav;
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        if debug_on() && keys[j].idx > 1900 {
            eprintln!("fixkey {} cands {}", keys[j].idx, cands.len());
        }
        if cands.is_empty() {
            continue;
        }
        let fj = make_frame(&to_f32(&keys[j].depth), None);
        for &(_, i) in cands.iter().take(4) {
            let fi = make_frame(&to_f32(&keys[i].depth), None);
            // start from the (possibly drifted) tracked pose, and from "same spot as back then"
            let mut best: Option<(Pose, Stats)> = None;
            for init in [pj, keys[i].pose] {
                let (p, s) = align_frames(&fi, &keys[i].pose, &fj, &init);
                if best.as_ref().map_or(true, |b| s.inliers > b.1.inliers) {
                    best = Some((p, s));
                }
            }
            let (p, s) = best.unwrap();
            if debug_on() && keys[j].idx > 1900 {
                let d = sub(p.t, pj.t);
                eprintln!("fixcand {} vs {}: {:?} inl {:.2} ratio {:.3} shift {:.0}cm", keys[j].idx, keys[i].idx, s.quality, s.inliers, s.shape_ratio, dot(d, d).sqrt() * 100.0);
            }
            // gravity pins tilt: a true match can only differ in heading and position
            let tilt_ok = match (grav_j, g_world) {
                (Some(a), Some(g)) => gravity_error(&p, a, g) < 4f32.to_radians(),
                _ => true,
            };
            if s.quality == Quality::Good && s.inliers > 0.5 && s.shape_ratio > 0.08 && tilt_ok {
                let z = P64::from(&keys[i].pose).inv().mul(&P64::from(&p));
                edges.push(Edge { i, j, z_inv: z.inv(), w: 1.0, is_loop: true });
                loops += 1;
                break;
            }
        }
    }

    // ── pairwise consistency: a loop closure only counts if another nearby one agrees ──
    {
        let odo = |a: usize, b: usize| P64::from(&keys[a].pose).inv().mul(&P64::from(&keys[b].pose));
        let loop_idx: Vec<usize> = (0..edges.len()).filter(|&k| edges[k].is_loop).collect();
        let mut keep = vec![false; edges.len()];
        for (x, &a) in loop_idx.iter().enumerate() {
            for &b in loop_idx.iter().skip(x + 1) {
                let (ea, eb) = (&edges[a], &edges[b]);
                let near = |p: usize, q: usize| keys[p].idx.abs_diff(keys[q].idx) <= 300;
                if !(near(ea.j, eb.j) && near(ea.i, eb.i)) {
                    continue;
                }
                // cycle i -> j (loop a) -> j' (tracking) -> i' (loop b, reversed) -> i (tracking)
                let za = ea.z_inv.inv();
                let zb = eb.z_inv.inv();
                let m = za.mul(&odo(ea.j, eb.j)).mul(&zb.inv()).mul(&odo(eb.i, ea.i));
                let r = log6(&m);
                let (dt, dr) = ((r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt(), (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt());
                if dt < 0.06 && dr < 0.06 {
                    keep[a] = true;
                    keep[b] = true;
                }
            }
        }
        let before_n = loops;
        let mut k = 0;
        edges.retain(|e| {
            let ok = !e.is_loop || keep[k];
            k += 1;
            ok
        });
        loops = edges.iter().filter(|e| e.is_loop).count();
        if debug_on() {
            eprintln!("consistent loops: {loops} of {before_n}");
        }
    }

    // ── pose graph ──
    progress(0.7, format!("Straightening the camera path ({loops} loop closures)"));
    let before: Vec<P64> = keys.iter().map(|k| P64::from(&k.pose)).collect();
    let mut after = before.clone();
    if loops > 0 {
        // optimise, then drop loop closures that disagree with everything else, and repeat
        for _round in 0..4 {
            after = before.clone();
            optimise(&mut after, &edges);
            let mut worst: Option<(usize, f64)> = None;
            for (k, e) in edges.iter().enumerate().filter(|(_, e)| e.is_loop) {
                let r = edge_err(&after[e.i], &after[e.j], &e.z_inv);
                let bad = (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt() / 0.05 + (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() / 0.04;
                if bad > 1.0 && worst.map_or(true, |w| bad > w.1) {
                    worst = Some((k, bad));
                }
            }
            match worst {
                Some((k, _)) => {
                    if debug_on() {
                        eprintln!("dropping inconsistent loop {} -> {}", keys[edges[k].i].idx, keys[edges[k].j].idx);
                    }
                    edges.remove(k);
                    loops -= 1;
                }
                None => break,
            }
        }
        if loops == 0 {
            after = before.clone();
        }
    }
    let corr: Vec<[f64; 6]> = before.iter().zip(&after).map(|(b, a)| log6(&a.mul(&b.inv()))).collect();
    if debug_on() {
        for (k, c) in keys.iter().zip(&corr) {
            eprintln!("CORR {} {:.3} {:.3} {:.3} rot {:.2}deg", k.idx, c[3], c[4], c[5], (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().to_degrees());
        }
        for e in edges.iter().filter(|e| e.is_loop) {
            eprintln!("LOOP {} -> {}", keys[e.i].idx, keys[e.j].idx);
        }
    }
    let max_shift = corr.iter().map(|c| (c[3] * c[3] + c[4] * c[4] + c[5] * c[5]).sqrt()).fold(0.0, f64::max) as f32;

    // correction for any frame: blend the corrections of the surrounding keyframes
    let correct = |k: usize, p: &Pose| -> Pose {
        let b = keys.partition_point(|key| key.idx <= k);
        let c = if b == 0 {
            corr[0]
        } else if b >= keys.len() {
            corr[keys.len() - 1]
        } else {
            let (ka, kb) = (keys[b - 1].idx, keys[b].idx);
            let s = (k - ka) as f64 / (kb - ka).max(1) as f64;
            std::array::from_fn(|d| corr[b - 1][d] * (1.0 - s) + corr[b][d] * s)
        };
        exp6(&c).mul(&P64::from(p)).to32()
    };

    // ── rebuild ──
    let total = frames.len();
    let mut keep: Vec<Option<(Pose, u16)>> = vec![None; frames.iter().map(|f| f.0 + 1).max().unwrap_or(0)];
    let mut last_pose = Pose::IDENTITY;
    for (k, &(raw, pose, w)) in frames.iter().enumerate() {
        if let (Some(p), true) = (pose, w > 0) {
            let c = correct(k, &p);
            keep[raw] = Some((c, w));
            last_pose = c;
        } else if let Some(p) = pose {
            last_pose = correct(k, &p);
        }
    }
    let max_d = if template.is_room() { 4.0 } else { 4.5 };
    let mut vol = template.empty_like();
    let reader = Reader::open(path).map_err(|e| e.to_string())?;
    for (raw, f) in reader.enumerate() {
        if raw % 30 == 0 {
            progress(0.75 + 0.25 * raw as f32 / keep.len().max(1) as f32, format!("Rebuilding the map - {raw} / {total}"));
        }
        let Some(Some((p, w))) = keep.get(raw) else { continue };
        // grey texture from the recorded brightness
        let rgb: Vec<[u8; 4]> = (0..W * H)
            .map(|i| {
                let g = f.gray[(i / W / 2) * W2 + (i % W) / 2];
                if g.is_finite() {
                    let v = (g * 200.0).clamp(0.0, 255.0) as u8;
                    [v, v, v, 255]
                } else {
                    [0; 4]
                }
            })
            .collect();
        let smooth = bilateral_r(&f.depth, 3);
        vol.allocate(&smooth, p, max_d);
        vol.integrate(&smooth, Some(&rgb), p, max_d, *w);
    }
    Ok((vol, last_pose, Report { frames: total, keyframes: keys.len(), loops, max_shift_cm: max_shift * 100.0 }))
}
