//! KinectFusion-style reconstruction on the CPU: a sparse TSDF voxel volume (8³ blocks allocated
//! on demand, so it can grow to a whole room), projective point-to-plane ICP tracking
//! (frame-to-model), and raycasting.
//!
//! Camera space follows the usual vision convention: x right, y down, z forward (metres).
//! World space is the camera space of the first scanned frame. Voxel `g` (integer) has its
//! centre at `(g + 0.5) * vs`.

use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub const W: usize = 640;
pub const H: usize = 480;
pub const F: f32 = 571.26;
pub const CX: f32 = 320.0;
pub const CY: f32 = 240.0;
// half resolution used for tracking and the live model view
pub const W2: usize = 320;
pub const H2: usize = 240;
pub const F2: f32 = F / 2.0;
pub const CX2: f32 = 160.0;
pub const CY2: f32 = 120.0;

/// Voxel weights are in 1/16ths of a frame, so doubtful frames can be fused at a fraction of a vote.
pub const FULL: u16 = 16;
const MAX_W: u16 = 80 * FULL;
const MAX_CW: u8 = 40;
/// Markers stored in `d` while a voxel has no measurements (w == 0).
pub const UNSEEN: i16 = i16::MAX;
pub const SEEN_THROUGH: i16 = i16::MAX - 1; // a ray with no depth return passed through it
pub const OCCLUDED: i16 = i16::MAX - 2; // only ever seen hidden behind a surface

pub const BS: i32 = 8; // block side in voxels
const B3: usize = 512;
pub const MAX_BLOCKS: usize = 260_000; // ~1 GB

pub type V3 = [f32; 3];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm(a: V3) -> V3 {
    mul(a, 1.0 / dot(a, a).sqrt().max(1e-12))
}

/// Rigid transform camera -> world. `r[row][col]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub r: [[f32; 3]; 3],
    pub t: V3,
}

impl Pose {
    pub const IDENTITY: Pose = Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: [0.0; 3] };

    #[inline]
    pub fn rot(&self, p: V3) -> V3 {
        [dot(self.r[0], p), dot(self.r[1], p), dot(self.r[2], p)]
    }
    #[inline]
    pub fn apply(&self, p: V3) -> V3 {
        add(self.rot(p), self.t)
    }
    #[inline]
    pub fn inv_apply(&self, p: V3) -> V3 {
        let d = sub(p, self.t);
        let r = &self.r;
        [r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2], r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2], r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2]]
    }
    pub fn inverse(&self) -> Pose {
        let mut r = [[0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.r[j][i];
            }
        }
        let p = Pose { r, t: [0.0; 3] };
        Pose { r, t: mul(p.rot(self.t), -1.0) }
    }
    /// self ∘ b (apply b first).
    pub fn then(&self, b: &Pose) -> Pose {
        let mut r = [[0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| self.r[i][k] * b.r[k][j]).sum();
            }
        }
        Pose { r, t: self.apply(b.t) }
    }

    /// Camera at `eye` looking at `target`, with world "up" being -y.
    pub fn look_at(eye: V3, target: V3) -> Pose {
        let z = norm(sub(target, eye));
        let mut x = cross(z, [0.0, -1.0, 0.0]);
        if dot(x, x) < 1e-8 {
            x = [1.0, 0.0, 0.0];
        }
        let x = norm(x);
        let y = cross(z, x);
        Pose { r: [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]], t: eye }
    }

    pub fn orthonormalize(&mut self) {
        let c0 = norm([self.r[0][0], self.r[1][0], self.r[2][0]]);
        let c1 = [self.r[0][1], self.r[1][1], self.r[2][1]];
        let c1 = norm(sub(c1, mul(c0, dot(c0, c1))));
        let c2 = cross(c0, c1);
        for i in 0..3 {
            self.r[i] = [c0[i], c1[i], c2[i]];
        }
    }

    pub fn angle_to(&self, o: &Pose) -> f32 {
        let tr: f32 = (0..3).map(|i| (0..3).map(|k| self.r[k][i] * o.r[k][i]).sum::<f32>()).sum();
        ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Voxel {
    pub d: i16,
    pub w: u16,
    pub rgb: [u8; 3],
    pub cw: u8,
}

const EMPTY_VOXEL: Voxel = Voxel { d: UNSEEN, w: 0, rgb: [0; 3], cw: 0 };

#[derive(Clone)]
pub struct Block {
    pub key: [i32; 3],
    pub vox: [Voxel; B3],
    /// Contains something near a surface (blocks of pure empty space are skipped by rays).
    pub surface: bool,
}

/// Fast hash for packed integer keys.
#[derive(Default)]
pub struct KeyHasher(u64);
impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(self.0 ^ b as u64);
        }
    }
    fn write_u64(&mut self, i: u64) {
        let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        self.0 = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
}
pub type FastMap<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;

/// Pack a signed 3D integer coordinate (±1M) into a u64 key.
#[inline]
pub fn pack(k: [i32; 3]) -> u64 {
    let f = |v: i32| ((v + (1 << 20)) as u64) & 0x1F_FFFF;
    f(k[0]) | (f(k[1]) << 21) | (f(k[2]) << 42)
}

#[inline]
fn split(g: [i32; 3]) -> ([i32; 3], usize) {
    let k = [g[0].div_euclid(BS), g[1].div_euclid(BS), g[2].div_euclid(BS)];
    let l = [g[0] - k[0] * BS, g[1] - k[1] * BS, g[2] - k[2] * BS];
    (k, ((l[2] * BS + l[1]) * BS + l[0]) as usize)
}

pub enum Sample {
    NoBlock,
    Unknown,
    Val(f32),
}

#[derive(Clone)]
pub struct Volume {
    pub vs: f32,
    pub trunc: f32,
    /// Object mode: the fixed scan box. Room mode: None (grows freely).
    pub bounds: Option<(V3, V3)>,
    /// Object mode: first voxel and size of the fully allocated box.
    pub dense: Option<([i32; 3], [usize; 3])>,
    pub blocks: Vec<Block>,
    map: FastMap<u32>,
    /// Extent of allocated blocks (world).
    pub lo: V3,
    pub hi: V3,
    pub full: bool,
}

impl Volume {
    fn empty(vs: f32) -> Self {
        Self {
            vs,
            trunc: (4.0 * vs).max(0.015),
            bounds: None,
            dense: None,
            blocks: Vec::new(),
            map: FastMap::default(),
            lo: [f32::MAX; 3],
            hi: [f32::MIN; 3],
            full: false,
        }
    }

    /// Fixed box of `size` metres, `n` voxels per side, fully allocated.
    pub fn new_box(n: usize, size: f32, center: V3) -> Self {
        let mut v = Self::empty(size / n as f32);
        let lo = sub(center, [size / 2.0; 3]);
        let hi = add(center, [size / 2.0; 3]);
        let klo = lo.map(|x| ((x / v.vs).floor() as i32).div_euclid(BS));
        let khi = hi.map(|x| ((x / v.vs).floor() as i32).div_euclid(BS));
        for z in klo[2]..=khi[2] {
            for y in klo[1]..=khi[1] {
                for x in klo[0]..=khi[0] {
                    v.add_block([x, y, z]);
                }
            }
        }
        v.dense = Some(([klo[0] * BS, klo[1] * BS, klo[2] * BS], [0, 1, 2].map(|a| ((khi[a] - klo[a] + 1) * BS) as usize)));
        v.bounds = Some((lo, hi));
        v
    }

    /// Unbounded volume that grows around observed surfaces.
    pub fn new_room(vs: f32) -> Self {
        let mut v = Self::empty(vs);
        v.trunc = (4.0 * vs).max(0.03);
        v
    }

    /// A fresh, empty volume with the same settings.
    pub fn empty_like(&self) -> Volume {
        match self.bounds {
            None => {
                let mut v = Volume::new_room(self.vs);
                v.trunc = self.trunc;
                v
            }
            Some((lo, hi)) => {
                let size = hi[0] - lo[0];
                Volume::new_box((size / self.vs).round() as usize, size, mul(add(lo, hi), 0.5))
            }
        }
    }

    pub fn is_room(&self) -> bool {
        self.bounds.is_none()
    }

    fn add_block(&mut self, key: [i32; 3]) {
        if self.blocks.len() >= MAX_BLOCKS {
            self.full = true;
            return;
        }
        self.map.insert(pack(key), self.blocks.len() as u32);
        self.blocks.push(Block { key, vox: [EMPTY_VOXEL; B3], surface: false });
        let s = BS as f32 * self.vs;
        for a in 0..3 {
            self.lo[a] = self.lo[a].min(key[a] as f32 * s);
            self.hi[a] = self.hi[a].max((key[a] + 1) as f32 * s);
        }
    }

    #[inline]
    pub fn block(&self, key: [i32; 3]) -> Option<&Block> {
        self.map.get(&pack(key)).map(|&i| &self.blocks[i as usize])
    }

    #[inline]
    pub fn voxel(&self, g: [i32; 3]) -> Option<&Voxel> {
        let (k, i) = split(g);
        self.block(k).map(|b| &b.vox[i])
    }

    pub fn contains(&self, p: V3) -> bool {
        match self.bounds {
            Some((lo, hi)) => (0..3).all(|a| p[a] >= lo[a] && p[a] <= hi[a]),
            None => true,
        }
    }

    pub fn center(&self) -> V3 {
        match self.bounds {
            Some((lo, hi)) => mul(add(lo, hi), 0.5),
            None if self.blocks.is_empty() => [0.0, 0.0, 1.5],
            None => mul(add(self.lo, self.hi), 0.5),
        }
    }

    pub fn extent(&self) -> f32 {
        let (lo, hi) = self.bounds.unwrap_or((self.lo, self.hi));
        (0..3).map(|a| hi[a] - lo[a]).fold(0.0, f32::max).max(0.1)
    }

    pub fn memory_mb(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<Block>() / 1_000_000
    }

    /// Room mode: allocate blocks around every observed surface point.
    pub fn allocate(&mut self, depth: &[f32], pose: &Pose, max_d: f32) {
        if !self.is_room() {
            return;
        }
        let (vs, tr) = (self.vs, self.trunc);
        let bsz = BS as f32 * vs;
        let mut keys: Vec<u64> = (0..H / 4)
            .into_par_iter()
            .flat_map_iter(|ry| {
                let y = ry * 4;
                let mut out = Vec::new();
                for x in (0..W).step_by(4) {
                    let d = depth[y * W + x];
                    if d <= 0.0 || d > max_d {
                        continue;
                    }
                    let ray = [(x as f32 - CX) / F, (y as f32 - CY) / F, 1.0];
                    let mut s = -tr;
                    while s <= tr + 1e-4 {
                        let p = pose.apply(mul(ray, d + s));
                        out.push(pack([0, 1, 2].map(|a| (p[a] / bsz).floor() as i32)));
                        s += (tr).min(bsz * 0.5);
                    }
                }
                out.into_iter()
            })
            .collect();
        keys.par_sort_unstable();
        keys.dedup();
        let unpack = |k: u64| [0, 21, 42].map(|sh| ((k >> sh) & 0x1F_FFFF) as i32 - (1 << 20));
        for k in keys {
            if !self.map.contains_key(&k) {
                self.add_block(unpack(k));
                if self.full {
                    break;
                }
            }
        }
    }

    /// Fuse one depth frame (640x480 metres, 0 = no data) seen from `pose`.
    /// `rgb` holds the colour seen by each depth pixel (alpha 0 = none).
    /// `weight`: this frame's vote, 1..=FULL (FULL = a confident frame).
    pub fn integrate(&mut self, depth: &[f32], rgb: Option<&[[u8; 4]]>, pose: &Pose, max_d: f32, weight: u16) {
        let fw = weight.clamp(1, FULL) as f32;
        let (vs, tr) = (self.vs, self.trunc);
        let step = mul([pose.r[0][0], pose.r[0][1], pose.r[0][2]], vs);
        let radius = BS as f32 * vs * 0.87;
        self.blocks.par_iter_mut().for_each(|b| {
            let base = b.key.map(|k| k * BS);
            let c = base.map(|g| (g as f32 + BS as f32 / 2.0) * vs);
            let pc = pose.inv_apply(c);
            if pc[2] + radius < 0.4 || pc[2] - radius > max_d + tr {
                return;
            }
            if pc[2] > radius * 1.5 {
                let z = pc[2] - radius;
                let m = F * radius / z;
                let u = F * pc[0] / pc[2] + CX;
                let v = F * pc[1] / pc[2] + CY;
                if u + m < 0.0 || u - m > W as f32 || v + m < 0.0 || v - m > H as f32 {
                    return;
                }
            }
            let mut idx = 0;
            for lz in 0..BS {
                for ly in 0..BS {
                    let pw = [(base[0] as f32 + 0.5) * vs, (base[1] + ly) as f32 * vs + 0.5 * vs, (base[2] + lz) as f32 * vs + 0.5 * vs];
                    let mut pc = pose.inv_apply(pw);
                    for _ in 0..BS {
                        let v = &mut b.vox[idx];
                        idx += 1;
                        let p = pc;
                        pc = add(pc, step);
                        if p[2] < 0.4 {
                            continue;
                        }
                        let iz = 1.0 / p[2];
                        let uf = F * p[0] * iz + CX + 0.5;
                        let vf = F * p[1] * iz + CY + 0.5;
                        if !(uf >= 0.0 && vf >= 0.0 && uf < W as f32 && vf < H as f32) {
                            continue;
                        }
                        let i = vf as usize * W + uf as usize;
                        let d = depth[i];
                        if d <= 0.0 {
                            if v.w == 0 {
                                v.d = SEEN_THROUGH;
                            }
                            continue;
                        }
                        if d > max_d {
                            continue;
                        }
                        let sdf = d - p[2];
                        if sdf < -tr {
                            if v.w == 0 && v.d != SEEN_THROUGH {
                                v.d = OCCLUDED;
                            }
                            continue;
                        }
                        let t = (sdf / tr).min(1.0);
                        let w = v.w as f32;
                        let nd = (v.d as f32 / 32767.0 * w + t * fw) / (w + fw);
                        v.d = (nd * 32767.0) as i16;
                        v.w = (v.w + fw as u16).min(MAX_W);
                        if let Some(rgb) = rgb {
                            let c = rgb[i];
                            if c[3] != 0 && sdf.abs() < tr * 0.6 {
                                let k = 1.0 / (v.cw as f32 + 1.0);
                                for ch in 0..3 {
                                    v.rgb[ch] = (v.rgb[ch] as f32 + (c[ch] as f32 - v.rgb[ch] as f32) * k + 0.5) as u8;
                                }
                                if v.cw < MAX_CW {
                                    v.cw += 1;
                                }
                            }
                        }
                    }
                }
            }
            b.surface = b.vox.iter().any(|v| v.w > 0 && v.d < 26000);
        });
    }

    /// Trilinear TSDF at a world point.
    #[inline]
    pub fn sample(&self, p: V3) -> Sample {
        self.sample_mode(p, false)
    }

    /// `skip_empty`: report blocks holding only empty space as `NoBlock` (lets rays jump over them).
    #[inline]
    fn sample_mode(&self, p: V3, skip_empty: bool) -> Sample {
        let g = [p[0] / self.vs - 0.5, p[1] / self.vs - 0.5, p[2] / self.vs - 0.5];
        let f = [g[0].floor(), g[1].floor(), g[2].floor()];
        let (ax, ay, az) = (g[0] - f[0], g[1] - f[1], g[2] - f[2]);
        let gi = [f[0] as i32, f[1] as i32, f[2] as i32];
        let (k, li) = split(gi);
        let Some(b) = self.block(k) else { return Sample::NoBlock };
        if skip_empty && !b.surface {
            return Sample::NoBlock;
        }
        let l = [gi[0] - k[0] * BS, gi[1] - k[1] * BS, gi[2] - k[2] * BS];
        let mut s = [0f32; 8];
        if l[0] < BS - 1 && l[1] < BS - 1 && l[2] < BS - 1 {
            let (sx, sy) = (1usize, BS as usize);
            let sz = (BS * BS) as usize;
            let offs = [0, sx, sy, sy + sx, sz, sz + sx, sz + sy, sz + sy + sx];
            for c in 0..8 {
                let v = &b.vox[li + offs[c]];
                if v.w == 0 {
                    return Sample::Unknown;
                }
                s[c] = v.d as f32;
            }
        } else {
            for c in 0..8 {
                let q = [gi[0] + (c & 1) as i32, gi[1] + ((c >> 1) & 1) as i32, gi[2] + ((c >> 2) & 1) as i32];
                match self.voxel(q) {
                    Some(v) if v.w > 0 => s[c] = v.d as f32,
                    _ => return Sample::Unknown,
                }
            }
        }
        let lx = |a: f32, b: f32| a + (b - a) * ax;
        let c00 = lx(s[0], s[1]);
        let c10 = lx(s[2], s[3]);
        let c01 = lx(s[4], s[5]);
        let c11 = lx(s[6], s[7]);
        let c0 = c00 + (c10 - c00) * ay;
        let c1 = c01 + (c11 - c01) * ay;
        Sample::Val((c0 + (c1 - c0) * az) / 32767.0)
    }

    #[inline]
    pub fn tsdf_at(&self, p: V3) -> Option<f32> {
        match self.sample(p) {
            Sample::Val(v) => Some(v),
            _ => None,
        }
    }

    /// Trilinear colour at a world point (black = no colour yet).
    fn color_at(&self, p: V3) -> [u8; 3] {
        let g = [p[0] / self.vs - 0.5, p[1] / self.vs - 0.5, p[2] / self.vs - 0.5];
        let f = [g[0].floor(), g[1].floor(), g[2].floor()];
        let a = [g[0] - f[0], g[1] - f[1], g[2] - f[2]];
        let gi = [f[0] as i32, f[1] as i32, f[2] as i32];
        let (mut acc, mut wsum) = ([0f32; 3], 0f32);
        for c in 0..8 {
            let o = [(c & 1) as i32, ((c >> 1) & 1) as i32, ((c >> 2) & 1) as i32];
            let w = (0..3).map(|k| if o[k] == 1 { a[k] } else { 1.0 - a[k] }).product::<f32>();
            if let Some(v) = self.voxel([gi[0] + o[0], gi[1] + o[1], gi[2] + o[2]]) {
                if v.cw > 0 && w > 0.0 {
                    for k in 0..3 {
                        acc[k] += v.rgb[k] as f32 * w;
                    }
                    wsum += w;
                }
            }
        }
        if wsum < 0.3 {
            return [0; 3];
        }
        [0, 1, 2].map(|k| (acc[k] / wsum).round().clamp(1.0, 255.0) as u8)
    }

    /// Raycast the surface as seen from `pose` with the given pinhole intrinsics.
    pub fn raycast(&self, pose: &Pose, f: f32, cx: f32, cy: f32, maps: &mut RayMaps) {
        self.raycast_guided(pose, f, cx, cy, maps, None);
    }

    /// Raycast; with `guide` (camera depth per output pixel) each ray only searches ±15 cm around
    /// the measured depth, which is far faster in a big room.
    pub fn raycast_guided(&self, pose: &Pose, f: f32, cx: f32, cy: f32, maps: &mut RayMaps, guide: Option<&[f32]>) {
        let w = maps.w;
        let (lo, hi) = self.bounds.unwrap_or((self.lo, self.hi));
        let (vs, tr) = (self.vs, self.trunc);
        let org = pose.t;
        let empty = self.blocks.is_empty();
        maps.v
            .par_chunks_mut(w)
            .zip(maps.n.par_chunks_mut(w))
            .zip(maps.c.par_chunks_mut(w))
            .enumerate()
            .for_each(|(row, ((vr, nr), cr))| {
                for u in 0..w {
                    vr[u] = [f32::NAN; 3];
                    if empty {
                        continue;
                    }
                    let dc = norm([(u as f32 - cx) / f, (row as f32 - cy) / f, 1.0]);
                    let dir = pose.rot(dc);
                    let (mut t0, mut t1) = (0.3f32, 25.0f32);
                    if let Some(gd) = guide {
                        let d = gd[row * w + u];
                        if d <= 0.0 {
                            continue;
                        }
                        t0 = t0.max((d - 0.15) / dc[2]);
                        t1 = (d + 0.15) / dc[2];
                    }
                    let mut hit_box = true;
                    for a in 0..3 {
                        if dir[a].abs() < 1e-9 {
                            if org[a] < lo[a] || org[a] > hi[a] {
                                hit_box = false;
                            }
                        } else {
                            let ta = (lo[a] - org[a]) / dir[a];
                            let tb = (hi[a] - org[a]) / dir[a];
                            t0 = t0.max(ta.min(tb));
                            t1 = t1.min(ta.max(tb));
                        }
                    }
                    if !hit_box || t0 >= t1 {
                        continue;
                    }
                    let mut t = t0 + vs * 0.5;
                    let mut prev: Option<(f32, f32)> = None;
                    let mut hit = None;
                    while t < t1 {
                        let p = add(org, mul(dir, t));
                        match self.sample_mode(p, true) {
                            Sample::NoBlock => {
                                // jump to where the next block starts along the ray
                                prev = None;
                                let bsz = BS as f32 * vs;
                                let mut te = f32::MAX;
                                for a in 0..3 {
                                    if dir[a].abs() > 1e-9 {
                                        let k = ((p[a] - 0.5 * vs) / bsz).floor();
                                        let edge = if dir[a] > 0.0 { (k + 1.0) * bsz } else { k * bsz } + 0.5 * vs;
                                        te = te.min((edge - org[a]) / dir[a]);
                                    }
                                }
                                t = (te + 1e-4).max(t + 1e-4);
                            }
                            Sample::Unknown => {
                                prev = None;
                                t += tr * 0.8;
                            }
                            Sample::Val(s) => {
                                if let Some((ps, pt)) = prev {
                                    if ps > 0.0 && s <= 0.0 {
                                        hit = Some(pt + (t - pt) * ps / (ps - s));
                                        break;
                                    }
                                } else if s <= 0.0 && s > -0.8 && t > t0 + vs {
                                    // entered a block just behind a surface: step back by the distance
                                    hit = Some(t + s * tr);
                                    break;
                                }
                                prev = Some((s, t));
                                t += (s.abs() * tr * 0.8).max(vs * 0.7);
                            }
                        }
                    }
                    let Some(th) = hit else { continue };
                    let p = add(org, mul(dir, th));
                    let g = |a: usize| {
                        let mut e = [0.0; 3];
                        e[a] = vs;
                        Some(self.tsdf_at(add(p, e))? - self.tsdf_at(sub(p, e))?)
                    };
                    let (Some(gx), Some(gy), Some(gz)) = (g(0), g(1), g(2)) else { continue };
                    let nrm = [gx, gy, gz];
                    if dot(nrm, nrm) < 1e-12 {
                        continue;
                    }
                    vr[u] = p;
                    nr[u] = norm(nrm);
                    cr[u] = self.color_at(p);
                }
            });
    }
}

/// Raycast output: world-space vertex (NaN = none), normal and colour per pixel.
#[derive(Clone)]
pub struct RayMaps {
    pub w: usize,
    pub h: usize,
    pub v: Vec<V3>,
    pub n: Vec<V3>,
    pub c: Vec<[u8; 3]>,
}

impl RayMaps {
    pub fn new(w: usize, h: usize) -> Self {
        Self { w, h, v: vec![[f32::NAN; 3]; w * h], n: vec![[0.0; 3]; w * h], c: vec![[0; 3]; w * h] }
    }
}
