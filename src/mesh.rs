//! Mesh extraction (surface nets over the sparse TSDF), cleanup, and STL / OBJ / PLY export.

use crate::fusion::{cross, dot, norm, pack, sub, FastMap, Volume, BS, OCCLUDED, V3};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Stl,
    Obj,
    Ply,
}

impl Format {
    pub fn ext(self) -> &'static str {
        match self {
            Format::Stl => "stl",
            Format::Obj => "obj",
            Format::Ply => "ply",
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Opts {
    pub format: Format,
    pub watertight: bool,
    pub clean: bool,
    pub cut_cm: f32,
}

pub struct Mesh {
    pub v: Vec<V3>,
    pub c: Vec<[u8; 3]>,
    pub t: Vec<[u32; 3]>,
}

/// Build the mesh in a level, y-up frame (x right, y up, z toward the sensor), metres,
/// centred on x/z with the lowest point at y = 0.
/// `up` is the world "up" direction (from the accelerometer, or the tilt motor).
pub fn extract(vol: &Volume, o: &Opts, up_dir: V3) -> Mesh {
    let vs = vol.vs;
    let upv = norm(up_dir);
    let back = [0.0, 0.0, -1.0];
    let zv = norm(sub(back, [upv[0] * dot(back, upv), upv[1] * dot(back, upv), upv[2] * dot(back, upv)]));
    let xv = cross(upv, zv);
    let up = |p: V3| dot(p, upv);
    let center = |g: [i32; 3]| [(g[0] as f32 + 0.5) * vs, (g[1] as f32 + 0.5) * vs, (g[2] as f32 + 0.5) * vs];
    let room = vol.is_room();
    let watertight = o.watertight && !room;

    // lowest observed surface, for the bottom cut
    let cut_level = if o.cut_cm > 0.0 {
        let low = vol
            .blocks
            .par_iter()
            .map(|b| {
                let mut m = f32::MAX;
                for (i, v) in b.vox.iter().enumerate() {
                    if v.w > 0 && (v.d as f32 / 32767.0).abs() < 0.3 {
                        let i = i as i32;
                        let l = [i % BS, (i / BS) % BS, i / (BS * BS)];
                        m = m.min(up(center([b.key[0] * BS + l[0], b.key[1] * BS + l[1], b.key[2] * BS + l[2]])));
                    }
                }
                m
            })
            .reduce(|| f32::MAX, f32::min);
        Some(low + o.cut_cm / 100.0)
    } else {
        None
    };
    let below_cut = |g: [i32; 3]| cut_level.is_some_and(|cl| up(center(g)) < cl);

    // Watertight (scan box only): hidden space enclosed by surfaces is solid. Hidden space that
    // leaks out to the box walls was just never seen from behind, so it stays empty.
    let enclosed: Option<([i32; 3], [usize; 3], Vec<bool>)> = match (watertight, vol.dense) {
        (true, Some((base, dims))) => {
            let idx = |x: usize, y: usize, z: usize| (z * dims[1] + y) * dims[0] + x;
            let mut hid = vec![false; dims[0] * dims[1] * dims[2]];
            hid.par_chunks_mut(dims[0] * dims[1]).enumerate().for_each(|(z, slab)| {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let g = [base[0] + x as i32, base[1] + y as i32, base[2] + z as i32];
                        slab[y * dims[0] + x] = matches!(vol.voxel(g), Some(v) if v.w == 0 && v.d == OCCLUDED) && !below_cut(g);
                    }
                }
            });
            let mut stack = Vec::new();
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let edge = x == 0 || y == 0 || z == 0 || x == dims[0] - 1 || y == dims[1] - 1 || z == dims[2] - 1;
                        if edge && hid[idx(x, y, z)] {
                            hid[idx(x, y, z)] = false;
                            stack.push((x, y, z));
                        }
                    }
                }
            }
            while let Some((x, y, z)) = stack.pop() {
                let nb = [(x.wrapping_sub(1), y, z), (x + 1, y, z), (x, y.wrapping_sub(1), z), (x, y + 1, z), (x, y, z.wrapping_sub(1)), (x, y, z + 1)];
                for (a, b, cc) in nb {
                    if a < dims[0] && b < dims[1] && cc < dims[2] && hid[idx(a, b, cc)] {
                        hid[idx(a, b, cc)] = false;
                        stack.push((a, b, cc));
                    }
                }
            }
            Some((base, dims, hid))
        }
        _ => None,
    };

    let val = |g: [i32; 3]| -> f32 {
        let Some(v) = vol.voxel(g) else { return if watertight { 1.0 } else { f32::NAN } };
        let mut x = if v.w == 0 {
            if !watertight {
                f32::NAN
            } else {
                match &enclosed {
                    Some((base, dims, hid)) => {
                        let l = [0, 1, 2].map(|a| (g[a] - base[a]) as usize);
                        if l[0] < dims[0] && l[1] < dims[1] && l[2] < dims[2] && hid[(l[2] * dims[1] + l[1]) * dims[0] + l[0]] {
                            -1.0
                        } else {
                            1.0
                        }
                    }
                    None => 1.0,
                }
            }
        } else {
            v.d as f32 / 32767.0
        };
        if below_cut(g) {
            x = 1.0;
        }
        x
    };

    // regions to process: padded box slabs (watertight) or allocated blocks
    let regions: Vec<([i32; 3], [i32; 3])> = match (&enclosed, vol.dense) {
        (Some(_), Some((base, dims))) => (0..dims[2] as i32 + 2)
            .map(|z| ([base[0] - 1, base[1] - 1, base[2] - 1 + z], [dims[0] as i32 + 2, dims[1] as i32 + 2, 1]))
            .collect(),
        _ => vol.blocks.iter().map(|b| (b.key.map(|k| k * BS), [BS; 3])).collect(),
    };
    // values for region start .. start + n (inclusive)
    let fetch = |st: [i32; 3], n: [i32; 3]| -> Vec<f32> {
        let mut out = Vec::with_capacity(((n[0] + 1) * (n[1] + 1) * (n[2] + 1)) as usize);
        for z in 0..=n[2] {
            for y in 0..=n[1] {
                for x in 0..=n[0] {
                    out.push(val([st[0] + x, st[1] + y, st[2] + z]));
                }
            }
        }
        out
    };
    let li = |n: [i32; 3], x: i32, y: i32, z: i32| ((z * (n[1] + 1) + y) * (n[0] + 1) + x) as usize;

    // one vertex per cell that straddles the surface
    let per_region: Vec<Vec<(u64, V3, [u8; 3])>> = regions
        .par_iter()
        .map(|&(st, n)| {
            let f = fetch(st, n);
            let mut out = vec![];
            for z in 0..n[2] {
                for y in 0..n[1] {
                    for x in 0..n[0] {
                        let mut vals = [0f32; 8];
                        let mut neg = 0;
                        let mut bad = false;
                        for k in 0..8 {
                            let v = f[li(n, x + (k & 1) as i32, y + ((k >> 1) & 1) as i32, z + ((k >> 2) & 1) as i32)];
                            if v.is_nan() {
                                bad = true;
                                break;
                            }
                            vals[k] = v;
                            neg += (v < 0.0) as u32;
                        }
                        if bad || neg == 0 || neg == 8 {
                            continue;
                        }
                        let mut acc = [0f32; 3];
                        let mut cnt = 0f32;
                        for a in 0..8usize {
                            for bit in [1usize, 2, 4] {
                                if a & bit != 0 {
                                    continue;
                                }
                                let b = a | bit;
                                let (va, vb) = (vals[a], vals[b]);
                                if (va < 0.0) == (vb < 0.0) {
                                    continue;
                                }
                                let t = va / (va - vb);
                                let ca = [(a & 1) as f32, ((a >> 1) & 1) as f32, ((a >> 2) & 1) as f32];
                                let cb = [(b & 1) as f32, ((b >> 1) & 1) as f32, ((b >> 2) & 1) as f32];
                                for i in 0..3 {
                                    acc[i] += ca[i] + (cb[i] - ca[i]) * t;
                                }
                                cnt += 1.0;
                            }
                        }
                        let g = [st[0] + x, st[1] + y, st[2] + z];
                        let p = [0, 1, 2].map(|i| (g[i] as f32 + acc[i] / cnt + 0.5) * vs);
                        let mut col = [0u32; 4];
                        for k in 0..8 {
                            if let Some(v) = vol.voxel([g[0] + (k & 1) as i32, g[1] + ((k >> 1) & 1) as i32, g[2] + ((k >> 2) & 1) as i32]) {
                                if v.cw > 0 {
                                    for i in 0..3 {
                                        col[i] += v.rgb[i] as u32;
                                    }
                                    col[3] += 1;
                                }
                            }
                        }
                        let rgb = if col[3] > 0 { [0, 1, 2].map(|i| (col[i] / col[3]) as u8) } else { [200, 200, 200] };
                        out.push((pack(g), p, rgb));
                    }
                }
            }
            out
        })
        .collect();

    let mut index: FastMap<u32> = FastMap::default();
    let mut verts = Vec::new();
    let mut cols = Vec::new();
    for r in per_region {
        for (id, p, rgb) in r {
            index.insert(id, verts.len() as u32);
            verts.push(p);
            cols.push(rgb);
        }
    }

    // one quad per sign-changing grid edge
    let tris: Vec<[u32; 3]> = regions
        .par_iter()
        .flat_map_iter(|&(st, n)| {
            let f = fetch(st, n);
            let index = &index;
            let mut out = vec![];
            for z in 0..n[2] {
                for y in 0..n[1] {
                    for x in 0..n[0] {
                        let a = f[li(n, x, y, z)];
                        if a.is_nan() {
                            continue;
                        }
                        let g = [st[0] + x, st[1] + y, st[2] + z];
                        // (neighbour value, the 4 cells around the edge as offsets subtracted from g)
                        let quads: [(f32, [[i32; 3]; 4]); 3] = [
                            (f[li(n, x + 1, y, z)], [[0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 1, 0]]),
                            (f[li(n, x, y + 1, z)], [[1, 0, 1], [1, 0, 0], [0, 0, 0], [0, 0, 1]]),
                            (f[li(n, x, y, z + 1)], [[1, 1, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0]]),
                        ];
                        for (b, cells) in quads {
                            if b.is_nan() || (a < 0.0) == (b < 0.0) {
                                continue;
                            }
                            let mut q = [0u32; 4];
                            let mut ok = true;
                            for k in 0..4 {
                                match index.get(&pack([g[0] - cells[k][0], g[1] - cells[k][1], g[2] - cells[k][2]])) {
                                    Some(&v) => q[k] = v,
                                    None => ok = false,
                                }
                            }
                            if !ok {
                                continue;
                            }
                            if a < 0.0 {
                                out.push([q[0], q[1], q[2]]);
                                out.push([q[0], q[2], q[3]]);
                            } else {
                                out.push([q[0], q[2], q[1]]);
                                out.push([q[0], q[3], q[2]]);
                            }
                        }
                    }
                }
            }
            out.into_iter()
        })
        .collect();
    drop(index);
    drop(enclosed);

    let mut mesh = Mesh { v: verts, c: cols, t: tris };
    if o.clean {
        keep_big_parts(&mut mesh, room);
    }

    // level, y-up, centred
    for p in mesh.v.iter_mut() {
        *p = [dot(*p, xv), dot(*p, upv), dot(*p, zv)];
    }
    if !mesh.v.is_empty() {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &mesh.v {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        let shift = [(lo[0] + hi[0]) / 2.0, lo[1], (lo[2] + hi[2]) / 2.0];
        for p in mesh.v.iter_mut() {
            *p = sub(*p, shift);
        }
    }
    mesh
}

/// Drop floating fragments: objects keep parts with 15%+ of the biggest, rooms drop only specks.
fn keep_big_parts(mesh: &mut Mesh, room: bool) {
    let nv = mesh.v.len();
    let mut parent: Vec<u32> = (0..nv as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    for t in &mesh.t {
        let a = find(&mut parent, t[0]);
        for &v in &t[1..] {
            let b = find(&mut parent, v);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut count = vec![0u32; nv];
    for t in &mesh.t {
        let r = find(&mut parent, t[0]);
        count[r as usize] += 1;
    }
    let biggest = count.iter().copied().max().unwrap_or(0);
    let keep_min = if room { 1500.min(biggest) } else { (biggest as f32 * 0.15) as u32 };
    let mut remap = vec![u32::MAX; nv];
    let (mut nvv, mut ncc) = (Vec::new(), Vec::new());
    let mut nt = Vec::with_capacity(mesh.t.len());
    for t in &mesh.t {
        let r = find(&mut parent, t[0]);
        if count[r as usize] < keep_min.max(1) {
            continue;
        }
        let mut o = [0u32; 3];
        for k in 0..3 {
            let v = t[k] as usize;
            if remap[v] == u32::MAX {
                remap[v] = nvv.len() as u32;
                nvv.push(mesh.v[v]);
                ncc.push(mesh.c[v]);
            }
            o[k] = remap[v];
        }
        nt.push(o);
    }
    *mesh = Mesh { v: nvv, c: ncc, t: nt };
}

pub fn save(mesh: &Mesh, format: Format, path: &Path) -> std::io::Result<()> {
    let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
    match format {
        Format::Stl => {
            // millimetres, z-up (what slicers expect)
            let conv = |p: V3| [p[0] * 1000.0, -p[2] * 1000.0, p[1] * 1000.0];
            let mut header = [0u8; 80];
            header[..22].copy_from_slice(b"Kinect Scan - binary  ");
            w.write_all(&header)?;
            w.write_all(&(mesh.t.len() as u32).to_le_bytes())?;
            for t in &mesh.t {
                let [a, b, c] = t.map(|i| conv(mesh.v[i as usize]));
                let nrm = norm(cross(sub(b, a), sub(c, a)));
                for p in [nrm, a, b, c] {
                    for x in p {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
                w.write_all(&[0, 0])?;
            }
        }
        Format::Obj => {
            writeln!(w, "# Kinect Scan - metres, y up, vertex colours")?;
            for (p, c) in mesh.v.iter().zip(&mesh.c) {
                writeln!(w, "v {:.5} {:.5} {:.5} {:.3} {:.3} {:.3}", p[0], p[1], p[2], c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0)?;
            }
            for t in &mesh.t {
                writeln!(w, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
            }
        }
        Format::Ply => {
            write!(
                w,
                "ply\nformat binary_little_endian 1.0\ncomment Kinect Scan - metres, y up\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n",
                mesh.v.len(),
                mesh.t.len()
            )?;
            for (p, c) in mesh.v.iter().zip(&mesh.c) {
                for x in p {
                    w.write_all(&x.to_le_bytes())?;
                }
                w.write_all(c)?;
            }
            for t in &mesh.t {
                w.write_all(&[3])?;
                for i in t {
                    w.write_all(&(*i as i32).to_le_bytes())?;
                }
            }
        }
    }
    w.flush()
}
