//! Records the raw input of the latest scan (depth, brightness, accelerometer, and the camera
//! path the live tracker chose), compressed, so it can be rebuilt by Auto-fix or replayed for
//! debugging. Kept at %LOCALAPPDATA%\KinectScan\last_scan.kraw.

use crate::fusion::{Pose, H, H2, V3, W, W2};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, SyncSender};

const MAGIC2: &[u8; 6] = b"KRAW02";
const MAGIC3: &[u8; 6] = b"KRAW03";
const MAX_FRAMES: usize = 9000; // about 5 minutes

pub fn path() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    base.join("KinectScan").join("last_scan.kraw")
}

struct Packet {
    depth: Vec<u16>,
    gray: Vec<u8>,
    grav: [f32; 3],
    pose: [f32; 12],
    weight: u16,
}

pub struct Recorder {
    tx: SyncSender<Packet>,
    /// frames queued so far (logical index of the next frame)
    pub sent: usize,
}

impl Recorder {
    /// Start a new recording (`append` = continue the existing one after a pause/undo/fix).
    pub fn start(append: bool) -> Option<Self> {
        let p = path();
        std::fs::create_dir_all(p.parent()?).ok()?;
        let exists = p.exists();
        let mut f = if append && exists {
            BufWriter::new(OpenOptions::new().append(true).open(&p).ok()?)
        } else {
            let mut f = BufWriter::new(File::create(&p).ok()?);
            f.write_all(MAGIC3).ok()?;
            f
        };
        let (tx, rx) = sync_channel::<Packet>(16);
        std::thread::spawn(move || {
            let mut n = 0;
            while let Ok(pk) = rx.recv() {
                if n >= MAX_FRAMES {
                    continue;
                }
                let mut bytes: Vec<u8> = pk.depth.iter().flat_map(|v| v.to_le_bytes()).collect();
                bytes.extend_from_slice(&pk.gray);
                let packed = lz4_flex::compress_prepend_size(&bytes);
                let mut head = Vec::with_capacity(4 + 12 + 48 + 2);
                head.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                for v in pk.grav.iter().chain(pk.pose.iter()) {
                    head.extend_from_slice(&v.to_le_bytes());
                }
                head.extend_from_slice(&pk.weight.to_le_bytes());
                if f.write_all(&head).is_err() || f.write_all(&packed).is_err() {
                    return;
                }
                n += 1;
                if n % 30 == 0 {
                    let _ = f.flush();
                }
            }
            let _ = f.flush();
        });
        Some(Self { tx, sent: 0 })
    }

    /// Queue one frame: depth (metres, un-mirrored), half-res brightness, gravity, the tracked pose
    /// (None = not tracked) and how much it was fused (0 = not fused). Never blocks.
    pub fn frame(&mut self, depth: &[f32], gray: Option<&[f32]>, grav: Option<V3>, pose: Option<&Pose>, weight: u16) {
        let d: Vec<u16> = depth.iter().map(|&m| (m * 1000.0) as u16).collect();
        let gr: Vec<u8> = match gray {
            Some(g) => g.iter().map(|&v| if v.is_finite() { (v.clamp(0.0, 1.0) * 254.0).round() as u8 + 1 } else { 0 }).collect(),
            None => vec![0; W2 * H2],
        };
        let mut pz = [f32::NAN; 12];
        if let Some(p) = pose {
            for r in 0..3 {
                for c in 0..3 {
                    pz[r * 3 + c] = p.r[r][c];
                }
                pz[9 + r] = p.t[r];
            }
        }
        if self.tx.try_send(Packet { depth: d, gray: gr, grav: grav.unwrap_or([f32::NAN; 3]), pose: pz, weight }).is_ok() {
            self.sent += 1;
        }
    }

    /// Undo: frames after `n` no longer count (written as a marker; blocks until queued).
    pub fn rewind(&mut self, n: usize) {
        let pk = Packet { depth: vec![0; W * H], gray: vec![0; W2 * H2], grav: [n as f32, 0.0, 0.0], pose: [f32::NAN; 12], weight: u16::MAX };
        if self.tx.send(pk).is_ok() {
            self.sent = n;
        }
    }
}

/// One recorded frame.
pub struct RecFrame {
    pub depth: Vec<f32>,
    /// half-res brightness (NaN = none)
    pub gray: Vec<f32>,
    pub grav: Option<V3>,
    /// pose chosen live (None if not tracked, or an old recording)
    pub pose: Option<Pose>,
    /// how much it was fused live (0 = not fused)
    pub weight: u16,
}

/// Streams frames from a recording without loading it all into memory.
pub struct Reader {
    r: BufReader<File>,
    v3: bool,
}

impl Reader {
    pub fn open(p: &Path) -> std::io::Result<Self> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(p)?);
        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)?;
        let v3 = &magic == MAGIC3;
        if !v3 && &magic != MAGIC2 {
            return Err(std::io::Error::other("not a Kinect Scan recording"));
        }
        Ok(Self { r, v3 })
    }

    pub fn has_poses(&self) -> bool {
        self.v3
    }
}

impl Iterator for Reader {
    type Item = RecFrame;
    fn next(&mut self) -> Option<RecFrame> {
        let f32s = |r: &mut BufReader<File>, n: usize| -> Option<Vec<f32>> {
            let mut b = vec![0u8; n * 4];
            r.read_exact(&mut b).ok()?;
            Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let mut len = [0u8; 4];
        self.r.read_exact(&mut len).ok()?;
        let g = f32s(&mut self.r, 3)?;
        let (pose, weight) = if self.v3 {
            let pz = f32s(&mut self.r, 12)?;
            let mut w = [0u8; 2];
            self.r.read_exact(&mut w).ok()?;
            let pose = (!pz[0].is_nan()).then(|| Pose {
                r: [[pz[0], pz[1], pz[2]], [pz[3], pz[4], pz[5]], [pz[6], pz[7], pz[8]]],
                t: [pz[9], pz[10], pz[11]],
            });
            (pose, u16::from_le_bytes(w))
        } else {
            (None, 0)
        };
        let mut packed = vec![0u8; u32::from_le_bytes(len) as usize];
        self.r.read_exact(&mut packed).ok()?;
        let bytes = lz4_flex::decompress_size_prepended(&packed).ok()?;
        if bytes.len() != W * H * 2 + W2 * H2 {
            return None;
        }
        let depth = bytes[..W * H * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32 / 1000.0).collect();
        let gray = bytes[W * H * 2..].iter().map(|&b| if b == 0 { f32::NAN } else { (b - 1) as f32 / 254.0 }).collect();
        Some(RecFrame { depth, gray, grav: (!g[0].is_nan()).then(|| [g[0], g[1], g[2]]), pose, weight })
    }
}
