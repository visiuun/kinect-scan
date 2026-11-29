#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod fix;
mod fusion;
mod record;
mod kinect;
mod mesh;
mod setup;
mod track;

use eframe::egui::{self, Align, Color32, ColorImage, FontId, Layout, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Vec2};
use fusion::*;
use track::*;
use kinect::*;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

// ───────────────────────── palette ─────────────────────────
const BG: Color32 = Color32::BLACK;
const LINE: Color32 = Color32::from_gray(30);
const DIM: Color32 = Color32::from_gray(105);
const FG: Color32 = Color32::from_gray(232);
const ACCENT: Color32 = Color32::from_rgb(0, 224, 198);
const WARN: Color32 = Color32::from_rgb(255, 176, 32);
const BAD: Color32 = Color32::from_rgb(255, 72, 88);

/// The reconstruction lives here so export can read it on its own thread.
static VOLUME: RwLock<Option<Volume>> = RwLock::new(None);

// ───────────────────────── shared state ─────────────────────────
#[derive(Clone, Copy, PartialEq)]
enum Action {
    None,
    Repair,
    AllowDriver,
    Restart,
}

#[derive(Clone, PartialEq)]
enum Status {
    Setup(String),
    Error(String),
    Waiting { title: String, hint: String, action: Action },
    Connecting,
    Running,
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Idle,
    Scanning,
    Paused,
}

#[derive(Clone, Copy, PartialEq)]
enum Cmd {
    Start,
    Pause,
    Resume,
    Reset,
    Undo,
    Fix,
    Sweep,
}

/// Panorama sweep: the motor tilts the Kinect through its range while it stands still, so the
/// camera motion is known exactly (pure tilt, measured by the accelerometer) - nothing can slide.
#[derive(Clone, Copy, PartialEq)]
enum SweepState {
    Moving,
    Settling,
    Capturing(u32),
}

/// Evenly spaced motor angles across the Kinect's -27..+27 degree range.
fn sweep_stops(n: usize) -> Vec<i32> {
    let n = n.max(2);
    (0..n).map(|i| (-27.0 + 54.0 * i as f32 / (n - 1) as f32).round() as i32).collect()
}
const PANO_STEPS: [(&str, usize); 3] = [("7", 7), ("13", 13), ("19", 19)];
const PANO_FRAMES: [(&str, u32); 3] = [("15", 15), ("30", 30), ("60", 60)];

struct Sweep {
    /// motor angles to stop at
    stops: Vec<i32>,
    /// frames fused at each stop
    frames: u32,
    /// index into `stops`; == len means returning to the start angle
    i: usize,
    state: SweepState,
    since: Instant,
    base_pose: Pose,
    base_g: V3,
    return_to: i32,
    /// accelerometer readings summed while parked (averaging beats its noise)
    g_sum: V3,
    g_n: u32,
    /// previous stop (depth, pose) and measured stop-to-stop motions, for pivot calibration
    prev: Option<(Vec<f32>, Pose)>,
    rels: Vec<Pose>,
}

/// Camera pitch (tilt up = positive) from a gravity reading in camera space.
fn pitch_of(g: V3) -> f32 {
    (-g[2]).atan2(g[1])
}

/// Where the tilt motor's pivot sits relative to the depth camera (camera space: y down).
/// The sensor bar pivots at its neck, a few cm below the lenses. Starts from an estimate and is
/// measured from every panorama sweep (see `calibrate_pivot`), then saved.
/// Measured on a Kinect 360: the whole sensor tilts from the hinge in its base, ~17 cm below
/// the depth camera and ~2 cm in front of it.
static TILT_PIVOT: RwLock<V3> = RwLock::new([0.0, 0.17, 0.023]);

fn pivot_file() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    base.join("KinectScan").join("tilt_pivot.txt")
}

fn load_pivot() {
    if let Ok(t) = std::fs::read_to_string(pivot_file()) {
        let v: Vec<f32> = t.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if v.len() == 3 && v.iter().all(|x| x.is_finite() && x.abs() < 0.2) {
            *TILT_PIVOT.write().unwrap() = [v[0], v[1], v[2]];
        }
    }
}

/// Solve for the pivot from measured stop-to-stop motions: a pure tilt R about pivot P moves the
/// camera by t = (I - R) P. Only the up/down and forward/back position of the pivot is observable.
fn fit_pivot(rels: &[Pose]) -> Option<V3> {
    let mut a = [[0f64; 3]; 3];
    let mut b = [0f64; 3];
    let mut spread = 0f32;
    for rel in rels {
        spread += rel.angle_to(&Pose::IDENTITY);
        let m: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (if i == j { 1.0 } else { 0.0 }) - rel.r[i][j] as f64));
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += (0..3).map(|k| m[k][i] * m[k][j]).sum::<f64>();
            }
            b[i] += (0..3).map(|k| m[k][i] * rel.t[k] as f64).sum::<f64>();
        }
    }
    if rels.len() < 3 || spread < 0.2 {
        return None;
    }
    a[0][0] += 1.0;
    for i in 0..3 {
        a[i][i] += 1e-6;
    }
    let det = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = det(&a);
    if d.abs() < 1e-15 {
        return None;
    }
    let solve = |col: usize| {
        let mut m = a;
        for r in 0..3 {
            m[r][col] = b[r];
        }
        (det(&m) / d) as f32
    };
    let p = [0.0, solve(1), solve(2)];
    (p[1] > 0.0 && p[1] < 0.30 && p[2].abs() < 0.10).then_some(p)
}

/// Solve for the pivot from where the refined camera actually ended up at each sweep stop:
/// a pure tilt about pivot P moves the camera by (I - R) P.
fn calibrate_pivot(base: &Pose, samples: &[Pose]) -> Option<V3> {
    let mut a = [[0f64; 3]; 3];
    let mut b = [0f64; 3];
    let mut spread = 0f32;
    for s in samples {
        let rel = base.inverse().then(s);
        spread = spread.max(rel.angle_to(&Pose::IDENTITY));
        // A = I - R
        let m: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (if i == j { 1.0 } else { 0.0 }) - rel.r[i][j] as f64));
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += (0..3).map(|k| m[k][i] * m[k][j]).sum::<f64>();
            }
            b[i] += (0..3).map(|k| m[k][i] * rel.t[k] as f64).sum::<f64>();
        }
    }
    if samples.len() < 3 || spread < 0.25 {
        return None;
    }
    // the pivot axis runs left-right, so its x position is unobservable: keep it at 0
    a[0][0] += 10.0;
    for i in 0..3 {
        a[i][i] += 1e-4;
    }
    let det = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = det(&a);
    if d.abs() < 1e-12 {
        return None;
    }
    let solve = |col: usize| {
        let mut m = a;
        for r in 0..3 {
            m[r][col] = b[r];
        }
        (det(&m) / d) as f32
    };
    let p = [solve(0), solve(1), solve(2)];
    // plausible for a Kinect v1: pivot below the lens, within a few cm
    (p[1] > 0.0 && p[1] < 0.10 && p[2].abs() < 0.06).then_some(p)
}

/// Pose of the camera after the motor tilts it by `delta` radians from `base`.
fn tilted(base: &Pose, delta: f32) -> Pose {
    let (s, c) = delta.sin_cos();
    let r = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
    let rot = Pose { r, t: [0.0; 3] };
    // rotate about the pivot: x' = R (x - P) + P
    let pivot = *TILT_PIVOT.read().unwrap();
    let t = sub(pivot, rot.rot(pivot));
    base.then(&Pose { r, t })
}

#[derive(Clone, Copy, PartialEq)]
struct Area {
    size: f32,
    dist: f32,
    lift: f32,
    res: usize,
    color: bool,
    room: bool,
}

impl Area {
    fn center(&self) -> V3 {
        [0.0, -self.lift, self.dist]
    }
}

const PRESETS: [(&str, &str, f32, f32); 4] = [
    ("Small", "Objects up to 40 cm, fixed box.", 0.5, 1.05),
    ("Medium", "Objects up to 80 cm, fixed box.", 1.0, 1.5),
    ("Person", "Head to toe, fixed box.", 2.0, 2.6),
    ("Room", "No box: walk around and turn freely. The model grows as you go.", 0.0, 0.0),
];
/// Room mode voxel size for each detail level.
fn room_voxel(res: usize) -> f32 {
    match res {
        128 => 0.02,
        192 => 0.015,
        256 => 0.01,
        _ => 0.0075,
    }
}
/// Maximum depth used in each mode (Kinect depth gets noisy far away).
fn max_depth(room: bool) -> f32 {
    if room {
        4.0
    } else {
        4.5
    }
}
const DETAIL: [(&str, usize); 4] = [("Low", 128), ("Normal", 192), ("High", 256), ("Ultra", 320)];

#[derive(Clone, Copy, PartialEq)]
struct Orbit {
    yaw: f32,
    pitch: f32,
    dist: f32,
}

#[derive(Default)]
struct ExportState {
    busy: bool,
    msg: Option<(String, bool)>,
    last: Option<PathBuf>,
}

struct Shared {
    status: Status,
    retry: bool,
    action_req: Option<Action>,
    live: Option<ColorImage>,
    model: Option<ColorImage>,
    area: Area,
    phase: Phase,
    cmd: Option<Cmd>,
    pose: Pose,
    box_o: V3,
    box_s: f32,
    room: bool,
    mem_mb: usize,
    full: bool,
    tracking: bool,
    lost_for: u32,
    blind: bool,
    fast: bool,
    weak: bool,
    snapped: bool,
    undo_age: Option<f32>,
    fixing: Option<(f32, String)>,
    sweep_status: Option<String>,
    pano_steps: usize,
    pano_frames: u32,
    note: Option<(String, Instant)>,
    fix_msg: Option<(String, bool)>,
    rec_frames: usize,
    fused: u32,
    fps: f32,
    ms: f32,
    orbit: Orbit,
    /// point the viewer orbits around (None = middle of the model)
    orbit_target: Option<V3>,
    orbit_dirty: bool,
    show_color: bool,
    angle: Option<i32>,
    tilt_request: Option<i32>,
    scan_up: V3,
    grav_world: Option<V3>,
    export: ExportState,
}

type Sh = Arc<Mutex<Shared>>;

fn set_status(sh: &Sh, ctx: &egui::Context, s: Status) {
    let mut g = sh.lock().unwrap();
    if g.status != s {
        g.status = s;
        ctx.request_repaint();
    }
}

fn wait_retry(sh: &Sh) {
    loop {
        if std::mem::take(&mut sh.lock().unwrap().retry) {
            return;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

// ───────────────────────── sensor worker ─────────────────────────
fn worker(sh: Sh, ctx: egui::Context) {
    loop {
        if !setup::sdk_installed() {
            let p = |m: String| set_status(&sh, &ctx, Status::Setup(m));
            p("Preparing Kinect driver setup".into());
            if let Err(e) = setup::install(&p) {
                set_status(&sh, &ctx, Status::Error(e));
                wait_retry(&sh);
                continue;
            }
        }
        let nui = match Nui::load() {
            Ok(n) => n,
            Err(e) => {
                set_status(&sh, &ctx, Status::Error(e));
                wait_retry(&sh);
                continue;
            }
        };
        loop {
            let req = sh.lock().unwrap().action_req.take();
            match req {
                Some(Action::Repair) => {
                    set_status(&sh, &ctx, Status::Setup("Repairing drivers - approve the Windows admin prompt".into()));
                    if let Err(e) = setup::repair(&setup::diagnose().problem_ids) {
                        set_status(&sh, &ctx, Status::Error(e));
                        wait_retry(&sh);
                    }
                }
                Some(Action::AllowDriver) => {
                    set_status(&sh, &ctx, Status::Setup("Allowing the Kinect driver - approve the Windows admin prompt".into()));
                    if let Err(e) = setup::allow_kinect_driver() {
                        set_status(&sh, &ctx, Status::Error(e));
                        wait_retry(&sh);
                    }
                }
                Some(Action::Restart) => setup::restart_pc(),
                _ => {}
            }

            let d = setup::diagnose();
            let waiting = |title: &str, hint: String, action: Action| Status::Waiting { title: title.into(), hint, action };
            let blocked = if !d.motor && !d.camera && !d.audio {
                Some(waiting("No Kinect detected", "Plug the Kinect into USB and its power adapter into a wall outlet.".into(), Action::None))
            } else if d.camera_code == Some(39) && setup::hvci_configured_on() {
                Some(waiting(
                    "Windows is blocking the camera driver",
                    "Windows 11 'Memory Integrity' (Core Isolation) refuses to load Microsoft's original Kinect camera driver. Click below to allow it - this turns Memory Integrity off - then restart your PC.".into(),
                    Action::AllowDriver,
                ))
            } else if d.camera_code == Some(39) {
                Some(waiting("Restart to finish", "The Kinect driver is now allowed. Restart your PC once and the camera will start.".into(), Action::Restart))
            } else if let Some(p) = &d.problem {
                Some(waiting("Driver not ready", format!("{p}. Click Repair drivers, or unplug and replug the USB cable."), Action::Repair))
            } else if !d.camera {
                Some(waiting("Camera not visible", "Only part of the Kinect shows up on USB. Check the power adapter, then unplug and replug the USB cable.".into(), Action::Repair))
            } else if nui.count() < 1 {
                Some(waiting("Waking sensor", "Kinect found on USB - waiting for it to come online.".into(), Action::Repair))
            } else {
                None
            };
            if let Some(s) = blocked {
                set_status(&sh, &ctx, s);
                std::thread::sleep(Duration::from_millis(1500));
                continue;
            }

            set_status(&sh, &ctx, Status::Connecting);
            let hr = unsafe { (nui.initialize)(INIT_DEPTH | INIT_COLOR) };
            if hr < 0 {
                set_status(&sh, &ctx, waiting(
                    "Sensor failed to start",
                    format!("Error 0x{:08X}. Close other apps using the Kinect (like Kinect OLED), or replug it. Retrying...", hr as u32),
                    Action::Repair,
                ));
                std::thread::sleep(Duration::from_secs(2));
                continue;
            }
            session(&nui, &sh, &ctx);
            unsafe { (nui.shutdown)() };
            let mut g = sh.lock().unwrap();
            g.live = None;
            g.angle = None;
            if g.phase == Phase::Scanning {
                g.phase = Phase::Paused;
                g.orbit_dirty = true;
            }
        }
    }
}

/// Depth pixel (SDK / mirrored coordinates) -> colour pixel, interpolated from a table of SDK calls.
struct ColorLut {
    tab: Vec<[f32; 2]>,
}

const LGX: usize = 33;
const LGY: usize = 25;
const LGD: usize = 12;
const ID0: f32 = 1.0 / 0.4;
const ID1: f32 = 1.0 / 5.0;

impl ColorLut {
    fn build(nui: &Nui) -> Option<Self> {
        let f = nui.depth_to_color?;
        let mut tab = Vec::with_capacity(LGX * LGY * LGD);
        for k in 0..LGD {
            let inv = ID0 + (ID1 - ID0) * k as f32 / (LGD - 1) as f32;
            let mm = (1000.0 / inv) as u16;
            for gy in 0..LGY {
                for gx in 0..LGX {
                    let (mut cx, mut cy) = (0i32, 0i32);
                    let hr = unsafe { f(RES_640X480, RES_640X480, std::ptr::null(), (gx * 20).min(639) as i32, (gy * 20).min(479) as i32, mm << 3, &mut cx, &mut cy) };
                    if hr < 0 {
                        return None;
                    }
                    tab.push([cx as f32, cy as f32]);
                }
            }
        }
        Some(Self { tab })
    }

    #[inline]
    fn map(&self, u: usize, v: usize, d: f32) -> [f32; 2] {
        let gx = (u as f32 / 20.0).min((LGX - 1) as f32 - 1e-3);
        let gy = (v as f32 / 20.0).min((LGY - 1) as f32 - 1e-3);
        let gd = (((1.0 / d) - ID0) / (ID1 - ID0) * (LGD - 1) as f32).clamp(0.0, (LGD - 1) as f32 - 1e-3);
        let (x0, y0, d0) = (gx as usize, gy as usize, gd as usize);
        let (ax, ay, ad) = (gx - x0 as f32, gy - y0 as f32, gd - d0 as f32);
        let at = |x: usize, y: usize, k: usize| self.tab[(k * LGY + y) * LGX + x];
        let mut out = [0f32; 2];
        for c in 0..2 {
            let mut acc = 0.0;
            for k in 0..2 {
                let a = at(x0, y0, d0 + k)[c] * (1.0 - ax) + at(x0 + 1, y0, d0 + k)[c] * ax;
                let b = at(x0, y0 + 1, d0 + k)[c] * (1.0 - ax) + at(x0 + 1, y0 + 1, d0 + k)[c] * ax;
                acc += (a * (1.0 - ay) + b * ay) * if k == 0 { 1.0 - ad } else { ad };
            }
            out[c] = acc;
        }
        out
    }
}

/// Colour seen by every (un-mirrored) depth pixel.
fn colorize(depth: &[f32], raw: &[u8], lut: &ColorLut) -> Vec<[u8; 4]> {
    let mut out = vec![[0u8; 4]; W * H];
    out.par_chunks_mut(W).enumerate().for_each(|(y, row)| {
        for x in 0..W {
            let d = depth[y * W + x];
            if d <= 0.0 {
                continue;
            }
            let [cx, cy] = lut.map(W - 1 - x, y, d);
            let (ix, iy) = (cx.round() as i32, cy.round() as i32);
            if ix < 0 || iy < 0 || ix >= W as i32 || iy >= H as i32 {
                continue;
            }
            let o = (iy as usize * W + ix as usize) * 4;
            row[x] = [raw[o + 2], raw[o + 1], raw[o], 255];
        }
    });
    out
}

fn shade(maps: &RayMaps, eye: V3, use_color: bool) -> ColorImage {
    let mut px = vec![0u8; maps.w * maps.h * 4];
    px.par_chunks_mut(maps.w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..maps.w {
            let i = y * maps.w + x;
            let o = &mut row[x * 4..x * 4 + 4];
            o[3] = 255;
            let v = maps.v[i];
            if v[0].is_nan() {
                continue;
            }
            let dir = norm(sub(v, eye));
            let l = (-dot(maps.n[i], dir)).max(0.0);
            let k = 0.08 + 0.92 * l.powf(1.25);
            let c = maps.c[i];
            let base = if use_color && c != [0, 0, 0] { [c[0] as f32, c[1] as f32, c[2] as f32] } else { [222.0, 228.0, 234.0] };
            let kk = if use_color && c != [0, 0, 0] { 0.35 + 0.65 * k } else { k };
            for ch in 0..3 {
                o[ch] = (base[ch] * kk).min(255.0) as u8;
            }
        }
    });
    ColorImage::from_rgba_unmultiplied([maps.w, maps.h], &px)
}

fn default_orbit(area: &Area) -> Orbit {
    match VOLUME.read().unwrap().as_ref() {
        Some(v) if v.is_room() => Orbit { yaw: 0.0, pitch: 0.7, dist: v.extent() * 1.1 },
        _ => Orbit { yaw: 0.0, pitch: 0.0, dist: area.dist },
    }
}

fn orbit_pose(o: &Orbit, target: V3) -> Pose {
    let fwd = [o.yaw.sin() * o.pitch.cos(), o.pitch.sin(), o.yaw.cos() * o.pitch.cos()];
    Pose::look_at(sub(target, mul(fwd, o.dist)), target)
}

fn session(nui: &Nui, sh: &Sh, ctx: &egui::Context) {
    let color = nui.open(IMG_COLOR, RES_640X480);
    let Some(depth) = nui.open(IMG_DEPTH, RES_640X480) else {
        set_status(sh, ctx, Status::Waiting { title: "Depth camera did not start".into(), hint: "Retrying... replug the Kinect if this persists.".into(), action: Action::Repair });
        std::thread::sleep(Duration::from_secs(2));
        return;
    };
    let lut = ColorLut::build(nui);
    let accel = nui.accelerometer();
    let mut grav_cam: Option<V3> = None;
    let mut grav_world: Option<V3> = sh.lock().unwrap().grav_world;
    {
        let mut g = sh.lock().unwrap();
        g.status = Status::Running;
        g.angle = nui.angle();
        g.tilt_request = None;
    }
    ctx.request_repaint();

    let mut raw = vec![0u8; W * H * 4];
    let mut have_color = false;
    let mut tmp = vec![0f32; W * H];
    let mut dm = vec![0f32; W * H];
    let mut orbit_maps = RayMaps::new(W, H);
    let mut orbit_fast = RayMaps::new(W2, H2);
    let mut hq_at: Option<Instant> = None;
    let mut pose = sh.lock().unwrap().pose;
    let mut fused = sh.lock().unwrap().fused;
    let mut tracker = Tracker::new(pose);
    let mut tilt_rate = 0f32; // smoothed degrees per frame
    // restore points for Undo: (map, tracker, frames fused, when)
    let mut snaps: Vec<(Volume, Tracker, u32, Instant, usize)> = Vec::new();
    let mut sweep: Option<Sweep> = None;
    let mut sweep_begin = false;
    let mut fix_rx: Option<std::sync::mpsc::Receiver<Result<(Volume, Pose, fix::Report), String>>> = None;
    let mut last_snap = Instant::now();
    let mut recorder: Option<record::Recorder> = None;
    let mut need_maps = fused > 0; // resuming after a reconnect: rebuild the model view
    let mut last_frame = Instant::now();
    let mut last_tilt = Instant::now() - Duration::from_secs(5);
    let mut last_angle = Instant::now();
    let (mut fcount, mut fps_t) = (0u32, Instant::now());

    loop {
        let (cmd, area, mut phase, show_color, tilt_req) = {
            let mut g = sh.lock().unwrap();
            (g.cmd.take(), g.area, g.phase, g.show_color, g.tilt_request)
        };
        match cmd {
            Some(c @ (Cmd::Start | Cmd::Sweep)) if c == Cmd::Start || phase == Phase::Idle => {
                sweep_begin = c == Cmd::Sweep;
                grav_world = None;
                *VOLUME.write().unwrap() = Some(if area.room { Volume::new_room(room_voxel(area.res)) } else { Volume::new_box(area.res, area.size, area.center()) });
                pose = Pose::IDENTITY;
                tracker = Tracker::new(pose);
                fused = 0;
                phase = Phase::Scanning;
                snaps.clear();
                last_snap = Instant::now();
                recorder = record::Recorder::start(false);
                let mut g = sh.lock().unwrap();
                let (s, c) = (g.angle.unwrap_or(0) as f32).to_radians().sin_cos();
                g.scan_up = [0.0, -c, s]; // replaced by the accelerometer on the first frame
                g.grav_world = None;
                g.export.msg = None;
            }
            Some(Cmd::Pause) => {
                phase = Phase::Paused;
                sweep = None;
                let mut g = sh.lock().unwrap();
                g.orbit = default_orbit(&area);
                g.orbit_target = None;
                g.orbit_dirty = true;
            }
            Some(Cmd::Resume) => {
                phase = Phase::Scanning;
                if recorder.is_none() && fused > 0 {
                    recorder = record::Recorder::start(true);
                    if let Some(r) = recorder.as_mut() {
                        r.sent = sh.lock().unwrap().rec_frames;
                    }
                }
            }
            Some(Cmd::Fix) => {
                if fix_rx.is_none() {
                    if let Some(r) = recorder.take() {
                        sh.lock().unwrap().rec_frames = r.sent;
                    }
                    std::thread::sleep(Duration::from_millis(600)); // let the recorder finish writing
                    if let Some(template) = VOLUME.read().unwrap().as_ref().map(|v| v.empty_like()) {
                        let (tx, rx) = std::sync::mpsc::channel();
                        fix_rx = Some(rx);
                        let (sh2, ctx2) = (sh.clone(), ctx.clone());
                        sh.lock().unwrap().fixing = Some((0.0, "Starting".into()));
                        std::thread::spawn(move || {
                            let progress = |p: f32, m: String| {
                                sh2.lock().unwrap().fixing = Some((p, m));
                                ctx2.request_repaint();
                            };
                            let _ = tx.send(fix::auto_fix(&record::path(), &template, &progress));
                        });
                    }
                }
            }
            Some(Cmd::Sweep) => {
                sweep_begin = true;
                phase = Phase::Scanning;
            }
            Some(Cmd::Undo) => {
                if let Some((v, t, f, _, sent)) = snaps.pop() {
                    if let Some(r) = recorder.as_mut() {
                        r.rewind(sent);
                    }
                    *VOLUME.write().unwrap() = Some(v);
                    tracker = t;
                    pose = tracker.pose;
                    fused = f;
                    phase = Phase::Paused;
                    last_snap = Instant::now();
                    let mut g = sh.lock().unwrap();
                    g.orbit = default_orbit(&area);
                    g.orbit_target = None;
                    g.orbit_dirty = true;
                }
            }
            Some(Cmd::Reset) => {
                *VOLUME.write().unwrap() = None;
                phase = Phase::Idle;
                fused = 0;
                pose = Pose::IDENTITY;
                tracker = Tracker::new(pose);
                recorder = None;
                snaps.clear();
                sh.lock().unwrap().model = None;
            }
            Some(Cmd::Start) | None => {}
        }
        if cmd.is_some() {
            let mut g = sh.lock().unwrap();
            g.phase = phase;
            g.fused = fused;
            g.pose = pose;
            ctx.request_repaint();
        }

        // start a panorama sweep: first tilt all the way down
        if std::mem::take(&mut sweep_begin) && sweep.is_none() {
            let g = accel.as_ref().and_then(|a| a.read());
            if let Some(g) = g {
                let (steps, frames) = {
                    let g = sh.lock().unwrap();
                    (g.pano_steps, g.pano_frames)
                };
                let stops = sweep_stops(steps);
                sweep = Some(Sweep {
                    stops: stops.clone(),
                    frames,
                    i: 0,
                    state: SweepState::Moving,
                    since: Instant::now(),
                    base_pose: tracker.pose,
                    base_g: g,
                    return_to: nui.angle().unwrap_or(0),
                    g_sum: [0.0; 3],
                    g_n: 0,
                    prev: None,
                    rels: Vec::new(),
                });
                unsafe { (nui.set_angle)(stops[0]) };
                last_tilt = Instant::now();
            }
        }

        // Auto-fix finished?
        if let Some(rx) = &fix_rx {
            if let Ok(res) = rx.try_recv() {
                fix_rx = None;
                let mut g = sh.lock().unwrap();
                g.fixing = None;
                match res {
                    Ok((v, last, r)) => {
                        *VOLUME.write().unwrap() = Some(v);
                        pose = last;
                        tracker = Tracker::new(pose);
                        need_maps = true;
                        snaps.clear();
                        g.rec_frames = r.frames;
                        g.fix_msg = Some((
                            if r.loops == 0 {
                                format!("No revisited places found to correct against ({} keyframes). Map rebuilt as is.", r.keyframes)
                            } else {
                                format!("Fixed: {} loop closures, path corrected by up to {:.0} cm.", r.loops, r.max_shift_cm)
                            },
                            true,
                        ));
                    }
                    Err(e) => g.fix_msg = Some((e, false)),
                }
                g.orbit_dirty = true;
                ctx.request_repaint();
            }
        }

        // tilt motor (only between scans)
        if let Some(t) = tilt_req {
            if phase == Phase::Idle && last_tilt.elapsed() > Duration::from_millis(1300) {
                sh.lock().unwrap().tilt_request = None;
                unsafe { (nui.set_angle)(t.clamp(-27, 27)) };
                last_tilt = Instant::now();
                last_angle = Instant::now() - Duration::from_secs(5);
            } else if phase != Phase::Idle {
                sh.lock().unwrap().tilt_request = None;
            }
        }
        if phase == Phase::Idle && last_angle.elapsed() > Duration::from_millis(700) {
            if let Some(a) = nui.angle() {
                sh.lock().unwrap().angle = Some(a);
            }
            last_angle = Instant::now();
        }

        let mut got = false;
        if let Some(c) = color {
            got |= nui.with_frame(c, |px, pitch| {
                if px.len() >= pitch * H {
                    for y in 0..H {
                        raw[y * W * 4..(y + 1) * W * 4].copy_from_slice(&px[y * pitch..y * pitch + W * 4]);
                    }
                    have_color = true;
                }
            });
        }

        let got_depth = nui.with_frame(depth, |px, pitch| {
            if px.len() < pitch * H {
                return;
            }
            for y in 0..H {
                for x in 0..W {
                    let o = y * pitch + x * 2;
                    let mm = u16::from_le_bytes([px[o], px[o + 1]]) >> 3;
                    // the SDK delivers a mirror image; un-mirror so geometry isn't flipped
                    tmp[y * W + (W - 1 - x)] = if (400..=4500).contains(&mm) { mm as f32 / 1000.0 } else { 0.0 };
                }
            }
        });
        got |= got_depth;

        if got_depth {
            fcount += 1;
            // drop "flying pixels" on depth edges
            dm.par_chunks_mut(W).enumerate().for_each(|(y, row)| {
                for x in 0..W {
                    let d = tmp[y * W + x];
                    row[x] = d;
                    if d <= 0.0 || x == 0 || y == 0 || x == W - 1 || y == H - 1 {
                        row[x] = if x == 0 || y == 0 || x == W - 1 || y == H - 1 { 0.0 } else { d };
                        continue;
                    }
                    let lim = 0.03 * d;
                    for nb in [tmp[y * W + x - 1], tmp[y * W + x + 1], tmp[(y - 1) * W + x], tmp[(y + 1) * W + x]] {
                        if nb > 0.0 && (nb - d).abs() > lim {
                            row[x] = 0.0;
                            break;
                        }
                    }
                }
            });

            let mut model_img = None;
            let mut ms = None;
            let mut tracking = true;
            let mut blind = false;
            if phase == Phase::Scanning {
                let mut guard = VOLUME.write().unwrap();
                if let Some(vol) = guard.as_mut() {
                    let t0 = Instant::now();
                    if need_maps {
                        tracker.refresh(vol);
                        need_maps = false;
                    }
                    let max_d = max_depth(vol.is_room());
                    // colour seen by each depth pixel: used for visual tracking and for texture
                    let rgb = match (&lut, have_color) {
                        (Some(l), true) => Some(colorize(&dm, &raw, l)),
                        _ => None,
                    };
                    let frame = make_frame(&dm, rgb.as_deref());
                    let mut used_weight = 0u16;
                    // accelerometer (lightly smoothed against hand jitter)
                    if let Some(a) = accel.as_ref().and_then(|a| a.read()) {
                        if let Some(prev) = grav_cam {
                            let deg = dot(prev, a).clamp(-1.0, 1.0).acos().to_degrees();
                            tilt_rate = tilt_rate * 0.7 + deg * 0.3;
                        }
                        grav_cam = Some(match grav_cam {
                            Some(g) => norm(add(mul(g, 0.5), mul(a, 0.5))),
                            None => a,
                        });
                    }
                    let grav = match (grav_cam, grav_world) {
                        (Some(a), Some(g)) => Some((a, g)),
                        _ => None,
                    };
                    // panorama sweep: only track/fuse while the motor is parked at a stop
                    let mut parked = true;
                    if let Some(sw) = sweep.as_mut() {
                        let g_now = accel.as_ref().and_then(|a| a.read());
                        match sw.state {
                            SweepState::Moving => {
                                parked = false;
                                if sw.since.elapsed() > Duration::from_millis(1500) {
                                    sw.state = SweepState::Settling;
                                    sw.since = Instant::now();
                                    sw.g_sum = [0.0; 3];
                                    sw.g_n = 0;
                                }
                            }
                            SweepState::Settling => {
                                parked = false;
                                // let the motor's wobble die down, then average the tilt readings
                                if let (Some(a), true) = (g_now, sw.since.elapsed() > Duration::from_millis(250)) {
                                    sw.g_sum = add(sw.g_sum, a);
                                    sw.g_n += 1;
                                }
                                if sw.g_n >= 15 || sw.since.elapsed() > Duration::from_millis(2500) {
                                    if sw.g_n > 0 {
                                        let a = norm(sw.g_sum);
                                        // tilt from the accelerometer, then fine-tuned against the map
                                        // (only the angle may change, so nothing can slide)
                                        let base = sw.base_pose;
                                        let make = |d: f32| tilted(&base, d);
                                        let d_acc = pitch_of(a) - pitch_of(sw.base_g);
                                        let d = if fused > 0 { tracker.refine_tilt(&frame, vol, max_d, d_acc, &make) } else { d_acc };
                                        let seed = make(d);
                                        tracker.seed(seed, vol);
                                        pose = seed;
                                    }
                                    if sw.i < sw.stops.len() {
                                        sw.state = SweepState::Capturing(sw.frames);
                                    } else {
                                        // done: learn the pivot from this sweep for next time
                                        if let Some(p) = fit_pivot(&sw.rels) {
                                            let old = *TILT_PIVOT.read().unwrap();
                                            let new = [0.0, 0.5 * old[1] + 0.5 * p[1], 0.5 * old[2] + 0.5 * p[2]];
                                            *TILT_PIVOT.write().unwrap() = new;
                                            let _ = std::fs::create_dir_all(pivot_file().parent().unwrap());
                                            let _ = std::fs::write(pivot_file(), format!("{} {} {}", new[0], new[1], new[2]));
                                            sh.lock().unwrap().note = Some((format!("Sweep done. Tilt pivot measured: {:.1} cm below the lens (used from now on).", new[1] * 100.0), Instant::now()));
                                        } else {
                                            sh.lock().unwrap().note = Some(("Sweep done.".into(), Instant::now()));
                                        }
                                        sweep = None;
                                    }
                                }
                            }
                            SweepState::Capturing(_) => {}
                        }
                    }
                    let sweep_capture = sweep.as_ref().is_some_and(|sw| matches!(sw.state, SweepState::Capturing(_)));
                    let state = if !parked {
                        TrackState::Ok { fuse: false }
                    } else if sweep_capture {
                        // the motor only tilts and the accelerometer measures it: trust that pose.
                        // (refining it with ICP lets it slide along flat walls -> steps)
                        TrackState::Ok { fuse: true }
                    } else if fused == 0 {
                        // start only once there is real content inside the box
                        let n = frame.lv[0].v.iter().filter(|p| p[2] > 0.0 && p[2] <= max_d && vol.contains(**p)).count();
                        if n >= 1500 { TrackState::Ok { fuse: true } } else { TrackState::NoDepth }
                    } else {
                        tracker.track(&frame, vol, max_d, grav)
                    };
                    tracking = matches!(state, TrackState::Ok { .. });
                    blind = state == TrackState::NoDepth;
                    if let (TrackState::Ok { fuse }, true) = (state, parked) {
                        if fused == 0 {
                            // world gravity (the first frame may already be tilted by a sweep)
                            grav_world = grav_cam.map(|g| tracker.pose.rot(g));
                            let mut g = sh.lock().unwrap();
                            g.grav_world = grav_world;
                            if let Some(gw) = grav_world {
                                g.scan_up = mul(gw, -1.0);
                            }
                        }
                        pose = tracker.pose;
                        // only confident frames go into the map
                        if fuse {
                            // edge-preserving smoothing irons out the Kinect's depth terraces
                            let smooth = bilateral_r(&dm, 3);
                            vol.allocate(&smooth, &pose, max_d);
                            // colour is always fused (visual tracking needs it); the setting only hides it
                            used_weight = if fused == 0 || sweep_capture { FULL } else { tracker.fuse_weight };
                            vol.integrate(&smooth, rgb.as_deref(), &pose, max_d, used_weight);
                            fused += 1;
                        }
                        tracker.update_model(vol, &frame);
                        // restore point every few seconds of good tracking
                        if fuse && fused > 10 && last_snap.elapsed() > Duration::from_secs(3) {
                            let keep = if vol.memory_mb() > 300 { 2 } else { 5 };
                            snaps.push((vol.clone(), tracker.clone(), fused, Instant::now(), recorder.as_ref().map_or(0, |r| r.sent + 1)));
                            while snaps.len() > keep {
                                snaps.remove(0);
                            }
                            last_snap = Instant::now();
                        }
                    }
                    // sweep: after a few frames at this stop, tilt to the next one
                    if let Some(sw) = sweep.as_mut() {
                        if let SweepState::Capturing(left) = sw.state {
                            if left > 1 {
                                sw.state = SweepState::Capturing(left - 1);
                            } else {
                                // how did the camera really move since the previous stop?
                                if let Some((pd, pp)) = &sw.prev {
                                    let fa = make_frame(pd, None);
                                    let (p, s) = align_frames(&fa, pp, &frame, &pose);
                                    let rel = pp.inverse().then(&p);
                                    if s.quality == Quality::Good && rel.angle_to(&Pose::IDENTITY) < 0.15 {
                                        sw.rels.push(rel);
                                    }
                                }
                                sw.prev = Some((dm.clone(), pose));
                                sw.i += 1;
                                let target = sw.stops.get(sw.i).copied().unwrap_or(sw.return_to);
                                unsafe { (nui.set_angle)(target) };
                                last_tilt = Instant::now();
                                sw.state = SweepState::Moving;
                                sw.since = Instant::now();
                            }
                        }
                    }
                    // record the raw frame plus the path we chose (Auto-fix rebuilds from this)
                    if let Some(r) = recorder.as_mut() {
                        let p = tracking.then_some(tracker.pose);
                        r.frame(&dm, frame.gray_for_record(), grav_cam, p.as_ref(), used_weight);
                    }
                    model_img = Some(shade(&tracker.maps, pose.t, show_color));
                    ms = Some(t0.elapsed().as_secs_f32() * 1000.0);
                }
            }

            // live view: what's inside the scan box shows in teal
            let (bo, bs, room, mem_mb, full) = match VOLUME.read().unwrap().as_ref() {
                Some(v) => match v.bounds {
                    Some((lo, hi)) => (lo, hi[0] - lo[0], false, v.memory_mb(), v.full),
                    None => ([0.0; 3], 0.0, true, v.memory_mb(), v.full),
                },
                None if area.room => ([0.0; 3], 0.0, true, 0, false),
                None => (sub(area.center(), [area.size / 2.0; 3]), area.size, false, 0, false),
            };
            let live_max = max_depth(room);
            let live_pose = if phase == Phase::Idle { Pose::IDENTITY } else { pose };
            let mut px = vec![0u8; W2 * H2 * 4];
            px.par_chunks_mut(W2 * 4).enumerate().for_each(|(y, row)| {
                for x in 0..W2 {
                    let o = &mut row[x * 4..x * 4 + 4];
                    o[3] = 255;
                    let d = dm[2 * y * W + 2 * x];
                    if d <= 0.0 {
                        continue;
                    }
                    let p = live_pose.apply([(2.0 * x as f32 - CX) / F * d, (2.0 * y as f32 - CY) / F * d, d]);
                    let inside = if room { d <= live_max } else { (0..3).all(|a| p[a] >= bo[a] && p[a] <= bo[a] + bs) };
                    let t = ((d - 0.5) / 4.0).clamp(0.0, 1.0);
                    let i = (1.0 - t).powf(1.4) * 0.85 + 0.12;
                    if inside {
                        let k = 0.3 + 0.7 * i;
                        o[..3].copy_from_slice(&[(0.0 * k) as u8, (224.0 * k) as u8, (198.0 * k) as u8]);
                    } else {
                        let g = (i * 80.0) as u8;
                        o[..3].copy_from_slice(&[g, g, g]);
                    }
                }
            });

            let mut g = sh.lock().unwrap();
            g.live = Some(ColorImage::from_rgba_unmultiplied([W2, H2], &px));
            if let Some(m) = model_img {
                g.model = Some(m);
            }
            if let Some(ms) = ms {
                g.ms = g.ms * 0.8 + ms * 0.2;
            }
            g.pose = pose;
            g.box_o = bo;
            g.box_s = bs;
            g.room = room;
            g.mem_mb = mem_mb;
            g.full = full;
            g.tracking = tracking;
            g.lost_for = tracker.lost_for;
            g.blind = blind;
            g.snapped = phase == Phase::Scanning && tracker.snapped.is_some_and(|(_, at)| tracker.frames() < at + 60);
            g.weak = phase == Phase::Scanning && tracking && tracker.last.is_some_and(|s| s.shape_ratio < 0.03);
            g.sweep_status = sweep.as_ref().map(|sw| {
                if sw.i < sw.stops.len() {
                    format!("Panorama sweep - stop {}/{} ({:+} deg). Keep the Kinect still.", sw.i + 1, sw.stops.len(), sw.stops[sw.i])
                } else {
                    "Panorama sweep - returning to the start angle".to_string()
                }
            });
            g.undo_age = snaps.last().map(|s| s.3.elapsed().as_secs_f32());
            g.fast = phase == Phase::Scanning && tilt_rate > 2.5;
            g.fused = fused;
        }

        // orbit preview of the finished model
        if phase == Phase::Paused {
            let (dirty, orbit, show_color, target) = {
                let mut g = sh.lock().unwrap();
                (std::mem::take(&mut g.orbit_dirty), g.orbit, g.show_color, g.orbit_target)
            };
            let hq_due = hq_at.is_some_and(|t| t.elapsed() > Duration::from_millis(180));
            if dirty || hq_due {
                if let Some(vol) = VOLUME.read().unwrap().as_ref() {
                    let p = orbit_pose(&orbit, target.unwrap_or_else(|| vol.center()));
                    let img = if dirty {
                        // half resolution while dragging, sharp once you let go
                        vol.raycast(&p, F2, CX2, CY2, &mut orbit_fast);
                        hq_at = Some(Instant::now());
                        shade(&orbit_fast, p.t, show_color)
                    } else {
                        vol.raycast(&p, F, CX, CY, &mut orbit_maps);
                        hq_at = None;
                        shade(&orbit_maps, p.t, show_color)
                    };
                    sh.lock().unwrap().model = Some(img);
                    ctx.request_repaint();
                }
            }
        }

        if fps_t.elapsed() >= Duration::from_secs(1) {
            sh.lock().unwrap().fps = fcount as f32 / fps_t.elapsed().as_secs_f32();
            (fcount, fps_t) = (0, Instant::now());
        }
        if got {
            last_frame = Instant::now();
            ctx.request_repaint();
        } else if last_frame.elapsed() > Duration::from_secs(4) {
            return; // sensor unplugged or stalled: reinitialise
        } else {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

// ───────────────────────── export ─────────────────────────
fn scans_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    home.join("Documents").join("Kinect Scans")
}

fn open_scans_folder() {
    let dir = scans_dir();
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::process::Command::new("explorer.exe").arg(&dir).spawn();
}

fn export(sh: Sh, ctx: egui::Context, opts: mesh::Opts) {
    let tilt = {
        let mut g = sh.lock().unwrap();
        g.export.busy = true;
        g.export.msg = None;
        g.scan_up
    };
    std::thread::spawn(move || {
        let res = (|| -> Result<(PathBuf, usize), String> {
            let m = {
                let g = VOLUME.read().unwrap();
                let vol = g.as_ref().ok_or("Nothing scanned yet.")?;
                mesh::extract(vol, &opts, tilt)
            };
            if m.t.is_empty() {
                return Err("No surface found - scan a bit longer, or turn off Watertight.".into());
            }
            let dir = scans_dir();
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let path = (1..10000).map(|i| dir.join(format!("scan_{i:03}.{}", opts.format.ext()))).find(|p| !p.exists()).ok_or("Too many scans in the folder")?;
            mesh::save(&m, opts.format, &path).map_err(|e| format!("Could not save: {e}"))?;
            Ok((path, m.t.len()))
        })();
        let mut g = sh.lock().unwrap();
        g.export.busy = false;
        match res {
            Ok((p, n)) => {
                g.export.msg = Some((format!("Saved {}  ·  {} triangles", p.file_name().unwrap().to_string_lossy(), fmt_count(n)), true));
                g.export.last = Some(p);
            }
            Err(e) => g.export.msg = Some((e, false)),
        }
        ctx.request_repaint();
    });
}

fn fmt_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1000 {
        format!("{}k", n / 1000)
    } else {
        n.to_string()
    }
}

// ───────────────────────── UI ─────────────────────────
struct App {
    sh: Sh,
    live_tex: Option<TextureHandle>,
    model_tex: Option<TextureHandle>,
    tilt: i32,
    tilt_synced: bool,
    preset: usize,
    opts: mesh::Opts,
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        style(&cc.egui_ctx);
        let (_, _, size, dist) = PRESETS[1];
        let sh = Arc::new(Mutex::new(Shared {
            status: Status::Connecting,
            retry: false,
            action_req: None,
            live: None,
            model: None,
            area: Area { size, dist, lift: 0.0, res: 320, color: true, room: true },
            phase: Phase::Idle,
            cmd: None,
            pose: Pose::IDENTITY,
            box_o: [0.0; 3],
            box_s: 0.0,
            room: false,
            mem_mb: 0,
            full: false,
            tracking: true,
            lost_for: 0,
            blind: false,
            fast: false,
            weak: false,
            snapped: false,
            undo_age: None,
            fixing: None,
            sweep_status: None,
            pano_steps: 19,
            pano_frames: 60,
            note: None,
            fix_msg: None,
            rec_frames: 0,
            fused: 0,
            fps: 0.0,
            ms: 0.0,
            orbit: Orbit { yaw: 0.0, pitch: 0.0, dist },
            orbit_target: None,
            orbit_dirty: false,
            show_color: true,
            angle: None,
            tilt_request: None,
            scan_up: [0.0, -1.0, 0.0],
            grav_world: None,
            export: ExportState::default(),
        }));
        let (s, c) = (sh.clone(), cc.egui_ctx.clone());
        std::thread::spawn(move || worker(s, c));
        Self {
            sh,
            live_tex: None,
            model_tex: None,
            tilt: 0,
            tilt_synced: false,
            preset: 3,
            opts: mesh::Opts { format: mesh::Format::Stl, watertight: true, clean: true, cut_cm: 0.0 },
        }
    }
}

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = BG;
    v.extreme_bg_color = Color32::from_gray(8);
    v.faint_bg_color = Color32::from_gray(6);
    v.override_text_color = Some(FG);
    v.selection.bg_fill = Color32::from_rgb(0, 110, 98);
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, LINE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, DIM);
    for (w, fill) in [(&mut v.widgets.inactive, 12), (&mut v.widgets.hovered, 26), (&mut v.widgets.active, 40)] {
        w.bg_fill = Color32::from_gray(fill);
        w.weak_bg_fill = Color32::from_gray(fill);
        w.bg_stroke = Stroke::new(1.0_f32, if fill > 20 { ACCENT } else { LINE });
        w.corner_radius = egui::CornerRadius::same(6);
    }
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, FG);
    ctx.set_visuals(v);
    ctx.style_mut(|s| {
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(10.0, 6.0);
    });
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(12.0);
    ui.label(RichText::new(title).size(11.0).color(DIM).strong());
    ui.add_space(2.0);
}

fn stat(ui: &mut egui::Ui, k: &str, v: String) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(k).color(DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(RichText::new(v).monospace()));
    });
}

fn big_button(ui: &mut egui::Ui, label: &str, primary: bool) -> bool {
    let w = ui.available_width();
    let btn = egui::Button::new(RichText::new(label).strong().size(15.0).color(if primary { Color32::BLACK } else { FG }))
        .fill(if primary { ACCENT } else { Color32::from_gray(12) });
    ui.add_sized([w, 40.0], btn).clicked()
}

fn tag(p: &egui::Painter, r: Rect, text: &str) {
    let at = r.left_top() + Vec2::new(10.0, 10.0);
    let galley = p.layout_no_wrap(text.into(), FontId::monospace(11.0), FG);
    p.rect_filled(Rect::from_min_size(at - Vec2::new(6.0, 4.0), galley.size() + Vec2::new(12.0, 8.0)), 4.0, Color32::from_black_alpha(190));
    p.galley(at, galley, FG);
}

/// Draw the scan box edges as seen by the camera.
fn draw_box(p: &egui::Painter, r: Rect, pose: &Pose, o: V3, s: f32) {
    let corner = |k: usize| [o[0] + s * (k & 1) as f32, o[1] + s * ((k >> 1) & 1) as f32, o[2] + s * ((k >> 2) & 1) as f32];
    let proj = |w: V3| -> Option<Pos2> {
        let c = pose.inv_apply(w);
        (c[2] > 0.25).then(|| Pos2::new(r.left() + (F * c[0] / c[2] + CX) / W as f32 * r.width(), r.top() + (F * c[1] / c[2] + CY) / H as f32 * r.height()))
    };
    for a in 0..8usize {
        for bit in [1usize, 2, 4] {
            if a & bit == 0 {
                if let (Some(pa), Some(pb)) = (proj(corner(a)), proj(corner(a | bit))) {
                    p.line_segment([pa, pb], Stroke::new(1.2_f32, ACCENT.gamma_multiply(0.7)));
                }
            }
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let (room, mem_mb, full, blind, fast, undo_age, weak, snapped) = {
            let g = self.sh.lock().unwrap();
            (g.room, g.mem_mb, g.full, g.blind, g.fast, g.undo_age, g.weak, g.snapped)
        };
        let (status, phase, area, angle, pose, box_o, box_s, tracking, lost_for, fused, fps, ms, show_color, busy, msg, last) = {
            let mut g = self.sh.lock().unwrap();
            for (img, tex, name) in [(g.live.take(), &mut self.live_tex, "live"), (g.model.take(), &mut self.model_tex, "model")] {
                if let Some(img) = img {
                    match tex {
                        Some(t) => t.set(img, TextureOptions::LINEAR),
                        None => *tex = Some(ctx.load_texture(name, img, TextureOptions::LINEAR)),
                    }
                }
            }
            (
                g.status.clone(),
                g.phase,
                g.area,
                g.angle,
                g.pose,
                g.box_o,
                g.box_s,
                g.tracking,
                g.lost_for,
                g.fused,
                g.fps,
                g.ms,
                g.show_color,
                g.export.busy,
                g.export.msg.clone(),
                g.export.last.clone(),
            )
        };
        if phase == Phase::Idle {
            self.model_tex = None;
        }
        let running = status == Status::Running;
        if !running {
            self.live_tex = None;
            self.tilt_synced = false;
        } else if !self.tilt_synced {
            if let Some(a) = angle {
                self.tilt = a;
                self.tilt_synced = true;
            }
        }
        let sh2 = self.sh.clone();
        let send = move |c: Cmd| sh2.lock().unwrap().cmd = Some(c);

        // top bar
        egui::TopBottomPanel::top("top").frame(egui::Frame::default().fill(BG).inner_margin(14.0)).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("KINECT").size(16.0).strong().color(FG));
                ui.label(RichText::new("SCAN").size(16.0).color(ACCENT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let (txt, col) = match (&status, phase) {
                        (Status::Running, Phase::Scanning) if fused == 0 => ("WAITING".to_string(), WARN),
                        (Status::Running, Phase::Scanning) if !tracking => ("TRACKING LOST".to_string(), BAD),
                        (Status::Running, Phase::Scanning) => ("SCANNING".to_string(), ACCENT),
                        (Status::Running, Phase::Paused) => ("PAUSED".to_string(), WARN),
                        (Status::Running, Phase::Idle) => ("READY".to_string(), ACCENT),
                        (Status::Connecting, _) => ("CONNECTING".into(), WARN),
                        (Status::Setup(_), _) => ("SETTING UP".into(), WARN),
                        (Status::Waiting { title, .. }, _) => (title.to_uppercase(), WARN),
                        (Status::Error(_), _) => ("ERROR".into(), BAD),
                    };
                    ui.label(RichText::new(txt).size(11.0).strong().color(col));
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 4.0, col);
                });
            });
        });

        // hint bar
        if running {
            let hint = match phase {
                Phase::Idle if area.room => "Room mode: everything within 4 m gets scanned. Press Start, then move slowly. Carry a laptop or use a long USB extension to walk around.",
                Phase::Idle => "Put the object (or person) inside the box - everything teal gets scanned. Use the tilt and box settings to frame it, then press Start.",
                Phase::Scanning if fused == 0 => "Nothing inside the box yet - move the object into the teal area, or adjust the box.",
                Phase::Scanning if snapped => "Drift corrected - recognised a spot you scanned earlier and snapped back into place.",
                Phase::Scanning if weak => "Blank surface - the Kinect can't tell if you're sliding along it. Step back or turn so a corner, door frame or furniture is in view.",
                Phase::Scanning if fast => "Slow down - moving too fast for the Kinect. Smooth, slow movements track best.",
                Phase::Scanning if blind => "Can't see enough - too close (under 0.8 m) or nothing within 4 m. Back off a little; tracking resumes by itself.",
                Phase::Scanning if !tracking => "Lost track - move back to where you were a moment ago, slowly. It picks up again by itself.",
                Phase::Scanning if room => "Move the Kinect slowly and smoothly - turn around, walk around. Keep walls and furniture in view; avoid pointing at a blank wall or empty floor alone.",
                Phase::Scanning => "Move slowly around the object, or slowly turn it (or yourself on a swivel chair). Cover the top and all sides. Kinect needs at least 0.8 m distance.",
                Phase::Paused => "Drag to rotate, scroll to zoom. Resume to fill gaps, or export. After an Undo, point the Kinect back where you were a few seconds earlier, then Resume.",
            };
            let note = self.sh.lock().unwrap().note.clone().filter(|n| n.1.elapsed() < Duration::from_secs(8));
            let hint = note.as_ref().map_or(hint, |n| n.0.as_str());
            egui::TopBottomPanel::bottom("hint").frame(egui::Frame::default().fill(BG).inner_margin(egui::Margin::symmetric(14, 10))).show(ctx, |ui| {
                ui.label(RichText::new(hint).size(12.0).color(if phase == Phase::Scanning && !tracking { BAD } else if phase == Phase::Scanning && (weak || fast) { WARN } else { DIM }));
            });
        }

        // side panel
        egui::SidePanel::right("side").exact_width(280.0).resizable(false).frame(egui::Frame::default().fill(BG).inner_margin(18.0)).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_enabled_ui(running, |ui| {
                    section(ui, "SCAN");
                    match phase {
                        Phase::Idle => {
                            if big_button(ui, "Start scan", true) {
                                send(Cmd::Start);
                            }
                            let w = ui.available_width();
                            if ui
                                .add_sized([w, 32.0], egui::Button::new(RichText::new("Panorama sweep").color(ACCENT)))
                                .on_hover_text("Stand the Kinect somewhere steady. The motor tilts it from floor to ceiling and scans everything in front of it - no hand movement, nothing can drift. Then turn it to the next direction and sweep again.")
                                .clicked()
                            {
                                send(Cmd::Sweep);
                            }
                            if ui.add_sized([w, 28.0], egui::Button::new("Open scans folder")).clicked() {
                                open_scans_folder();
                            }
                        }
                        Phase::Scanning => {
                            if big_button(ui, "Stop", true) {
                                send(Cmd::Pause);
                            }
                            let sweep_status = self.sh.lock().unwrap().sweep_status.clone();
                            match &sweep_status {
                                Some(m) => {
                                    ui.label(RichText::new(m).size(12.0).color(ACCENT));
                                    ctx.request_repaint_after(Duration::from_millis(200));
                                }
                                None => {
                                    let w = ui.available_width();
                                    if ui
                                        .add_sized([w, 30.0], egui::Button::new(RichText::new("Panorama sweep from here").color(ACCENT)))
                                        .on_hover_text("Set the Kinect down steady first. The motor tilts it floor to ceiling and adds everything in front of it.")
                                        .clicked()
                                    {
                                        send(Cmd::Sweep);
                                    }
                                }
                            }
                            let (t, c) = if fused == 0 {
                                ("Waiting for something inside the box", WARN)
                            } else if fast {
                                ("Slow down", WARN)
                            } else if weak {
                                ("Blank surface - include a corner", WARN)
                            } else if blind {
                                ("Too close / out of range", WARN)
                            } else if tracking {
                                ("Tracking", ACCENT)
                            } else {
                                ("Lost - go back slowly", BAD)
                            };
                            ui.label(RichText::new(t).color(c));
                            if !tracking && lost_for > 0 {
                                ctx.request_repaint_after(Duration::from_millis(100));
                            }
                        }
                        Phase::Paused => {
                            let (fixing, fix_msg) = {
                                let g = self.sh.lock().unwrap();
                                (g.fixing.clone(), g.fix_msg.clone())
                            };
                            if let Some((p, m)) = &fixing {
                                ui.add(egui::ProgressBar::new(*p).show_percentage().fill(ACCENT));
                                ui.label(RichText::new(m).size(12.0).color(DIM));
                                ctx.request_repaint_after(Duration::from_millis(200));
                            } else {
                                if big_button(ui, "Resume scanning", false) {
                                    send(Cmd::Resume);
                                }
                                let w = ui.available_width();
                                if ui
                                    .add_sized([w, 34.0], egui::Button::new(RichText::new("Auto-fix drift").strong().color(ACCENT)))
                                    .on_hover_text("Finds places you scanned twice, straightens the camera path so they line up, and rebuilds the map. Fixes duplicated or shifted copies. Takes a minute.")
                                    .clicked()
                                {
                                    self.sh.lock().unwrap().fix_msg = None;
                                    send(Cmd::Fix);
                                }
                            }
                            if let Some((m, ok)) = &fix_msg {
                                ui.label(RichText::new(m).size(12.0).color(if *ok { ACCENT } else { BAD }));
                            }
                        }
                    }
                    if phase != Phase::Idle {
                        let w = ui.available_width();
                        if let Some(age) = undo_age {
                            let label = RichText::new(format!("Undo - rewind {:.0} s", age.max(1.0))).color(WARN);
                            if ui.add_sized([w, 30.0], egui::Button::new(label)).on_hover_text("Something jumped? Rewind the map and camera to a moment before it. Press again to go further back. Then point the Kinect back at that spot and Resume.").clicked() {
                                send(Cmd::Undo);
                            }
                        }
                        if ui.add_sized([w, 28.0], egui::Button::new("New scan (discard)")).clicked() {
                            send(Cmd::Reset);
                        }
                    }

                    if phase == Phase::Paused {
                        section(ui, "EXPORT");
                        ui.horizontal(|ui| {
                            for (f, l) in [(mesh::Format::Stl, "STL"), (mesh::Format::Obj, "OBJ"), (mesh::Format::Ply, "PLY")] {
                                ui.selectable_value(&mut self.opts.format, f, l);
                            }
                        });
                        ui.label(
                            RichText::new(match self.opts.format {
                                mesh::Format::Stl => "For 3D printing (mm, Z up). No colour.",
                                mesh::Format::Obj => "Blender / games, with vertex colours.",
                                mesh::Format::Ply => "MeshLab / Blender, with vertex colours.",
                            })
                            .size(11.0)
                            .color(DIM),
                        );
                        ui.add_enabled_ui(!busy && fused > 0, |ui| {
                            if big_button(ui, if busy { "Exporting..." } else { "Export model" }, true) {
                                export(self.sh.clone(), ctx.clone(), self.opts);
                            }
                        });
                        if busy {
                            ui.add(egui::Spinner::new().color(ACCENT));
                        }
                        if let Some((m, ok)) = &msg {
                            ui.label(RichText::new(m).size(12.0).color(if *ok { ACCENT } else { BAD }));
                        }
                        let w = ui.available_width();
                        if let Some(p) = &last {
                            if ui.add_sized([w, 28.0], egui::Button::new("Show in folder")).clicked() {
                                let _ = std::process::Command::new("explorer.exe").arg(format!("/select,{}", p.display())).spawn();
                            }
                        } else if ui.add_sized([w, 28.0], egui::Button::new("Open scans folder")).clicked() {
                            open_scans_folder();
                        }
                        ui.add_space(6.0);
                        if !room { ui.checkbox(&mut self.opts.watertight, "Watertight (fill holes)").on_hover_text("Closes every hole so the model is solid - best for 3D printing and full 360° scans.");
                        }
                        ui.checkbox(&mut self.opts.clean, "Remove floating bits");
                        ui.horizontal(|ui| {
                            ui.label("Cut bottom");
                            ui.add(egui::Slider::new(&mut self.opts.cut_cm, 0.0..=15.0).suffix(" cm").step_by(0.5));
                        });
                        ui.label(RichText::new("Cut bottom slices off the table / floor.").size(11.0).color(DIM));
                    }

                    let mut a = area;
                    if phase == Phase::Idle {
                        section(ui, "SCAN BOX");
                        for row in [[0usize, 1], [2, 3]] {
                            ui.horizontal(|ui| {
                                let w = (ui.available_width() - 8.0) / 2.0;
                                for i in row {
                                    let (name, _, size, dist) = PRESETS[i];
                                    let sel = self.preset == i;
                                    let b = egui::Button::new(RichText::new(name).color(if sel { Color32::BLACK } else { FG })).fill(if sel { ACCENT } else { Color32::from_gray(12) });
                                    if ui.add_sized([w, 30.0], b).clicked() {
                                        self.preset = i;
                                        a.room = size == 0.0;
                                        if !a.room {
                                            a.size = size;
                                            a.dist = dist;
                                            a.lift = 0.0;
                                        }
                                    }
                                }
                            });
                        }
                        ui.label(RichText::new(PRESETS[self.preset].1).size(11.0).color(DIM));
                        if !a.room { egui::CollapsingHeader::new(RichText::new("Adjust").size(12.0)).default_open(false).show(ui, |ui| {
                            ui.add(egui::Slider::new(&mut a.size, 0.3..=2.5).text("size").suffix(" m").step_by(0.05));
                            ui.add(egui::Slider::new(&mut a.dist, 0.9..=3.5).text("distance").suffix(" m").step_by(0.05));
                            ui.add(egui::Slider::new(&mut a.lift, -1.0..=1.0).text("up/down").suffix(" m").step_by(0.05));
                        }); }
                        section(ui, "DETAIL");
                        ui.horizontal(|ui| {
                            for (name, r) in DETAIL {
                                ui.selectable_value(&mut a.res, r, name);
                            }
                        });
                        let detail = if a.room {
                            format!("{:.1} cm voxels  ·  memory grows as you scan", room_voxel(a.res) * 100.0)
                        } else {
                            format!("{:.1} mm voxels  ·  {} MB RAM", a.size / a.res as f32 * 1000.0, a.res.pow(3) * 8 / 1_000_000)
                        };
                        ui.label(RichText::new(detail).size(11.0).color(DIM));
                        ui.checkbox(&mut a.color, "Capture colour");
                    }
                    if a != area {
                        self.sh.lock().unwrap().area = a;
                    }

                    if phase != Phase::Idle {
                        section(ui, "VIEW");
                        let mut sc = show_color;
                        if ui.checkbox(&mut sc, "Show colour").changed() {
                            let mut g = self.sh.lock().unwrap();
                            g.show_color = sc;
                            g.orbit_dirty = true;
                        }
                    }

                    if phase != Phase::Paused {
                        section(ui, "PANORAMA");
                        let (mut steps, mut frames, busy) = {
                            let g = self.sh.lock().unwrap();
                            (g.pano_steps, g.pano_frames, g.sweep_status.is_some())
                        };
                        ui.add_enabled_ui(!busy, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Stops").size(12.0).color(DIM));
                                for (name, v) in PANO_STEPS {
                                    ui.selectable_value(&mut steps, v, name);
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Frames per stop").size(12.0).color(DIM));
                                for (name, v) in PANO_FRAMES {
                                    ui.selectable_value(&mut frames, v, name);
                                }
                            });
                        });
                        let secs = steps as f32 * (2.0 + frames as f32 / 30.0) + 3.0;
                        ui.label(RichText::new(format!("{:.1} deg apart  ·  about {:.0} s per sweep", 54.0 / (steps - 1) as f32, secs)).size(11.0).color(DIM));
                        let mut g = self.sh.lock().unwrap();
                        g.pano_steps = steps;
                        g.pano_frames = frames;
                    }

                    if phase == Phase::Idle {
                        section(ui, "TILT");
                        let txt = angle.map(|a| format!("{a:+}°")).unwrap_or("--".into());
                        ui.label(RichText::new(txt).size(30.0).color(FG));
                        ui.spacing_mut().slider_width = ui.available_width();
                        let r = ui.add(egui::Slider::new(&mut self.tilt, -27..=27).show_value(false).trailing_fill(true));
                        let mut go = r.drag_stopped() || (r.changed() && !r.dragged());
                        ui.horizontal(|ui| {
                            let w = (ui.available_width() - 16.0) / 3.0;
                            for (label, f) in [("-5°", -5), ("LEVEL", 0), ("+5°", 5)] {
                                if ui.add_sized([w, 28.0], egui::Button::new(label)).clicked() {
                                    self.tilt = if f == 0 { 0 } else { (self.tilt + f).clamp(-27, 27) };
                                    go = true;
                                }
                            }
                        });
                        if go {
                            self.sh.lock().unwrap().tilt_request = Some(self.tilt);
                        }
                    }

                    section(ui, "STATS");
                    stat(ui, "Depth", format!("{fps:.0} fps"));
                    if phase != Phase::Idle {
                        stat(ui, "Frames fused", fused.to_string());
                        stat(ui, "Processing", format!("{ms:.0} ms"));
                        stat(ui, "Memory", format!("{mem_mb} MB"));
                        if full {
                            ui.label(RichText::new("Memory limit reached - new areas are no longer added. Stop and export.").size(11.0).color(WARN));
                        }
                    }
                });
            });
        });

        // main views
        egui::CentralPanel::default().frame(egui::Frame::default().fill(BG).inner_margin(14.0)).show(ctx, |ui| {
            if !running {
                status_screen(ui, &status, &self.sh);
                return;
            }
            let avail = ui.available_rect_before_wrap();
            let gap = 12.0;
            let fit = |w: f32, h: f32| if w / h > 4.0 / 3.0 { Vec2::new(h * 4.0 / 3.0, h) } else { Vec2::new(w, w * 3.0 / 4.0) };
            let side = fit((avail.width() - gap) / 2.0, avail.height());
            let stack = fit(avail.width(), (avail.height() - gap) / 2.0);
            let horizontal = side.x >= stack.x;
            let size = if horizontal { side } else { stack };
            let total = if horizontal { Vec2::new(size.x * 2.0 + gap, size.y) } else { Vec2::new(size.x, size.y * 2.0 + gap) };
            let origin = avail.center() - total / 2.0;
            let r_live = Rect::from_min_size(origin, size);
            let r_model = Rect::from_min_size(origin + if horizontal { Vec2::new(size.x + gap, 0.0) } else { Vec2::new(0.0, size.y + gap) }, size);
            let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

            let painter = ui.painter().clone();
            if let Some(t) = &self.live_tex {
                painter.image(t.id(), r_live, uv, Color32::WHITE);
            }
            if box_s > 0.0 && !room {
                let live_pose = if phase == Phase::Idle { Pose::IDENTITY } else { pose };
                draw_box(&painter.with_clip_rect(r_live), r_live, &live_pose, box_o, box_s);
            }
            painter.rect_stroke(r_live, 4.0, Stroke::new(1.0_f32, LINE), egui::StrokeKind::Outside);
            tag(&painter, r_live, "LIVE DEPTH  ·  teal = will be scanned");

            let resp = ui.interact(r_model, ui.id().with("model"), egui::Sense::click_and_drag());
            if let Some(t) = &self.model_tex {
                painter.image(t.id(), r_model, uv, Color32::WHITE);
            } else {
                painter.text(r_model.center(), egui::Align2::CENTER_CENTER, "Model appears here while scanning", FontId::proportional(14.0), DIM);
            }
            if phase == Phase::Scanning && !tracking {
                painter.rect_stroke(r_model, 4.0, Stroke::new(2.0_f32, BAD), egui::StrokeKind::Outside);
            } else {
                painter.rect_stroke(r_model, 4.0, Stroke::new(1.0_f32, LINE), egui::StrokeKind::Outside);
            }
            tag(&painter, r_model, if phase == Phase::Paused { "MODEL  ·  left-drag rotate  ·  right-drag look + WASD fly  ·  scroll zoom" } else { "MODEL" });

            if phase == Phase::Paused {
                let drag = resp.drag_delta();
                let rotating = resp.dragged_by(egui::PointerButton::Primary);
                let flying = resp.dragged_by(egui::PointerButton::Secondary) || (resp.hovered() && ui.input(|i| i.pointer.secondary_down()));
                let scroll = if resp.hovered() { ui.input(|i| i.smooth_scroll_delta.y) } else { 0.0 };
                // WASD (+ Q/E down/up, Shift = fast) while the right button is held
                let (mv, dt, fast) = ui.input(|i| {
                    let k = |key: egui::Key| if i.key_down(key) { 1.0f32 } else { 0.0 };
                    ([k(egui::Key::D) - k(egui::Key::A), k(egui::Key::E) - k(egui::Key::Q), k(egui::Key::W) - k(egui::Key::S)], i.stable_dt.min(0.1), i.modifiers.shift)
                });
                let moving = flying && mv.iter().any(|v| *v != 0.0);
                if drag != Vec2::ZERO || scroll != 0.0 || resp.double_clicked() || moving {
                    let center = VOLUME.read().unwrap().as_ref().map_or([0.0, 0.0, 1.5], |v| v.center());
                    let mut g = self.sh.lock().unwrap();
                    if resp.double_clicked() {
                        g.orbit = default_orbit(&area);
                        g.orbit_target = None;
                    }
                    let mut target = g.orbit_target.unwrap_or(center);
                    let fwd_of = |o: &Orbit| [o.yaw.sin() * o.pitch.cos(), o.pitch.sin(), o.yaw.cos() * o.pitch.cos()];
                    if rotating {
                        // orbit around the target
                        g.orbit.yaw += drag.x * 0.008;
                        g.orbit.pitch = (g.orbit.pitch + drag.y * 0.008).clamp(-1.5, 1.5);
                    } else if flying && drag != Vec2::ZERO {
                        // look around from where the camera is
                        let eye = sub(target, mul(fwd_of(&g.orbit), g.orbit.dist));
                        g.orbit.yaw += drag.x * 0.004;
                        g.orbit.pitch = (g.orbit.pitch + drag.y * 0.004).clamp(-1.5, 1.5);
                        target = add(eye, mul(fwd_of(&g.orbit), g.orbit.dist));
                    }
                    if moving {
                        let fwd = fwd_of(&g.orbit);
                        let right = norm(cross(fwd, [0.0, -1.0, 0.0]));
                        let up = [0.0, -1.0, 0.0];
                        let speed = 1.2 * if fast { 3.0 } else { 1.0 } * dt;
                        let step = add(add(mul(right, mv[0]), mul(up, mv[1])), mul(fwd, mv[2]));
                        target = add(target, mul(step, speed));
                        ctx.request_repaint();
                    }
                    g.orbit_target = Some(target);
                    g.orbit.dist = (g.orbit.dist * (-scroll * 0.002).exp()).clamp(0.05, 30.0);
                    g.orbit_dirty = true;
                }
                if flying {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                    ctx.request_repaint();
                } else if resp.hovered() || resp.dragged() {
                    ctx.set_cursor_icon(egui::CursorIcon::Grab);
                }
            }
        });
        if running {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }
}

fn status_screen(ui: &mut egui::Ui, status: &Status, sh: &Sh) {
    let (title, body, spin, retry, action) = match status {
        Status::Setup(m) => ("Setting up", m.clone(), true, false, Action::None),
        Status::Connecting => ("Connecting", "Starting the Kinect sensor...".to_string(), true, false, Action::None),
        Status::Waiting { title, hint, action } => (title.as_str(), hint.clone(), matches!(action, Action::None | Action::Repair), false, *action),
        Status::Error(e) => ("Something went wrong", e.clone(), false, true, Action::None),
        Status::Running => return,
    };
    ui.add_space((ui.available_height() * 0.32).max(20.0));
    ui.vertical_centered(|ui| {
        ui.set_max_width(460.0);
        if spin {
            ui.add(egui::Spinner::new().size(26.0).color(ACCENT));
            ui.add_space(10.0);
        }
        ui.label(RichText::new(title).size(24.0).color(FG));
        ui.add_space(4.0);
        ui.label(RichText::new(body).size(14.0).color(DIM));
        ui.add_space(14.0);
        if retry && ui.add_sized([140.0, 34.0], egui::Button::new("Retry")).clicked() {
            sh.lock().unwrap().retry = true;
        }
        let label = match action {
            Action::Repair => Some("Repair drivers"),
            Action::AllowDriver => Some("Allow Kinect driver"),
            Action::Restart => Some("Restart PC now"),
            Action::None => None,
        };
        if let Some(label) = label {
            let primary = action != Action::Repair;
            let btn = egui::Button::new(RichText::new(label).strong().color(if primary { Color32::BLACK } else { FG })).fill(if primary { ACCENT } else { Color32::from_gray(12) });
            if ui.add_sized([200.0, 36.0], btn).clicked() {
                sh.lock().unwrap().action_req = Some(action);
            }
        }
    });
}

fn accel_test() {
    let mut log = String::new();
    let nui = match Nui::load() {
        Ok(n) => n,
        Err(e) => return println!("{e}"),
    };
    let hr = unsafe { (nui.initialize)(INIT_DEPTH | INIT_COLOR) };
    log += &format!("init {hr:#x}
");
    match nui.accelerometer() {
        None => log += "no sensor interface
",
        Some(a) => {
            log += &format!("lock camera: {}
", a.lock_camera(true));
            std::thread::sleep(Duration::from_millis(500));
            log += &format!("unlock camera: {}
", a.lock_camera(false));
            for angle in [0] {
                unsafe { (nui.set_angle)(angle) };
                std::thread::sleep(Duration::from_millis(2500));
                let t = Instant::now();
                let r = a.read();
                log += &format!("motor {angle:+}: gravity {:?} ({:.2} ms)
", r, t.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
    unsafe { (nui.shutdown)() };
    let _ = std::fs::write(std::env::temp_dir().join("kscan_accel.txt"), log);
}

/// Re-run tracking on a recorded scan and write a report + mesh (for debugging real scans).
fn replay(path: &std::path::Path) {
    let mut log = String::new();
    let frames = match record::Reader::open(path) {
        Ok(f) => f,
        Err(e) => return println!("{e}"),
    };
    let mut vol = Volume::new_room(room_voxel(256));
    let mut tr = Tracker::new(Pose::IDENTITY);
    let mut grav_world = None;
    let (mut ok, mut lost, mut blind, mut fused) = (0, 0, 0, 0);
    let mut poses: Vec<Pose> = Vec::new();
    let t0 = Instant::now();
    let dump: Vec<usize> = std::env::var("KS_DUMP").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
    for (k, rf) in frames.enumerate() {
        if rf.weight == u16::MAX {
            continue;
        }
        let (depth, gray, g) = (rf.depth, rf.gray, rf.grav);
        if std::env::var("KS_GDIFF").is_ok() {
            static PREV: std::sync::Mutex<Option<V3>> = std::sync::Mutex::new(None);
            let mut pv = PREV.lock().unwrap();
            if let (Some(a), Some(b)) = (g, *pv) {
                eprintln!("GDIFF {k} {:.2}", dot(a, b).clamp(-1.0, 1.0).acos().to_degrees());
            }
            *pv = g;
        }
        if dump.contains(&k) {
            let d8: Vec<u8> = depth.iter().map(|&d| if d > 0.0 { (255.0 - (d - 0.5) / 4.0 * 255.0).clamp(1.0, 255.0) as u8 } else { 0 }).collect();
            let g8: Vec<u8> = gray.iter().map(|&v| if v.is_finite() { (v * 255.0) as u8 } else { 0 }).collect();
            let mut f = format!("P5 {W} {H} 255
").into_bytes();
            f.extend(d8);
            let _ = std::fs::write(path.with_file_name(format!("f{k}_depth.pgm")), f);
            let mut f = format!("P5 {W2} {H2} 255
").into_bytes();
            f.extend(g8);
            let _ = std::fs::write(path.with_file_name(format!("f{k}_gray.pgm")), f);
            eprintln!("frame {k}: colour pixels {}", gray.iter().filter(|v| v.is_finite()).count());
        }
        if debug_on() {
            eprintln!("== frame {k}");
        }
        let t_pre = Instant::now();
        let frame = make_frame_gray(&depth, gray);
        if std::env::var("KS_TIME").is_ok() {
            eprintln!("PRE {:.1}", t_pre.elapsed().as_secs_f32() * 1000.0);
        }
        let grav = match (g, grav_world) {
            (Some(a), Some(w)) => Some((a, w)),
            _ => None,
        };
        let t_track = Instant::now();
        let st = if fused == 0 { TrackState::Ok { fuse: true } } else { tr.track(&frame, &vol, 4.0, grav) };
        // test hook: simulate live drift
        let ld = std::env::var("KS_LIVEDRIFT").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        if ld != 0.0 && (1000..1500).contains(&k) {
            tr.pose.t[1] += ld / 500.0;
        }
        if std::env::var("KS_TIME").is_ok() {
            eprintln!("TIME {k} {:?} {:.1}", st, t_track.elapsed().as_secs_f32() * 1000.0);
        }
        match st {
            TrackState::Ok { fuse } => {
                ok += 1;
                if fused == 0 {
                    grav_world = g;
                }
                let ta = Instant::now();
                if fuse {
                    vol.allocate(&depth, &tr.pose, 4.0);
                    let tb = Instant::now();
                    vol.integrate(&depth, None, &tr.pose, 4.0, if fused == 0 { FULL } else { tr.fuse_weight });
                    if std::env::var("KS_TIME").is_ok() {
                        eprintln!("ALLOC {:.1} INTEG {:.1}", (tb - ta).as_secs_f32() * 1000.0, tb.elapsed().as_secs_f32() * 1000.0);
                    }
                    fused += 1;
                }
                let tc = Instant::now();
                tr.update_model(&vol, &frame);
                if std::env::var("KS_TIME").is_ok() {
                    eprintln!("MODEL {:.1}", tc.elapsed().as_secs_f32() * 1000.0);
                }
            }
            TrackState::Lost => lost += 1,
            TrackState::NoDepth => blind += 1,
        }
        if let (Some(a), Some(w), TrackState::Ok { fuse: true }) = (g, grav_world, st) {
            // which accelerometer axis convention agrees with the tracked rotation?
            let variants = [[1.0f32, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0]];
            let mut line = format!("GRAVCHECK {k}");
            for v in variants {
                let a2 = [a[0] * v[0], a[1] * v[1], a[2] * v[2]];
                let w2 = [w[0] * v[0], w[1] * v[1], w[2] * v[2]];
                line += &format!(" {:.2}", gravity_error(&tr.pose, a2, w2).to_degrees());
            }
            eprintln!("{line}");
        }
        let p = tr.pose.t;
        poses.push(tr.pose);
        log += &format!("{k}: {st:?} degen {} ratio {:.3} pos {:.3} {:.3} {:.3}
", tr.degenerate, tr.last.map_or(1.0, |s| s.shape_ratio), p[0], p[1], p[2]);
    }
    log = format!("tracked {ok}, lost {lost}, blind {blind}, fused {fused}, {:.1}s
", t0.elapsed().as_secs_f32()) + &log;
    // snapshots of the result from a few viewpoints (PPM images next to the recording)
    let mut om = RayMaps::new(W, H);
    for (i, (yaw, pitch, dist)) in [(0.0f32, 0.0f32, 0.3f32), (0.0, 0.9, 1.0), (2.4, 0.6, 1.0), (-1.6, 0.3, 0.8)].iter().enumerate() {
        let o = Orbit { yaw: *yaw, pitch: *pitch, dist: vol.extent() * dist };
        let target = if i == 0 { [0.0, 0.0, 1.5] } else { vol.center() };
        let p = if i == 0 { Pose::IDENTITY } else { orbit_pose(&o, target) };
        vol.raycast(&p, F, CX, CY, &mut om);
        let img = shade(&om, p.t, false);
        let mut f = format!("P6 {W} {H} 255
").into_bytes();
        for px in img.pixels.iter() {
            f.extend_from_slice(&[px.r(), px.g(), px.b()]);
        }
        let _ = std::fs::write(path.with_file_name(format!("view{i}.ppm")), f);
    }
    // the finished map seen from the camera at chosen frames (what the user saw)
    if let Ok(v) = std::env::var("KS_VIEWS") {
        let mut om = RayMaps::new(W, H);
        for k in v.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            if let Some(p) = poses.get(k) {
                let back = Pose { r: p.r, t: sub(p.t, p.rot([0.0, 0.0, 0.8])) }; // step back a little
                vol.raycast(&back, F, CX, CY, &mut om);
                let img = shade(&om, back.t, true);
                let mut f = format!("P6 {W} {H} 255
").into_bytes();
                for px in img.pixels.iter() {
                    f.extend_from_slice(&[px.r(), px.g(), px.b()]);
                }
                let _ = std::fs::write(path.with_file_name(format!("{}_at{k}.ppm", path.file_stem().unwrap().to_string_lossy())), f);
            }
        }
    }
    let up = grav_world.map(|g| mul(g, -1.0)).unwrap_or([0.0, -1.0, 0.0]);
    let m = mesh::extract(&vol, &mesh::Opts { format: mesh::Format::Ply, watertight: false, clean: true, cut_cm: 0.0 }, up);
    let out = path.with_extension("ply");
    let _ = mesh::save(&m, mesh::Format::Ply, &out);
    let _ = std::fs::write(path.with_extension("txt"), log);
}

/// Run Auto-fix on a recording from the command line and save snapshots of the result.
fn fix_cli(path: &std::path::Path) {
    let template = Volume::new_room(room_voxel(256));
    let t0 = Instant::now();
    match fix::auto_fix(path, &template, &|p, m| eprintln!("{:3.0}% {m}", p * 100.0)) {
        Err(e) => println!("{e}"),
        Ok((vol, last, r)) => {
            println!("frames {} keyframes {} loops {} max shift {:.1} cm, {:.1}s", r.frames, r.keyframes, r.loops, r.max_shift_cm, t0.elapsed().as_secs_f32());
            let mut om = RayMaps::new(W, H);
            let views = [orbit_pose(&Orbit { yaw: 0.0, pitch: 1.2, dist: vol.extent() * 1.2 }, vol.center()), orbit_pose(&Orbit { yaw: 1.2, pitch: 0.4, dist: vol.extent() * 0.9 }, vol.center()), Pose { r: last.r, t: sub(last.t, last.rot([0.0, 0.0, 0.8])) }];
            for (i, p) in views.iter().enumerate() {
                vol.raycast(p, F, CX, CY, &mut om);
                let img = shade(&om, p.t, false);
                let mut f = format!("P6 {W} {H} 255
").into_bytes();
                for px in img.pixels.iter() {
                    f.extend_from_slice(&[px.r(), px.g(), px.b()]);
                }
                let _ = std::fs::write(path.with_file_name(format!("{}_fix{i}.ppm", path.file_stem().unwrap().to_string_lossy())), f);
            }
        }
    }
}

/// Measure the tilt pivot from a recorded panorama sweep (debug tool).
fn pivot_cli(path: &std::path::Path) {
    let Ok(reader) = record::Reader::open(path) else { return println!("can't open") };
    let mut blocks: Vec<Vec<Pose>> = Vec::new();
    let mut in_block = false;
    let mut base = None;
    for f in reader {
        if f.weight == u16::MAX {
            continue;
        }
        if base.is_none() {
            base = f.pose;
        }
        match (f.pose, f.weight > 0) {
            (Some(p), true) => {
                if !in_block {
                    blocks.push(Vec::new());
                }
                blocks.last_mut().unwrap().push(p);
                in_block = true;
            }
            _ => in_block = false,
        }
    }
    let base = base.unwrap_or(Pose::IDENTITY);
    let ends: Vec<Pose> = blocks.iter().filter(|b| b.len() >= 5).map(|b| *b.last().unwrap()).collect();
    for (i, p) in ends.iter().enumerate() {
        let rel = base.inverse().then(p);
        println!("stop {i}: tilt {:+.1} deg  moved {:+.3} {:+.3} {:+.3} m", rel.angle_to(&Pose::IDENTITY).to_degrees(), rel.t[0], rel.t[1], rel.t[2]);
    }
    println!("pivot fit: {:?}", calibrate_pivot(&base, &ends));
}

/// Debug: compare neighbouring panorama stops with ICP to see how wrong the assumed tilt is.
fn sweepcheck_cli(path: &std::path::Path) {
    let Ok(reader) = record::Reader::open(path) else { return println!("can't open") };
    // middle frame of each fused block: (depth, pose, gravity)
    let mut blocks: Vec<Vec<(Vec<f32>, Pose, Option<V3>)>> = Vec::new();
    let mut in_block = false;
    for f in reader {
        if f.weight == u16::MAX {
            continue;
        }
        match (f.pose, f.weight > 0) {
            (Some(p), true) => {
                if !in_block {
                    blocks.push(Vec::new());
                }
                let b = blocks.last_mut().unwrap();
                if b.len() < 12 {
                    b.push((f.depth, p, f.grav));
                }
                in_block = true;
            }
            _ => in_block = false,
        }
    }
    println!("{} stops", blocks.len());
    let picks: Vec<(Frame, Pose, Option<V3>)> = blocks.iter().filter(|b| b.len() >= 8).map(|b| {
        let (d, p, g) = &b[b.len() / 2];
        (make_frame(d, None), *p, *g)
    }).collect();
    let mut rels = Vec::new();
    for k in 1..picks.len() {
        let (fa, pa, ga) = &picks[k - 1];
        let (fb, pb, gb) = &picks[k];
        let (p, s) = align_frames(fa, pa, fb, pb);
        let assumed = pa.inverse().then(pb);
        let actual = pa.inverse().then(&p);
        if s.quality == Quality::Good && actual.angle_to(&Pose::IDENTITY) < 0.15 {
            rels.push(actual);
        }
        let ang = |q: &Pose| { let r = q.r; (r[2][1] - r[1][2]).atan2(r[1][1] + r[2][2]).to_degrees() }; // rotation about x
        let gpitch = |g: &Option<V3>| g.map_or(f32::NAN, |g| (-g[2]).atan2(g[1]).to_degrees());
        println!("stop {}->{}: accel pitch {:+.2} -> {:+.2} | assumed tilt {:+.2} deg, ICP says {:+.2} deg | assumed move {:+.3} {:+.3} {:+.3}, ICP {:+.3} {:+.3} {:+.3} | {:?} inl {:.2}",
            k - 1, k, gpitch(ga), gpitch(gb), ang(&assumed), ang(&actual),
            assumed.t[0], assumed.t[1], assumed.t[2], actual.t[0], actual.t[1], actual.t[2], s.quality, s.inliers);
    }
    println!("pivot fit from {} stop pairs: {:?}", rels.len(), fit_pivot(&rels));
}

/// Debug: rebuild a recorded panorama sweep with the current sweep logic and save a snapshot.
fn sweepsim_cli(path: &std::path::Path) {
    let Ok(reader) = record::Reader::open(path) else { return println!("can't open") };
    let mut blocks: Vec<Vec<(Vec<f32>, Option<V3>)>> = Vec::new();
    let mut in_block = false;
    for f in reader {
        if f.weight == u16::MAX {
            continue;
        }
        if f.pose.is_some() && f.weight > 0 {
            if !in_block {
                blocks.push(Vec::new());
            }
            blocks.last_mut().unwrap().push((f.depth, f.grav));
            in_block = true;
        } else {
            in_block = false;
        }
    }
    blocks.retain(|b| b.len() >= 8);
    if let Ok(v) = std::env::var("KS_PIVOTY") {
        TILT_PIVOT.write().unwrap()[1] = v.parse().unwrap_or(0.17);
    }
    if let Ok(v) = std::env::var("KS_PIVOTZ") {
        TILT_PIVOT.write().unwrap()[2] = v.parse().unwrap_or(0.0);
    }
    let refine = std::env::var("KS_NOREFINE").is_err();
    let avg_g = |b: &Vec<(Vec<f32>, Option<V3>)>| norm(b.iter().filter_map(|x| x.1).fold([0.0; 3], add));
    let g0 = avg_g(&blocks[0]);
    let base = Pose::IDENTITY;
    let mut vol = Volume::new_room(room_voxel(320));
    let mut tr = Tracker::new(base);
    let mut mid_pose = base;
    for (k, b) in blocks.iter().enumerate() {
        let d_acc = pitch_of(avg_g(b)) - pitch_of(g0);
        let make = |d: f32| tilted(&base, d);
        let frame = make_frame(&b[0].0, None);
        let d = if k > 0 && refine { tr.refine_tilt(&frame, &vol, 4.0, d_acc, &make) } else { d_acc };
        let p = make(d);
        tr.seed(p, &vol);
        for (depth, _) in b {
            let sm = track::bilateral_r(depth, 3);
            vol.allocate(&sm, &p, 4.0);
            vol.integrate(&sm, None, &p, 4.0, FULL);
        }
        if k == blocks.len() / 2 {
            mid_pose = p;
        }
        println!("stop {k}: accel {:+.2} used {:+.2} deg", d_acc.to_degrees(), d.to_degrees());
    }
    let mut om = RayMaps::new(W, H);
    for (i, p) in [Pose { r: mid_pose.r, t: sub(mid_pose.t, mid_pose.rot([0.0, 0.0, 0.6])) }, orbit_pose(&Orbit { yaw: 0.6, pitch: 0.2, dist: 1.5 }, add(mid_pose.t, mid_pose.rot([0.0, 0.0, 1.5])))].iter().enumerate() {
        vol.raycast(p, F, CX, CY, &mut om);
        let img = shade(&om, p.t, false);
        let mut f = format!("P6 {W} {H} 255
").into_bytes();
        for px in img.pixels.iter() {
            f.extend_from_slice(&[px.r(), px.g(), px.b()]);
        }
        let tag = std::env::var("KS_TAG").unwrap_or_default();
        let _ = std::fs::write(path.with_file_name(format!("sim{tag}_{i}.ppm")), f);
    }
}

fn main() -> eframe::Result<()> {
    load_pivot();
    if let Some(i) = std::env::args().position(|a| a == "--sweepsim") {
        let p = std::env::args().nth(i + 1).map(PathBuf::from).unwrap_or_else(record::path);
        sweepsim_cli(&p);
        return Ok(());
    }
    if let Some(i) = std::env::args().position(|a| a == "--sweepcheck") {
        let p = std::env::args().nth(i + 1).map(PathBuf::from).unwrap_or_else(record::path);
        sweepcheck_cli(&p);
        return Ok(());
    }
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--pivot") {
        let p = args.get(i + 1).map(PathBuf::from).unwrap_or_else(record::path);
        pivot_cli(&p);
        return Ok(());
    }
    if let Some(i) = args.iter().position(|a| a == "--fix") {
        let p = args.get(i + 1).map(PathBuf::from).unwrap_or_else(record::path);
        fix_cli(&p);
        return Ok(());
    }
    if let Some(i) = args.iter().position(|a| a == "--replay") {
        let p = args.get(i + 1).map(PathBuf::from).unwrap_or_else(record::path);
        replay(&p);
        return Ok(());
    }
    if std::env::args().any(|a| a == "--accel-test") {
        accel_test();
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Kinect Scan")
            .with_inner_size([1400.0, 700.0])
            .with_min_inner_size([820.0, 480.0])
            .with_icon(eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default()),
        ..Default::default()
    };
    eframe::run_native("Kinect Scan", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Analytic depth of a cube with a ball on top, seen from `pose`.
    pub fn render(pose: &Pose) -> Vec<f32> {
        let mut d = vec![0f32; W * H];
        let (bc, br) = ([0.0f32, -0.2, 1.5], 0.12f32);
        let (lo, hi) = ([-0.15f32, -0.08, 1.35], [0.15f32, 0.15, 1.65]);
        for v in 0..H {
            for u in 0..W {
                let dc = [(u as f32 - CX) / F, (v as f32 - CY) / F, 1.0];
                let dir = pose.rot(dc);
                let o = pose.t;
                let mut best = f32::MAX;
                // spheres
                for (bc, br) in [(bc, br), ([0.12, 0.05, 1.3], 0.07), ([-0.14, 0.1, 1.42], 0.06), ([0.1, 0.12, 1.7], 0.08)] {
                    let oc = sub(o, bc);
                    let (a, b, c) = (dot(dir, dir), 2.0 * dot(oc, dir), dot(oc, oc) - br * br);
                    let disc = b * b - 4.0 * a * c;
                    if disc > 0.0 {
                        let t = (-b - disc.sqrt()) / (2.0 * a);
                        if t > 0.0 {
                            best = best.min(t);
                        }
                    }
                }
                // box
                let (mut t0, mut t1) = (0f32, f32::MAX);
                for k in 0..3 {
                    let ta = (lo[k] - o[k]) / dir[k];
                    let tb = (hi[k] - o[k]) / dir[k];
                    t0 = t0.max(ta.min(tb));
                    t1 = t1.min(ta.max(tb));
                }
                if t0 < t1 && t0 > 0.0 {
                    best = best.min(t0);
                }
                if best < f32::MAX {
                    d[v * W + u] = best; // dir has z = 1 in camera space, so t is depth
                }
            }
        }
        d
    }

    #[test]
    fn scan_synthetic_turn() {
        let center = [0.0, 0.0, 1.5];
        let mut vol = Volume::new_box(192, 0.8, center);
        let mut tr = Tracker::new(Pose::IDENTITY);
        let mut worst = 0f32;
        for k in 0..240 {
            let o = Orbit { yaw: (k as f32 * 1.5).to_radians(), pitch: 0.25 * (k as f32 * 0.03).sin(), dist: 1.5 };
            let truth = orbit_pose(&o, center);
            let depth = render(&truth);
            let f = make_frame(&depth, None);
            if k > 0 {
                let st = tr.track(&f, &vol, 4.5, None);
                assert!(matches!(st, TrackState::Ok { .. }), "lost at frame {k}");
            }
            let pose = tr.pose;
            let err = dot(sub(pose.t, truth.t), sub(pose.t, truth.t)).sqrt();
            worst = worst.max(err);
            if k % 20 == 0 { println!("frame {k}: err {:.1} mm", err * 1000.0); }
            vol.integrate(&depth, None, &pose, 4.5, FULL);
            tr.update_model(&vol, &f);
        }
        println!("worst position error {:.1} mm", worst * 1000.0);
        assert!(worst < 0.02, "drift too large: {worst}");

        for wt in [true, false] {
            let m = mesh::extract(&vol, &mesh::Opts { format: mesh::Format::Stl, watertight: wt, clean: true, cut_cm: 0.0 }, [0.0, -1.0, 0.0]);
            // closed-ness: every edge used exactly twice
            let mut edges = std::collections::HashMap::new();
            for t in &m.t {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *edges.entry((a.min(b), a.max(b))).or_insert(0u32) += 1;
                }
            }
            let open = edges.values().filter(|&&c| c != 2).count();
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in &m.v {
                for i in 0..3 {
                    lo[i] = lo[i].min(p[i]);
                    hi[i] = hi[i].max(p[i]);
                }
            }
            println!("watertight={wt}: {} tris, {} bad edges, size {:.3} x {:.3} x {:.3}", m.t.len(), open, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
            let path = std::env::temp_dir().join(format!("kscan_test_{wt}.stl"));
            mesh::save(&m, mesh::Format::Stl, &path).unwrap();
            if wt {
                assert!(open * 1000 < edges.len(), "too many open edges");
            }
        }
    }
}
#[cfg(test)]
mod tests2 {
    use super::*;
    #[test]
    fn small_moves() {
        let center = [0.0, 0.0, 1.5];
        for (name, step) in [("static", [0.0f32, 0.0, 0.0]), ("x 5mm", [0.005, 0.0, 0.0]), ("z 5mm", [0.0, 0.0, 0.005])] {
            let mut vol = Volume::new_box(192, 0.8, center);
            let mut tr = Tracker::new(Pose::IDENTITY);
            for k in 0..20 {
                let truth = Pose { r: Pose::IDENTITY.r, t: mul(step, k as f32) };
                let depth = super::tests::render(&truth);
                let f = make_frame(&depth, None);
                if k > 0 {
                    tr.track(&f, &vol, 4.5, None);
                }
                let pose = tr.pose;
                vol.integrate(&depth, None, &pose, 4.5, FULL);
                tr.update_model(&vol, &f);
                if k % 5 == 0 || k == 19 {
                    println!("{name} frame {k}: est {:?} truth {:?}", pose.t, truth.t);
                }
            }
        }
    }
}
#[cfg(test)]
mod tests_room {
    use super::*;

    /// Inside a 5 x 2.6 x 5 m room with some furniture.
    pub fn render_room(pose: &Pose) -> Vec<f32> {
        render_room_rgb(pose).0
    }

    /// Procedural texture (like wood grain, posters, rugs) so the colour term has something to see.
    fn tex(p: V3) -> u8 {
        let v = 0.5 + 0.18 * (9.0 * p[0] + 2.0 * p[1]).sin() * (7.0 * p[2]).cos() + 0.14 * (23.0 * (p[0] + p[2])).sin() + 0.1 * (17.0 * p[1] - 5.0 * p[2]).sin();
        (v.clamp(0.0, 1.0) * 255.0) as u8
    }

    pub fn render_room_rgb(pose: &Pose) -> (Vec<f32>, Vec<[u8; 4]>) {
        let mut d = vec![0f32; W * H];
        let mut rgb = vec![[0u8; 4]; W * H];
        let room = ([-2.5f32, -1.6, -2.5], [2.5f32, 1.0, 2.5]);
        let boxes = [
            ([-2.5f32, 0.2, 1.0], [-1.5f32, 1.0, 2.5]),  // sofa
            ([1.3, 0.25, -0.6], [2.3, 1.0, 0.2]),       // table
            ([1.8, -1.0, -2.5], [2.5, 1.0, -1.8]),      // cupboard
            ([-0.4, -0.3, 2.1], [0.4, 1.0, 2.5]),       // shelf
        ];
        let balls = [([-1.2f32, 0.6, -1.5], 0.4f32), ([1.8, 0.0, -0.2], 0.25)];
        for v in 0..H {
            for u in 0..W {
                let dir = pose.rot([(u as f32 - CX) / F, (v as f32 - CY) / F, 1.0]);
                let o = pose.t;
                // room walls: exit distance
                let mut best = f32::MAX;
                for k in 0..3 {
                    let ta = (room.0[k] - o[k]) / dir[k];
                    let tb = (room.1[k] - o[k]) / dir[k];
                    best = best.min(ta.max(tb));
                }
                for (lo, hi) in boxes {
                    let (mut t0, mut t1) = (0f32, f32::MAX);
                    for k in 0..3 {
                        let ta = (lo[k] - o[k]) / dir[k];
                        let tb = (hi[k] - o[k]) / dir[k];
                        t0 = t0.max(ta.min(tb));
                        t1 = t1.min(ta.max(tb));
                    }
                    if t0 < t1 && t0 > 0.0 {
                        best = best.min(t0);
                    }
                }
                for (c, r) in balls {
                    let oc = sub(o, c);
                    let (a, b, cc) = (dot(dir, dir), 2.0 * dot(oc, dir), dot(oc, oc) - r * r);
                    let disc = b * b - 4.0 * a * cc;
                    if disc > 0.0 {
                        let t = (-b - disc.sqrt()) / (2.0 * a);
                        if t > 0.0 {
                            best = best.min(t);
                        }
                    }
                }
                if best > 0.8 && best < 4.5 {
                    d[v * W + u] = best;
                    let t = tex(add(o, mul(dir, best)));
                    rgb[v * W + u] = [t, t, t, 255];
                }
            }
        }
        (d, rgb)
    }

    #[test]
    fn room_spin_and_walk() {
        let mut vol = Volume::new_room(0.015);
        let mut tr = Tracker::new(Pose::IDENTITY);
        let mut worst = 0f32;
        let max_d = max_depth(true);
        let n: usize = std::env::var("KSCAN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(240);
        let p0 = Pose::look_at([0.0; 3], [0.0, 0.15, 1.0]);
        let g_world = p0.inverse().rot([0.0, 1.0, 0.0]);
        for k in 0..n {
            // spin a full turn while walking a small circle
            let yaw = (k as f32 / n as f32) * std::f32::consts::TAU;
            let eye = [0.4 * (yaw * 0.5).sin(), 0.05 * (k as f32 * 0.2).sin(), -0.4 + 0.4 * (yaw * 0.5).cos()];
            let truth = if k == 0 { Pose::IDENTITY } else { p0.inverse().then(&Pose::look_at(eye, add(eye, [yaw.sin(), 0.15, yaw.cos()]))) };
            let (depth, rgb) = render_room_rgb(&p0.then(&truth));
            let a = truth.inverse().rot(g_world);
            let frame = make_frame(&depth, Some(&rgb));
            if k > 0 {
                let st = tr.track(&frame, &vol, max_d, Some((a, g_world)));
                assert!(matches!(st, TrackState::Ok { .. }), "lost at frame {k}: {st:?}");
            }
            let err = dot(sub(tr.pose.t, truth.t), sub(tr.pose.t, truth.t)).sqrt();
            worst = worst.max(err);
            vol.allocate(&depth, &tr.pose, max_d);
            vol.integrate(&depth, Some(&rgb), &tr.pose, max_d, tr.fuse_weight);
            tr.update_model(&vol, &frame);
        }
        println!("room worst error {:.1} mm", worst * 1000.0);
        let t0 = Instant::now();
        let m = mesh::extract(&vol, &mesh::Opts { format: mesh::Format::Ply, watertight: true, clean: true, cut_cm: 0.0 }, [0.0, -1.0, 0.0]);
        println!("room mesh {} tris in {:.1}s", m.t.len(), t0.elapsed().as_secs_f32());
        mesh::save(&m, mesh::Format::Ply, &std::env::temp_dir().join("kscan_room.ply")).unwrap();
        mesh::save(&m, mesh::Format::Stl, &std::env::temp_dir().join("kscan_room.stl")).unwrap();
        assert!(worst < 0.1, "room drift {worst}");
        assert!(m.t.len() > 10000);
    }
}
#[cfg(test)]
mod tests_free {
    use super::*;

    /// Free movement: walk, crouch to the floor, stand up, stare at floor and ceiling, turn.
    pub fn path(k: usize, n: usize) -> Pose {
        let tau = std::f32::consts::TAU;
        let pitch_at = |k: usize| ((k as f32 / n as f32) * tau * 3.0).sin() * 0.9; // ±52°: floor and ceiling fill the view
        // people walk while looking ahead and mostly stand still while looking straight up/down
        let walk: f32 = (0..k).map(|i| pitch_at(i).cos().powi(6)).sum::<f32>() / n as f32 * 1.6;
        let f = k as f32 / n as f32;
        let yaw = f * tau * 0.75;
        let pitch = pitch_at(k);
        let height = 0.15 * (1.0 - (f * tau * 2.0).cos()) - 0.15; // stand up 0.3 m, then crouch 0.3 m (y is down)
        let eye = [-0.7 + 0.3 * (walk * tau).sin(), height, -0.2 + 0.3 * (walk * tau).cos()];
        let dir = [yaw.sin() * pitch.cos(), -pitch.sin(), yaw.cos() * pitch.cos()];
        let p = Pose::look_at(eye, add(eye, dir));
        let p0 = Pose::look_at([-0.7, -0.15, 0.1], [-0.7, -0.15, 1.1]);
        p0.inverse().then(&p)
    }

    #[test]
    fn move_freely() {
        let g_world0 = [0.0f32, 1.0, 0.0];
        for n in [300usize, 150] {
            let mut vol = Volume::new_room(0.015);
            let mut tr = Tracker::new(Pose::IDENTITY);
            let p0 = path(0, n);
            let g_world = p0.inverse().rot(g_world0);
            let (mut lost, mut nodepth, mut skipped, mut worst, mut first_loss) = (0, 0, 0, 0f32, None);
            let mut track_ms = 0f32;
            for k in 0..n {
                let truth = p0.inverse().then(&path(k, n));
                let (depth, rgb) = super::tests_room::render_room_rgb(&p0.then(&truth));
                let mut rgb = rgb;
                if std::env::var("KS_NOISE").is_ok() {
                    // camera noise + auto-exposure flicker
                    let gain = 1.0 + 0.12 * ((k as f32) * 0.37).sin();
                    let mut seed = (k as u32).wrapping_mul(2654435761) | 1;
                    for c in rgb.iter_mut().filter(|c| c[3] != 0) {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        let nz = (seed % 25) as f32 - 12.0;
                        let v = (c[0] as f32 * gain + nz).clamp(0.0, 255.0) as u8;
                        *c = [v, v, v, 255];
                    }
                }
                let rgb = (std::env::var("KS_NOCOLOR").is_err()).then_some(rgb);
                let a = truth.inverse().rot(g_world);
                let mut fuse = true;
                let frame = make_frame(&depth, rgb.as_deref());
                if k > 0 {
                    let t0 = Instant::now();
                    let st = tr.track(&frame, &vol, 4.0, Some((a, g_world)));
                    track_ms += t0.elapsed().as_secs_f32() * 1000.0;
                    if std::env::var("KS_TRACE").is_ok() && n == 300 && k % 6 == 0 {
                        let e = sub(tr.pose.t, truth.t);
                        let pitch = (truth.r[1][2]).asin().to_degrees();
                        println!("TRACE k {k}: {st:?} degen {} err {:.0}mm ({:.0},{:.0},{:.0}) rot {:.1}deg pitch {pitch:.0}", tr.degenerate, dot(e, e).sqrt() * 1000.0, e[0]*1000.0, e[1]*1000.0, e[2]*1000.0, tr.pose.angle_to(&truth).to_degrees());
                    }
                    match st {
                        TrackState::Ok { fuse: f } => fuse = f,
                        TrackState::NoDepth => { nodepth += 1; continue; }
                        TrackState::Lost => { lost += 1; first_loss.get_or_insert(k); continue; }
                    }
                }
                let e = dot(sub(tr.pose.t, truth.t), sub(tr.pose.t, truth.t)).sqrt();
                worst = worst.max(e);
                if fuse {
                    vol.allocate(&depth, &tr.pose, 4.0);
                    vol.integrate(&depth, rgb.as_deref(), &tr.pose, 4.0, tr.fuse_weight);
                } else {
                    skipped += 1;
                }
                tr.update_model(&vol, &frame);
            }
            println!("tracking {:.1} ms/frame", track_ms / n as f32);
            println!("free move, {n} frames: lost {lost} (first {first_loss:?}), blind {nodepth}, not fused {skipped}, worst {:.0} mm", worst * 1000.0);
            assert_eq!(lost, 0);
            // the synthetic path slides along flat walls, which depth alone can't measure
            assert!(worst < 0.25, "drift {worst}");
        }
    }
}
#[cfg(test)]
mod tests_bias {
    use super::*;
    #[test]
    fn static_camera_bias() {
        // camera standing still, looking at various parts of the room: the pose must not creep
        for (name, dir) in [("wall", [0.0f32, 0.0, 1.0]), ("down", [0.3, 0.7, 1.0]), ("corner", [1.0, 0.1, 1.0])] {
            let mut vol = Volume::new_room(0.01);
            let p0 = Pose::look_at([-0.6, -0.2, 0.0], add([-0.6, -0.2, 0.0], dir));
            let (depth, rgb) = super::tests_room::render_room_rgb(&p0);
            let mut tr = Tracker::new(Pose::IDENTITY);
            for k in 0..300 {
                let f = make_frame(&depth, Some(&rgb));
                if k > 0 {
                    tr.track(&f, &vol, 4.0, None);
                }
                vol.allocate(&depth, &tr.pose, 4.0);
                vol.integrate(&depth, None, &tr.pose, 4.0, FULL);
                tr.update_model(&vol, &f);
            }
            println!("BIAS {name}: after 300 still frames pos {:?} ({:.2} mm)", tr.pose.t, dot(tr.pose.t, tr.pose.t).sqrt() * 1000.0);
        }
    }
}

#[cfg(test)]
mod tests_pivot {
    use super::*;
    #[test]
    fn pivot_is_recovered() {
        let truth = [0.0f32, 0.042, 0.012];
        *TILT_PIVOT.write().unwrap() = truth;
        let base = Pose::look_at([0.3, -0.2, 0.1], [0.5, -0.1, 1.5]);
        let samples: Vec<Pose> = [-27.0f32, -18.0, -9.0, 9.0, 18.0, 27.0].iter().map(|d| tilted(&base, d.to_radians())).collect();
        let p = calibrate_pivot(&base, &samples).expect("fit");
        println!("fit {:?} truth {:?}", p, truth);
        assert!((p[1] - truth[1]).abs() < 0.002 && (p[2] - truth[2]).abs() < 0.002);
    }
}
