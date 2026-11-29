//! Minimal FFI over the Kinect for Windows v1 flat C API (Kinect10.dll), loaded at runtime.
#![allow(dead_code)]

use libloading::Library;
use std::ffi::c_void;
use std::ptr::{null, null_mut};

pub type Hr = i32;
pub type Handle = *mut c_void;

pub const INIT_DEPTH_PLAYER: u32 = 0x1;
pub const INIT_COLOR: u32 = 0x2;
pub const INIT_SKELETON: u32 = 0x8;
pub const IMG_DEPTH_PLAYER: i32 = 0;
pub const IMG_COLOR: i32 = 1;
pub const IMG_DEPTH: i32 = 4;
pub const INIT_DEPTH: u32 = 0x20;
pub const RES_320X240: i32 = 1;
pub const RES_640X480: i32 = 2;

#[repr(C)]
pub struct ImageFrame {
    pub timestamp: i64,
    pub frame_number: u32,
    pub image_type: i32,
    pub resolution: i32,
    pub texture: *mut FrameTexture,
    pub flags: u32,
    pub view_area: [i32; 3],
}

#[repr(C)]
pub struct FrameTexture {
    vtbl: *const TextureVtbl,
}

#[repr(C)]
struct TextureVtbl {
    _query_interface: *const c_void,
    _add_ref: *const c_void,
    _release: *const c_void,
    _buffer_len: *const c_void,
    _pitch: *const c_void,
    lock_rect: unsafe extern "system" fn(*mut FrameTexture, u32, *mut LockedRect, *mut c_void, u32) -> Hr,
    _get_level_desc: *const c_void,
    unlock_rect: unsafe extern "system" fn(*mut FrameTexture, u32) -> Hr,
}

#[repr(C)]
struct LockedRect {
    pitch: i32,
    size: i32,
    bits: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SkeletonData {
    pub tracking_state: i32,
    pub tracking_id: u32,
    pub enrollment_index: u32,
    pub user_index: u32,
    pub position: Vec4,
    pub joints: [Vec4; 20],
    pub joint_states: [i32; 20],
    pub quality_flags: u32,
}

#[repr(C)]
pub struct SkeletonFrame {
    pub timestamp: i64,
    pub frame_number: u32,
    pub flags: u32,
    pub floor_clip_plane: Vec4,
    pub normal_to_gravity: Vec4,
    pub data: [SkeletonData; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BoneRotation {
    pub matrix: [f32; 16],
    pub quat: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BoneOrientation {
    pub end_joint: i32,
    pub start_joint: i32,
    pub hierarchical: BoneRotation,
    pub absolute: BoneRotation,
}

pub struct Nui {
    _lib: Library,
    pub initialize: unsafe extern "system" fn(u32) -> Hr,
    pub shutdown: unsafe extern "system" fn(),
    pub sensor_count: unsafe extern "system" fn(*mut i32) -> Hr,
    pub stream_open: unsafe extern "system" fn(i32, i32, u32, u32, Handle, *mut Handle) -> Hr,
    pub next_frame: unsafe extern "system" fn(Handle, u32, *mut *const ImageFrame) -> Hr,
    pub release_frame: unsafe extern "system" fn(Handle, *const ImageFrame) -> Hr,
    pub set_angle: unsafe extern "system" fn(i32) -> Hr,
    pub get_angle: unsafe extern "system" fn(*mut i32) -> Hr,
    pub skeleton_enable: unsafe extern "system" fn(Handle, u32) -> Hr,
    pub skeleton_next: unsafe extern "system" fn(u32, *mut SkeletonFrame) -> Hr,
    pub smooth: Option<unsafe extern "system" fn(*mut SkeletonFrame, *const c_void) -> Hr>,
    pub bone_orient: Option<unsafe extern "system" fn(*const SkeletonData, *mut BoneOrientation) -> Hr>,
    pub depth_to_color:
        Option<unsafe extern "system" fn(i32, i32, *const c_void, i32, i32, u16, *mut i32, *mut i32) -> Hr>,
    pub create_sensor: Option<unsafe extern "system" fn(i32, *mut *mut c_void) -> Hr>,
}

/// The sensor's built-in accelerometer (INuiSensor COM interface).
pub struct Accel {
    sensor: *mut c_void,
}

impl Accel {
    /// Gravity direction in camera space (x right, y down, z forward, un-mirrored), unit length.
    pub fn read(&self) -> Option<[f32; 3]> {
        unsafe {
            let vtbl = *(self.sensor as *const *const usize);
            let f: unsafe extern "system" fn(*mut c_void, *mut Vec4) -> Hr = std::mem::transmute(*vtbl.add(33));
            let mut v = Vec4 { x: 0.0, y: 0.0, z: 0.0, w: 0.0 };
            if f(self.sensor, &mut v) < 0 {
                return None;
            }
            // SDK sensor space: x left, y up, z forward (gravity reads (0,-1,0) when level)
            let g = [-v.x, -v.y, v.z];
            let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            (n > 0.5 && n < 1.5).then(|| [g[0] / n, g[1] / n, g[2] / n])
        }
    }
}

impl Accel {
    /// Lock (or release) the colour camera's auto exposure and white balance, so brightness
    /// stays consistent during a scan. Returns false if the sensor doesn't support it.
    pub fn lock_camera(&self, lock: bool) -> bool {
        unsafe {
            let vtbl = *(self.sensor as *const *const usize);
            let get_settings: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> Hr = std::mem::transmute(*vtbl.add(30));
            let mut cs: *mut c_void = null_mut();
            if get_settings(self.sensor, &mut cs) < 0 || cs.is_null() {
                return false;
            }
            let cv = *(cs as *const *const usize);
            let set_awb: unsafe extern "system" fn(*mut c_void, i32) -> Hr = std::mem::transmute(*cv.add(3));
            let set_ae: unsafe extern "system" fn(*mut c_void, i32) -> Hr = std::mem::transmute(*cv.add(29));
            let get_ae: unsafe extern "system" fn(*mut c_void, *mut i32) -> Hr = std::mem::transmute(*cv.add(30));
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*cv.add(2));
            let on = if lock { 0 } else { 1 };
            let a = set_ae(cs, on);
            let b = set_awb(cs, on);
            let mut now = -1;
            get_ae(cs, &mut now);
            release(cs);
            a >= 0 && b >= 0 && now == on
        }
    }
}

impl Drop for Accel {
    fn drop(&mut self) {
        unsafe {
            let vtbl = *(self.sensor as *const *const usize);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
            release(self.sensor);
        }
    }
}

unsafe impl Send for Nui {}

impl Nui {
    pub fn load() -> Result<Self, String> {
        unsafe {
            let lib = Library::new("Kinect10.dll").map_err(|e| format!("Could not load Kinect10.dll: {e}"))?;
            macro_rules! req {
                ($n:literal) => {
                    *lib.get(concat!($n, "\0").as_bytes()).map_err(|e| format!("Kinect10.dll missing {}: {e}", $n))?
                };
            }
            macro_rules! opt {
                ($n:literal) => {
                    lib.get(concat!($n, "\0").as_bytes()).ok().map(|s| *s)
                };
            }
            Ok(Self {
                initialize: req!("NuiInitialize"),
                shutdown: req!("NuiShutdown"),
                sensor_count: req!("NuiGetSensorCount"),
                stream_open: req!("NuiImageStreamOpen"),
                next_frame: req!("NuiImageStreamGetNextFrame"),
                release_frame: req!("NuiImageStreamReleaseFrame"),
                set_angle: req!("NuiCameraElevationSetAngle"),
                get_angle: req!("NuiCameraElevationGetAngle"),
                skeleton_enable: req!("NuiSkeletonTrackingEnable"),
                skeleton_next: req!("NuiSkeletonGetNextFrame"),
                smooth: opt!("NuiTransformSmooth"),
                bone_orient: opt!("NuiSkeletonCalculateBoneOrientations"),
                depth_to_color: opt!("NuiImageGetColorPixelCoordinatesFromDepthPixelAtResolution"),
                create_sensor: opt!("NuiCreateSensorByIndex"),
                _lib: lib,
            })
        }
    }

    pub fn accelerometer(&self) -> Option<Accel> {
        let f = self.create_sensor?;
        let mut p: *mut c_void = null_mut();
        unsafe { (f(0, &mut p) >= 0 && !p.is_null()).then_some(Accel { sensor: p }) }
    }

    pub fn count(&self) -> i32 {
        let mut c = 0;
        unsafe {
            if (self.sensor_count)(&mut c) < 0 {
                return 0;
            }
        }
        c
    }

    pub fn angle(&self) -> Option<i32> {
        let mut a = 0;
        unsafe { ((self.get_angle)(&mut a) >= 0).then_some(a) }
    }

    pub fn open(&self, kind: i32, res: i32) -> Option<Handle> {
        let mut h: Handle = null_mut();
        unsafe { ((self.stream_open)(kind, res, 0, 2, null_mut(), &mut h) >= 0 && !h.is_null()).then_some(h) }
    }

    /// Grab the next frame of a stream (non-blocking) and hand its pixels + pitch to `f`.
    pub fn with_frame(&self, stream: Handle, f: impl FnOnce(&[u8], usize)) -> bool {
        unsafe {
            let mut fr: *const ImageFrame = null();
            if (self.next_frame)(stream, 0, &mut fr) < 0 || fr.is_null() {
                return false;
            }
            let tex = (*fr).texture;
            if !tex.is_null() {
                let mut lr = LockedRect { pitch: 0, size: 0, bits: null() };
                ((*(*tex).vtbl).lock_rect)(tex, 0, &mut lr, null_mut(), 0);
                if lr.pitch > 0 && lr.size > 0 && !lr.bits.is_null() {
                    f(std::slice::from_raw_parts(lr.bits, lr.size as usize), lr.pitch as usize);
                }
                ((*(*tex).vtbl).unlock_rect)(tex, 0);
            }
            (self.release_frame)(stream, fr);
            true
        }
    }
}
