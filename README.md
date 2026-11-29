<div align="center">

<img src="assets/icon.svg" width="128" alt="Kinect Scan icon" />

# Kinect Scan

**Turn an old Xbox 360 Kinect into a 3D scanner for objects, people and whole rooms.**
One small Windows app, no account, no cloud. Drivers install themselves.

[![Latest release](https://img.shields.io/github/v/release/visiuun/kinect-scan?style=flat-square&label=download&color=00e0c6)](https://github.com/visiuun/kinect-scan/releases/latest)
[![Windows 10/11](https://img.shields.io/badge/Windows-10%20%7C%2011-0078d4?style=flat-square&logo=windows&logoColor=white)](#compatibility)
[![Written in Rust](https://img.shields.io/badge/written%20in-Rust-black?style=flat-square&logo=rust&logoColor=white)](#build-it-yourself)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey?style=flat-square)](LICENSE)

### [⬇ Download the latest version](https://github.com/visiuun/kinect-scan/releases/latest/download/KinectScan.exe)

</div>

---

## Quick start

1. **Plug in the Kinect**: USB into your PC and its power adapter into a wall outlet.
2. **Open `KinectScan.exe`**. The first time, it downloads and installs Microsoft's Kinect drivers for you. Approve the Windows admin prompt and you're done.
3. **Pick what you're scanning**: **Small**, **Medium**, **Person** or **Room**.
4. **Press Start scan** and move slowly around the object (or slowly turn it). Everything teal gets scanned.
5. **Stop**, check the model, then **Export model** as STL, OBJ or PLY.

### Which mode?

| Mode | Scans | How |
|---|---|---|
| **Small** | objects up to 40 cm | a fixed box. Walk around it or put it on a turntable |
| **Medium** | objects up to 80 cm | same, with a bigger box |
| **Person** | someone head to toe | they stand still in the box, you walk around them (or they turn slowly on a swivel chair) |
| **Room** | everything within 4 m | no box. Walk around and turn freely, the model grows as you go |

## What it does

- **Live 3D reconstruction** as you scan, in the style of KinectFusion: depth from every frame is fused into one smooth surface you can rotate and zoom while you work
- **Room mode** that grows without limits: the model is stored in small blocks that are only created where there's something to scan, so it can cover a whole room
- **Solid tracking**: depth and colour are both used to follow the camera, the Kinect's accelerometer keeps it level, and every frame is graded so bad ones never smear the model
- **Finds its way back** when it loses track: point the Kinect back at something you already scanned and it snaps into place by itself
- **Auto-fix drift**: after a long scan it looks for places you visited twice and straightens the whole path, the way BundleFusion and ElasticFusion do, then rebuilds the model from the recording
- **Undo** rewinds the last few seconds if something went wrong. Pause and resume to fill gaps
- **Panorama sweep**: leave the Kinect standing still and it tilts its own motor from -27° to +27°, scanning floor to ceiling with no movement errors
- **Colour**: capture the camera's colour along with the shape, exported to OBJ and PLY
- **Clean exports**: remove floating bits, cut off the table or floor, and optionally make the mesh **watertight** for 3D printing. Models come out level, in metres, standing on y = 0
- **Four detail levels**, from Low to Ultra, and live hints that tell you what to do ("slow down", "blank wall", "too close")
- **Fixes the setup for you**: installs the Kinect for Windows SDK 1.8 drivers, repairs broken driver installs, and tells you exactly what's wrong if the Kinect isn't detected

Exports go to `Documents\Kinect Scans`.

## Tips for good scans

- **Go slowly.** Smooth, slow movements track best. The app tells you when you're too fast.
- **Keep 0.8 m or more** between the Kinect and what you scan. It can't see anything closer.
- **Give it something to hold on to.** A blank wall or an empty floor on its own is impossible to track. Keep a corner, a door frame or some furniture in view.
- **Cover everything**: the top and all sides. Press **Resume** to fill holes you notice afterwards.
- **For rooms**, carry a laptop or use a long USB extension so you can walk around.
- **Run Auto-fix** after a long room scan if walls came out doubled or bent.

## Compatibility

| | |
|---|---|
| **Windows** | 10 and 11, 64-bit |
| **Kinect** | Kinect for Xbox 360 (models 1414 and 1473) with its power adapter, or Kinect for Windows v1 |
| **Drivers** | Kinect for Windows SDK 1.8, downloaded and installed by the app |
| **GPU** | Not needed. Everything runs on the CPU, so more cores help |

> [!NOTE]
> On some Windows 11 PCs, **Memory Integrity** blocks Microsoft's old Kinect camera driver. The app detects this and can turn it off for you (it asks first, and needs a restart).

## Build it yourself

You need **[Rust](https://rustup.rs)** with the MSVC toolchain (the stable `x86_64-pc-windows-msvc` toolchain is picked automatically).

```bash
git clone https://github.com/visiuun/kinect-scan.git
cd kinect-scan
cargo build --release
```

The app ends up in `target/release/kinect-scan.exe`. `cargo test --release` runs the tests.

<details>
<summary><b>Command-line tools</b></summary>

The app keeps the raw input of your latest scan (depth, brightness, accelerometer and camera path, compressed) in `%LOCALAPPDATA%\KinectScan\last_scan.kraw`. A few debugging tools work on it:

| Flag | What it does |
|---|---|
| `--replay` | re-runs tracking on the recording and writes a report and a mesh |
| `--fix` | runs Auto-fix on the recording and saves snapshots of the result |
| `--pivot` | measures where the tilt motor pivots, from a recorded panorama sweep |
| `--sweepcheck` | compares neighbouring panorama stops to see how far off the assumed tilt is |
| `--sweepsim` | rebuilds a recorded panorama sweep with the current sweep logic |
| `--accel-test` | prints live accelerometer readings |

</details>

<details>
<summary><b>Project structure</b></summary>

```
src/
├── main.rs     app, scan modes, panorama sweep, UI
├── kinect.rs   minimal bindings to Kinect10.dll (loaded at runtime) and the accelerometer
├── track.rs    camera tracking: filtered depth pyramid, point-to-plane ICP, colour term, relocalisation
├── fusion.rs   sparse TSDF volume (8³ blocks, allocated on demand) and raycasting
├── fix.rs      Auto-fix: loop closures and pose-graph optimisation
├── record.rs   compressed recording of the latest scan
├── mesh.rs     surface nets, cleanup, STL / OBJ / PLY export
└── setup.rs    driver install, repair and USB diagnostics
```

Built with Rust and [egui](https://github.com/emilk/egui), plus [rayon](https://github.com/rayon-rs/rayon) to use every CPU core, [lz4_flex](https://github.com/PSeitz/lz4_flex) for recordings and [libloading](https://github.com/nagisa/rust_libloading) to load the Kinect runtime.

</details>

## Privacy

- **Nothing leaves your PC.** No accounts, analytics or trackers. Scans and recordings stay on your disk.
- The only download is Microsoft's Kinect for Windows SDK 1.8, straight from `download.microsoft.com`, and only if the drivers aren't installed yet.

## Contributing

Bug reports, ideas and pull requests are welcome. Please [open an issue](https://github.com/visiuun/kinect-scan/issues) first for larger changes. If a scan comes out wrong, an issue with a description of what you scanned (and the `last_scan.kraw` recording, if you can share it) helps a lot.

## Credits

- Built on the ideas of **KinectFusion**, **InfiniTAM**, **ElasticFusion** and **BundleFusion**.
- Kinect drivers: Microsoft's **Kinect for Windows SDK 1.8**, downloaded from Microsoft at first run (not bundled). Kinect and Xbox are trademarks of Microsoft; this project isn't affiliated with Microsoft.

## License

**[CC BY-NC 4.0](LICENSE)**: you're free to use, change, fork and share this project for anything **non-commercial**, as long as you **credit it** with "Kinect Scan by visiuun" and a link to this repository, and say what you changed. Commercial use of any kind (selling it, paywalls, ads) is not allowed.

© 2026 visiuun
