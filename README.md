# Pinyon NFG v0.2

Experimental neural frame generation for Pinyon Shift, targeting Intel AI Boost NPUs.

## What is implemented

- Pretrained RIFE v4.9 motion-aware neural midpoint synthesis using OpenVINO.
- Verified SHA256 model download, explicit NPU/CPU/GPU device selection, static padded input shapes.
- Real 2x video interpolation (MP4, no audio, fixed-rate input assumed).
- Experimental desktop-region capture with a separate preview window, bounded capture queue, dropped-frame handling and latency reporting.
- Original non-neural blend benchmark retained as a device sanity check.

This is **not** integrated into the Pinyon Shift renderer or a game swapchain. The live preview uses CPU staging and does not guarantee display refresh synchronization, input responsiveness, 2x live FPS, or zero-copy. It must not overlap the capture area. It is not a fullscreen game overlay.

## First test on Windows

Install Python 3.12 x64, Git, and the Intel NPU driver. Authenticate Git to access the private repository.

```powershell
git clone https://github.com/SSTGxf/Pinyon-NFG.git
cd Pinyon-NFG
powershell -ExecutionPolicy Bypass -File .\run-nfg.ps1
```

Already cloned? Run git pull first. The default test is genuine RIFE interpolation at 640x360 (padded internally to 640x384). The model is downloaded automatically and hash-checked. No CPU fallback. Inspect results/nfg.json and results/neural_midpoint.png. If NPU compilation fails, copy the entire error. To distinguish a model problem from an NPU compiler limitation, run -Device CPU explicitly; this is a diagnostic, not the target backend.

### 720p benchmark

```powershell
powershell -ExecutionPolicy Bypass -File .\run-nfg.ps1 -Width 1280 -Height 720 -Iterations 30
```

On the tested Intel AI Boost system with OpenVINO 2026.5.1, full-frame RIFE compiled at 640x360. At 1280x720 the NPU compiler reported insufficient on-chip memory for GridSample. To benchmark a 720p output on that NPU, run overlapping 640x384 crops at native pixel scale:

```powershell
& .\run-nfg.ps1 -Width 1280 -Height 720 -TileSize 640,384 -Report results/720p-npu-tiled/nfg.json
```

Tiled mode stitches the crop interiors and reports summed tile inference time and total frame processing time. Motion crossing crop boundaries can produce seams. Full-frame 720p can be tested separately with `-Device CPU`.

### Experimental low-latency 720p mode

Run from PowerShell in the project directory:

```powershell
& .\run-nfg.ps1 -Width 1280 -Height 720 -MotionSize 128,64 -Iterations 100 -Report results/coarse-fast/nfg.json
```

This uses the forward branch of the first RIFE 4.9 block with the verified weights. It skips the reverse pass and all refinement stages. The NPU predicts motion and a mask from reduced inputs. OpenCV on the CPU upsamples these fields, warps the original frames and blends them at 720p. Motion dimensions must be positive multiples of 64. Use this option alone, without tiling or custom weights.

Pipeline timing includes preprocessing, inference and host synthesis. It excludes compilation, capture and presentation. The benchmark repeats one synthetic pair. The fast mode showed ghosting on the 128-pixel square movement, with midpoint error close to simple averaging.

### Real video frame generation

Record a short FH1 clip in windowed mode first. Run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-nfg.ps1 -Mode video -InputVideo "C:\clips\fh1.mp4" -OutputVideo "results\fh1-2x.mp4"
```

Output is resized to configured inference resolution, with a generated frame between adjacent originals and one final repeated frame for duration. For a constant 30 FPS clip, the file is encoded at 60 FPS even if processing takes longer than real time. Audio is not copied.

### Live preview (experimental)

Place FH1 in a window, then specify the actual desktop coordinates of its client area and a separate visible preview location. Example only, for a desktop with adequate space:

```powershell
& .\run-nfg.ps1 -Mode live -Region 0,0,640,360 -Preview 700,0 -Width 640 -Height 360 -Fps 30
```

Run the above from PowerShell with an appropriate execution policy for this script. Adjust coordinates for DPI scaling, window borders and monitor arrangement. Keep the preview entirely outside the capture region; do not move it over the game. Q or Esc in the preview exits, or Ctrl+C in the terminal. Output update rate is counted at the application level, not measured display FPS. Duplicate captures are ignored; pairs interrupted by dropped captures are not interpolated. Scene cuts can still produce artifacts.

### Compare with the old control

```powershell
powershell -ExecutionPolicy Bypass -File .\run-test.ps1
```

The old control simply averages two frames; it is not neural interpolation.

## Roadmap

1. Verify RIFE NPU compilation and output quality; compare CPU and NPU.
2. Benchmark at 360p, 540p and 720p, both idle and while FH1 runs. Target P95 pipeline below 15 ms, not yet achieved.
3. If RIFE is unsupported or too slow, investigate a smaller NPU-compatible motion model and/or split motion warping. Do not claim successful offload until measured.
4. Integrate an optional C++ OpenVINO path into Pinyon Shift's actual renderer and presenter, reuse HUD-free frames, handle camera cuts and synchronization, and measure full end-to-end latency.

The model source and license are in [MODEL.md](MODEL.md). Generated frames do not increase native simulation rate or double input responsiveness.
