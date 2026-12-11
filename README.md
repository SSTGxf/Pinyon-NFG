# Pinyon NFG

Experimental Neural Frame Generation for Pinyon Shift, targeting Intel AI Boost NPUs.

## Phase 0: feasibility benchmark

This is a standalone benchmark, not a working in-game frame generator. No Pinyon Shift files are modified. The default two-frame average is a non-neural control that ghosts moving objects; fast blending does not establish neural interpolation speed or quality. No trained model is bundled.

## Windows setup

Install Git, Python 3.12 x64 and the compatible Intel NPU driver. Authenticate Git with an account authorized to access this private repository.

```powershell
git clone https://github.com/SSTGxf/Pinyon-NFG.git
cd Pinyon-NFG
powershell -ExecutionPolicy Bypass -File .\run-test.ps1
```

The default test explicitly targets NPU at 1280x720. For comparisons:

```powershell
& .\.venv\Scripts\python.exe benchmark.py --device CPU GPU NPU --iterations 120 --out results/all
```

Optional trained midpoint model:
```powershell
& .\.venv\Scripts\python.exe benchmark.py --device NPU --model models/midpoint.onnx --out results/neural
```

The external model must accept two static FP16/FP32 RGB inputs (chronological order, normalized [0,1], batch 1, NCHW or NHWC) and produce one RGB midpoint at the selected resolution. Model-specific signatures require adapters. No model download is automatic.

## Results

Send results/benchmark.json and the generated midpoint PNG. The reported latency includes synchronous inference and host output copy, not game capture, preprocessing, GPU/NPU interop, HUD composition or presentation. No automatic CPU fallback. Run plugged in, first with other workloads closed, then repeat while FH1 is running to measure contention.

## Roadmap

1. Validate NPU detection and non-neural control.
2. Obtain a licensed trained interpolation model, export and validate against CPU output; benchmark 540p and 720p.
3. Aim for 720p P95 inference below 15 ms; measure gameplay contention.
4. Inspect actual Pinyon Shift renderer and presenter. Add optional C++ OpenVINO backend with bounded queues, synchronization, HUD-free color, and motion/depth only if supported by the trained model.
5. Validate end-to-end latency, frame pacing, scene cuts and fallback at 30 native / 60 displayed FPS.

The 15 ms target is an engineering goal, not a measured result. Generated frames do not double native rendering or input responsiveness.

Reference: https://docs.openvino.ai/
