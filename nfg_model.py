"""Real RIFE 4.9 midpoint inference on an explicitly selected OpenVINO device."""
from pathlib import Path
import hashlib
import time
import urllib.request
import numpy as np

URL = "https://huggingface.co/edgetools/rife/resolve/main/rife49.onnx"
SHA256 = "76e4cef9ab42fa7dd4e8f6e4aba47462051e3faa969e4bca6479784fbab0ac6f"
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "rife49.onnx"

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download_model(path=DEFAULT_MODEL):
    path = Path(path)
    if path.exists() and digest(path) == SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".download")
    try:
        print("Downloading pretrained RIFE 4.9 (21.5 MB)...", flush=True)
        urllib.request.urlretrieve(URL, tmp)
        if digest(tmp) != SHA256:
            raise RuntimeError("Model SHA256 mismatch; refusing to load")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path

class Rife:
    def __init__(self, device="NPU", width=640, height=360, model=None):
        import openvino as ov
        if min(width,height) < 32:
            raise ValueError("Width and height must be at least 32")
        self.width, self.height = width, height
        self.w = (width+31)//32*32
        self.h = (height+31)//32*32
        self.core = ov.Core()
        print("OpenVINO", ov.__version__, "devices:", self.core.available_devices, flush=True)
        if device not in self.core.available_devices and not any(d.startswith(device+".") for d in self.core.available_devices):
            raise RuntimeError(f"{device} unavailable; no CPU fallback. Install the device driver.")
        graph = self.core.read_model(str(model or download_model()))
        ports = {p.get_any_name(): p for p in graph.inputs}
        if set(ports) != {"img0","img1","timestep"}:
            raise ValueError(f"Unexpected RIFE input names: {list(ports)}")
        graph.reshape({ports["img0"]: [1,3,self.h,self.w], ports["img1"]: [1,3,self.h,self.w], ports["timestep"]: [1]})
        print(f"Compiling {device} at {self.w}x{self.h} padded resolution...", flush=True)
        t = time.perf_counter()
        self.compiled = self.core.compile_model(graph, device, {"PERFORMANCE_HINT":"LATENCY"})
        self.compile_ms = (time.perf_counter()-t)*1000
        self.req = self.compiled.create_infer_request()
        self.device = device
        self.execution_devices = self.compiled.get_property("EXECUTION_DEVICES")
        print("Compiled in", round(self.compile_ms), "ms; execution devices:", self.execution_devices, flush=True)

    def prepare(self, rgb):
        if rgb.shape != (self.height,self.width,3) or rgb.dtype != np.uint8:
            raise ValueError("Expected HWC RGB uint8 at configured resolution")
        padded = np.pad(rgb, ((0,self.h-self.height),(0,self.w-self.width),(0,0)), mode="edge")
        return np.ascontiguousarray(padded.transpose(2,0,1)[None], dtype=np.float32)/np.float32(255)

    def interpolate(self, a, b):
        start = time.perf_counter()
        inputs = {"img0":self.prepare(a), "img1":self.prepare(b), "timestep":np.array([.5],dtype=np.float32)}
        t = time.perf_counter()
        self.req.infer(inputs)
        y = np.array(self.req.get_output_tensor(0).data,copy=True)
        infer_ms = (time.perf_counter()-t)*1000
        if y.shape != (1,3,self.h,self.w) or not np.isfinite(y).all():
            raise RuntimeError(f"Invalid model output {y.shape}")
        rgb = np.ascontiguousarray(np.rint(np.clip(y[0,:,:self.height,:self.width].transpose(1,2,0),0,1)*255).astype(np.uint8))
        return rgb, infer_ms, (time.perf_counter()-start)*1000


def tile_spans(length, tile_size, overlap):
    if tile_size >= length:
        return [(0, length, 0, length)]
    step = tile_size - overlap
    last = length - tile_size
    count = (last + step - 1) // step
    starts = [last * index // count for index in range(count + 1)]
    seams = [0, *((a + tile_size + b) // 2 for a, b in zip(starts, starts[1:])), length]
    return [(start, start + tile_size, left, right)
            for start, left, right in zip(starts, seams, seams[1:])]


class TiledRife:
    """Interpolate overlapping crops at native pixel scale and keep their interiors."""

    def __init__(self, device, width, height, model, tile_size):
        tile_width, tile_height = tile_size
        if min(width, height) < 32 or min(tile_size) < 64:
            raise ValueError("Frame dimensions must be at least 32 and tile dimensions at least 64")
        self.width, self.height = width, height
        self.tile_size = min(width, tile_width), min(height, tile_height)
        self.columns = tile_spans(width, self.tile_size[0], overlap=32)
        self.rows = tile_spans(height, self.tile_size[1], overlap=32)
        self.engine = Rife(device, *self.tile_size, model=model)
        self.device = self.engine.device
        self.execution_devices = self.engine.execution_devices
        self.compile_ms = self.engine.compile_ms
        self.w, self.h = self.engine.w, self.engine.h

    def interpolate(self, a, b):
        start = time.perf_counter()
        shape = (self.height, self.width, 3)
        if any(frame.shape != shape or frame.dtype != np.uint8 for frame in (a, b)):
            raise ValueError("Expected HWC RGB uint8 at configured resolution")
        output = np.empty(shape, dtype=np.uint8)
        inference_ms = 0
        for y0, y1, top, bottom in self.rows:
            for x0, x1, left, right in self.columns:
                crop, elapsed, _ = self.engine.interpolate(a[y0:y1, x0:x1], b[y0:y1, x0:x1])
                inference_ms += elapsed
                output[top:bottom, left:right] = crop[top-y0:bottom-y0, left-x0:right-x0]
        return output, inference_ms, (time.perf_counter() - start) * 1000
