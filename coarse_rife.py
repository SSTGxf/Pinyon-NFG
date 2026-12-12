"""Single-pass RIFE 4.9 coarse motion with full-resolution host warping."""
import time

import cv2
import numpy as np
import openvino as ov

from nfg_model import download_model


class CoarseRife:
    def __init__(self, device, width, height, motion_size):
        self.width, self.height = width, height
        self.w, self.h = motion_size
        self.device = device
        if min(width, height) < 32 or any(v < 64 or v % 64 for v in motion_size):
            raise ValueError("Use frame dimensions >=32 and positive multiples of 64 for motion")
        core = ov.Core()
        graph = core.read_model(str(download_model()))
        shape = [1, 3, self.h, self.w]
        graph.reshape({"img0": shape, "img1": shape, "timestep": [1]})
        # Stop before the first dense resize, reverse pass and refinement stages.
        head = next(node for node in graph.get_ordered_ops()
                    if node.friendly_name == "/block0/lastconv/lastconv.1/DepthToSpace")
        graph.input("timestep").replace(ov.opset13.constant(np.array([0.5], np.float32)).output(0))
        motion = ov.Model([head.output(0)], [graph.input(key).get_node() for key in ("img0", "img1")])
        start = time.perf_counter()
        compiled = core.compile_model(motion, device, {"PERFORMANCE_HINT": "LATENCY"})
        self.compile_ms = (time.perf_counter() - start) * 1000
        self.execution_devices = compiled.get_property("EXECUTION_DEVICES")
        self.request = compiled.create_infer_request()
        self.grid = np.indices((height, width), dtype=np.float32)[::-1]
        self.maps = np.empty_like(self.grid)
        self.warped = np.empty((2, height, width, 3), np.uint8)
        self.weights = np.empty_like(self.grid)
        self.scale = np.array([8 * width / self.w, 8 * height / self.h], np.float32)

    def prepare(self, frame):
        small = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.dnn.blobFromImage(small, scalefactor=1 / 255)

    def interpolate(self, a, b):
        start = time.perf_counter()
        inputs = {"img0": self.prepare(a), "img1": self.prepare(b)}
        before = time.perf_counter()
        self.request.infer(inputs, share_inputs=True, share_outputs=True)
        field = self.request.get_output_tensor().data[0]
        infer_ms = 1000 * (time.perf_counter() - before)
        if not np.isfinite(field).all():
            raise RuntimeError("Non-finite motion prediction")
        size = (self.width, self.height)
        for index, frame in enumerate((a, b)):
            for axis in range(2):
                coords = self.maps[axis]
                cv2.resize(field[2 * index + axis] * self.scale[axis], size, dst=coords)
                cv2.add(coords, self.grid[axis], dst=coords)
            cv2.remap(frame, *self.maps, cv2.INTER_LINEAR, dst=self.warped[index],
                      borderMode=cv2.BORDER_REPLICATE)
        mask = 1 / (1 + np.exp(-np.clip(field[4], -20, 20)))
        cv2.resize(mask, size, dst=self.weights[0])
        cv2.subtract(1.0, self.weights[0], dst=self.weights[1])
        result = cv2.blendLinear(*self.warped, *self.weights)
        return result, infer_ms, 1000 * (time.perf_counter() - start)
