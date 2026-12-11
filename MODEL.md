# Model provenance

Pinyon NFG uses a pretrained RIFE v4.9 ONNX export, not newly trained weights or a blend shader.

- Algorithm: Real-Time Intermediate Flow Estimation for Video Frame Interpolation (ECCV 2022), https://arxiv.org/abs/2011.06294
- Weights: https://github.com/hzwer/Practical-RIFE
- Export/mirror: https://huggingface.co/edgetools/rife
- Upstream model license: MIT, https://huggingface.co/edgetools/rife/blob/main/LICENSE
- SHA256: 76e4cef9ab42fa7dd4e8f6e4aba47462051e3faa969e4bca6479784fbab0ac6f

The model is downloaded on demand and checked against its published SHA256. Weights are not included in this repository. The model's license is distinct from any license for Pinyon NFG source code.

NPU support is unverified. RIFE includes spatial warping and other operations that may fail NPU compilation or be too expensive. CPU/GPU are explicit diagnostic options, never silent fallbacks.
