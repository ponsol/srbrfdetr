# RF-DETR solar radio burst detection

## Contents

- `srbdataset/` — dataset with `train/`, `valid/` and `test/`
- `srb_runs_final/` — trained RF-DETR checkpoints
- `train-detr.py` — trains RF-DETR on `srbdataset`
- `infer-detr-dir.py` — runs inference with a trained checkpoint on all images in a directory
- `onnxrun/` — C++ ONNX Runtime inference (`rfdetr_onnx_infer`) on all images in a directory; prints timing every 10 images, saves annotated images to `results/`

## Data and checkpoints

Download from [Releases](../../releases) and extract in the repo root:

```bash
tar xzf srbdataset.tar.gz
tar xzf srb_runs_final.tar.gz
```

## Requirements

```bash
pip install "rfdetr[onnxexport]" onnx onnxscript
```

C++: OpenCV dev package, and [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) unpacked in `~/onnxruntime`.

## Usage

```bash
python3 train-detr.py
python3 infer-detr-dir.py <image_dir>
```

ONNX:

```bash
python3 model2onnx.py
cd onnxrun && mkdir build && cd build
cmake .. && make
./rfdetr_onnx_infer <image_dir>
```
