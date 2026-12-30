# Drone detection on Raspberry Pi 5

Train a single-class YOLO detector on [DUT-Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV) and run it with a Camera Module 2 using NCNN.

**Choose a model** by editing this line near the top of [train.py](train.py) or passing `--model yolo26s.pt` for one run.

```python
MODEL = "yolo26n.pt"
```

## Train

Use Python 3.11 in a virtual environment. For NVIDIA GPUs, install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) first.

Save the detection archives as [raw/train.zip](https://drive.google.com/open?id=1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj), [raw/val.zip](https://drive.google.com/open?id=1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n) and optionally [raw/test.zip](https://drive.google.com/open?id=1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0). Keep them zipped. The converter reads Pascal VOC annotations and preserves the original splits.

```bash
python -m pip install -r requirements.txt
python prepare.py
python train.py --device 0 --batch 8 --epochs 60
```

On Windows, pinned memory is disabled for both training and validation to avoid CUDA mapping errors. GPU acceleration stays enabled with `--device 0`. For an RTX 5080, try:

```powershell
python train.py --device 0 --batch 32 --epochs 100 --workers 2
```

For a quick CPU trial on the Pi, use `python train.py --epochs 1 --fraction 0.01`. Run `python train.py` for full CPU training. A GPU is recommended for longer runs.

Training varies brightness, saturation, scale and rotation. Mild blur and noise simulate camera conditions. Use `--no-effects` to compare runs with and without blur and noise.

## Evaluate and export

Use the checkpoint path printed by training. Compare 640 and 512 on validation data. Reserve `split=test` for the final evaluation if you included the test archive.

```bash
yolo detect val model=runs/drone/weights/best.pt data=dataset/data.yaml split=val imgsz=640
yolo export model=runs/drone/weights/best.pt format=ncnn imgsz=640 device=cpu
```

## Run on the Pi

On 64-bit Raspberry Pi OS, copy the exported `best_ncnn_model` directory next to [camera.py](camera.py). Run these commands from the project directory.

```bash
sudo apt install python3-picamera2 python3-venv
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install "ultralytics>=8.4.100,<9" ncnn
python camera.py --camera 0 --imgsz 640 --show
```

Omit `--show` for headless use. FPS includes capture and inference after warm-up. Press **Q** in the preview or **Ctrl+C** in the terminal to stop.

For stereo, detect drones on the reference camera. Depth estimation is a separate step requiring a calibrated, synchronized pair.

## Verification

Run `python -m unittest -v` for converter tests. Trained weights and hardware measurements are not included. Check recall on local flights at a few metres and count false alarms on clips without drones.

[Dataset paper and downloads](https://github.com/wangdongdut/DUT-Anti-UAV) | [Ultralytics Pi benchmarks](https://docs.ultralytics.com/guides/raspberry-pi/)
