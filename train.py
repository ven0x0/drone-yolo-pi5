"""Fine-tune a single-class detector on Raspberry Pi CPU or a CUDA GPU."""
import argparse
from pathlib import Path

# Change this checkpoint to train a different detector.
MODEL = "yolo26n.pt"


def camera_effects():
    """Occasionally soften a frame or add noise to mimic low light and motion."""
    import albumentations as A

    return [
        A.OneOf([A.MotionBlur(blur_limit=(3, 5), p=1),
                 A.GaussianBlur(blur_limit=(3, 5), p=1)], p=0.15),
        A.GaussNoise(std_range=(0.01, 0.04), p=0.12),
    ]


def main():
    """Fine-tune the chosen checkpoint and print the best validation weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"))
    parser.add_argument("--model", default=MODEL, help=f"Starting weights (default: {MODEL})")
    parser.add_argument("--no-effects", action="store_true", help="Disable camera blur and noise")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=1.0)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Dataset missing. Run python prepare.py first.")
    from ultralytics import YOLO

    model = YOLO(args.model)
    print(f"Starting weights: {args.model}")
    model.train(data=str(args.data.resolve()), device=args.device, batch=args.batch,
                augmentations=[] if args.no_effects else camera_effects(),
                hsv_v=0.30, hsv_s=0.25, degrees=5, scale=0.25, fliplr=0.5,
                mosaic=0.25, close_mosaic=min(10, args.epochs // 5),
                epochs=args.epochs, imgsz=args.imgsz, workers=args.workers,
                fraction=args.fraction, cache=False, patience=15, seed=42,
                project=str(Path("runs").resolve()), name="drone")
    print(f"Best checkpoint: {model.trainer.best}")


if __name__ == "__main__":
    main()
