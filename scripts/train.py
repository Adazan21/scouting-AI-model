"""Train a YOLO11 pollen detector with Ultralytics.

Run from the repo root with the GPU environment:
    .venv-rocm\\Scripts\\python.exe scripts\\train.py --name yolo11s_1280 --imgsz 1280 --batch 8
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

REPO_DIR = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11s.pt", help="pretrained weights to start from")
    p.add_argument("--pretrained", default="", help="when --model is a .yaml design (e.g. yolov8s-p2.yaml, extra small-object layer), copy matching weights from this .pt")
    p.add_argument("--dataset", default="pollen detection v3", help="dataset folder in the repo (v3 = 1280 px, v2 = 640 px)")
    p.add_argument("--data", default="data_trimmed.yaml", help="yaml file inside the dataset folder")
    p.add_argument("--name", default="yolo11s_trimmed", help="run name under runs/")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=1, help="data-loading processes; each uses ~1.4 GB of RAM and validation starts twice as many")
    p.add_argument("--patience", type=int, default=20, help="stop early after this many epochs without improvement")
    p.add_argument("--fraction", type=float, default=1.0, help="fraction of the training set to use (for quick tests)")
    p.add_argument("--degrees", type=float, default=0.0, help="random rotation augmentation, in degrees")
    p.add_argument("--flipud", type=float, default=0.0, help="chance of flipping an image upside down")
    p.add_argument("--resume", action="store_true", help="continue the run called --name from its last checkpoint")
    p.add_argument("--no-amp", action="store_true", help="turn off mixed precision")
    args = p.parse_args()

    if args.resume:
        # Ultralytics restores every setting from the checkpoint; only workers can be changed.
        last = REPO_DIR / "runs" / args.name / "weights" / "last.pt"
        YOLO(str(last)).train(resume=True, workers=args.workers)
        return

    model = YOLO(args.model)
    if args.pretrained:
        model.load(args.pretrained)
    model.train(
        data=str(REPO_DIR / args.dataset / args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        fraction=args.fraction,
        degrees=args.degrees,
        flipud=args.flipud,
        amp=not args.no_amp,
        device=0,
        project=str(REPO_DIR / "runs"),
        name=args.name,
        exist_ok=True,
        seed=0,
    )


if __name__ == "__main__":
    main()
