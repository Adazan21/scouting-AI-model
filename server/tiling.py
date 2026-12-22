"""Detect on a large photo by cutting it into overlapping tiles.

A 4K camera frame scaled down to the model's 1280 px loses two thirds of its detail, and
small pollen sacs disappear. Running the model on overlapping full-detail tiles keeps
every pixel; boxes found twice in the overlap are merged.
"""
import torch
from torchvision.ops import nms


def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


def detect_tiled(model, image, tile=1280, overlap=0.2, conf=0.4, device=None, merge_iou=0.5):
    """Return (boxes xyxy, confidences, classes) as lists, in whole-image pixels."""
    h, w = image.shape[:2]
    boxes, confs, classes = [], [], []
    for y in tile_starts(h, tile, overlap):
        for x in tile_starts(w, tile, overlap):
            crop = image[y : y + tile, x : x + tile]
            r = model.predict(crop, imgsz=tile, conf=conf, device=device, verbose=False)[0]
            for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                boxes.append([x1 + x, y1 + y, x2 + x, y2 + y])
                confs.append(c)
                classes.append(int(k))
    if not boxes:
        return [], [], []
    keep = nms(torch.tensor(boxes), torch.tensor(confs), merge_iou).tolist()
    return [boxes[i] for i in keep], [confs[i] for i in keep], [classes[i] for i in keep]
