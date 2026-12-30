"""Recompute Table 2 (segmentation) and Table 3 (area agreement) on the 40 held-out test images.

Default run: statistics only, from the included per_image_confusion.csv. No images needed.
    python rerun_table2_table3.py

Table 2 as first submitted, from per_image_confusion_submitted.csv. No images needed.
    python rerun_table2_table3.py --submitted

Full run: model predictions first. Needs the clinical images and weights, which are not public.
    python rerun_table2_table3.py --predict --data-root PATH

--data-root must contain Data/Dataset_split_train_test_266/test/{images,masks},
models/YOLO_best.pt and models/unetpp_fold5_best_best.pth.

Correction (30 December 2026): the previous version stretched each 1280 x 720 image to
736 x 736 before U-Net++ inference. U-Net++ was trained on images resized to 768 with the
aspect ratio kept and padded to a square, so inference now does the same and takes the most
probable class per pixel. Use --unet-preprocess squash to reproduce the previous behaviour.
Two further corrections: the ICC error term now removes the systematic difference between
the two measurements, and Table 3 uses the same predictions as Table 2.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASE_MASKS = HERE.parents[1] / "masks" / "root"
N_BOOT = 10000
SEED = 20261113
UNET_SIZE = 768
SQUASH_SIZE = 736
YOLO_CONF = 0.15
MODELS = ("YOLO", "UNet")
CLASSES = ("Tooth", "Root")
METRICS = ("accuracy", "dice", "iou", "precision", "recall", "specificity")


# ---------- predictions ----------
def predict_yolo(model, image_path, height, width):
    import cv2

    result = model.predict(source=str(image_path), conf=YOLO_CONF, save=False, verbose=False)[0]
    tooth = np.zeros((height, width), np.uint8)
    root = np.zeros((height, width), np.uint8)
    if result.masks is not None:
        for polygon, class_id in zip(result.masks.xy, result.boxes.cls.cpu().numpy().astype(int)):
            if len(polygon) >= 3:
                cv2.fillPoly(tooth if class_id == 0 else root, [np.round(polygon).astype(np.int32)], 1)
    tooth[root == 1] = 0
    return tooth == 1, root == 1


def load_unet(path):
    import segmentation_models_pytorch as smp
    import torch

    model = smp.UnetPlusPlus("resnet34", encoder_weights=None, in_channels=3, classes=3)
    model.load_state_dict(torch.load(path, map_location="cpu"))  # strict: stop on any mismatch
    return model.eval()


def predict_unet(model, image_path, mode):
    import cv2
    import torch

    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    if mode == "letterbox":
        scale = UNET_SIZE / max(height, width)
        new_h, new_w = int(round(height * scale)), int(round(width * scale))
        top, left = (UNET_SIZE - new_h) // 2, (UNET_SIZE - new_w) // 2
        canvas = np.zeros((UNET_SIZE, UNET_SIZE, 3), np.uint8)
        canvas[top:top + new_h, left:left + new_w] = cv2.resize(image, (new_w, new_h))
        window = (slice(top, top + new_h), slice(left, left + new_w))
    else:
        canvas = cv2.resize(image, (SQUASH_SIZE, SQUASH_SIZE), interpolation=cv2.INTER_AREA)
        window = (slice(None), slice(None))
    batch = (canvas / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    batch = torch.from_numpy(batch.transpose(2, 0, 1)[None]).float()
    with torch.no_grad():
        prob = model(batch)[0].softmax(0).numpy()
    prob = np.stack([cv2.resize(p[window], (width, height), interpolation=cv2.INTER_LINEAR) for p in prob])
    if mode == "letterbox":
        label = prob.argmax(0)
        return label == 1, label == 2
    return prob[1] > 0.5, prob[2] > 0.5


def match_public_mask(gt_root, public):
    """Return the public mask name, so that no original file name is ever written."""
    small = gt_root[::4, ::4]
    scores = {k: 2 * (small & m).sum() / max(small.sum() + m.sum(), 1) for k, m in public.items()}
    best = max(scores, key=scores.get)
    if scores[best] < 0.95:
        raise RuntimeError(f"no public mask matches this test image (best Dice {scores[best]:.3f})")
    return best


def collect_counts(data_root, mode):
    import cv2
    from ultralytics import YOLO

    test = data_root / "Data" / "Dataset_split_train_test_266" / "test"
    images = sorted((test / "images").glob("*.jpg"))
    if len(images) != 40:
        raise RuntimeError(f"expected 40 test images, found {len(images)}")
    public = {p.stem: cv2.imread(str(p), 0)[::4, ::4] > 0 for p in sorted(RELEASE_MASKS.glob("*.png"))}
    yolo = YOLO(str(data_root / "models" / "YOLO_best.pt"))
    unet = load_unet(data_root / "models" / "unetpp_fold5_best_best.pth")
    rows = []
    for number, path in enumerate(images, 1):
        label = cv2.imread(str(test / "masks" / f"{path.stem}.png"), cv2.IMREAD_UNCHANGED)
        label = label[:, :, 0] if label.ndim == 3 else label
        row = {"image": match_public_mask(label == 2, public), "pixels": label.size}
        predictions = {"YOLO": predict_yolo(yolo, path, *label.shape), "UNet": predict_unet(unet, path, mode)}
        for model, masks in predictions.items():
            for value, (name, pred) in enumerate(zip(CLASSES, masks), 1):
                gt = label == value
                row[f"{model}_{name}_tp"] = int((gt & pred).sum())
                row[f"{model}_{name}_fp"] = int((~gt & pred).sum())
                row[f"{model}_{name}_fn"] = int((gt & ~pred).sum())
        rows.append(row)
        print(f"predicted {number}/40", flush=True)
    frame = pd.DataFrame(rows).sort_values("image").reset_index(drop=True)
    if frame["image"].duplicated().any():
        raise RuntimeError("two test images matched the same public mask")
    return frame


# ---------- Table 2: pixels pooled over images ----------
def scores(tp, fp, fn, pixels):
    tn = pixels - tp - fp - fn
    return {
        "accuracy": (tp + tn) / pixels,
        "dice": 2 * tp / (2 * tp + fp + fn),
        "iou": tp / (tp + fp + fn),
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
        "specificity": tn / (tn + fp),
    }


def interval(samples):
    return np.percentile(samples, [2.5, 97.5])


def table2(frame, draws):
    pixels = frame["pixels"].to_numpy(float)
    rows = []
    for name in CLASSES:
        point, boot = {}, {}
        for model in MODELS:
            counts = [frame[f"{model}_{name}_{k}"].to_numpy(float) for k in ("tp", "fp", "fn")] + [pixels]
            point[model] = scores(*[c.sum() for c in counts])
            boot[model] = scores(*[c[draws].sum(1) for c in counts])
        for metric in METRICS:
            row = {"Class": name, "Metric": metric}
            for model in MODELS:
                low, high = interval(boot[model][metric])
                row.update({model: point[model][metric], f"{model}_CI_Lower": low, f"{model}_CI_Upper": high})
            low, high = interval(boot["YOLO"][metric] - boot["UNet"][metric])
            row.update({"Difference": row["YOLO"] - row["UNet"], "Diff_CI_Lower": low, "Diff_CI_Upper": high,
                        "CI_excludes_zero": bool(low > 0 or high < 0)})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- Table 3: agreement of areas ----------
def ccc(x, y):
    mx, my = x.mean(-1), y.mean(-1)
    cov = ((x - mx[..., None]) * (y - my[..., None])).mean(-1)
    return 2 * cov / (x.var(-1) + y.var(-1) + (mx - my) ** 2)


def icc(x, y):
    """Two-way model, absolute agreement, single measurement: ICC(A,1)."""
    n, k = x.shape[-1], 2
    subject = (x + y) / 2
    mx, my, grand = x.mean(-1), y.mean(-1), subject.mean(-1)
    msr = k * ((subject - grand[..., None]) ** 2).sum(-1) / (n - 1)
    msc = n * ((mx - grand) ** 2 + (my - grand) ** 2) / (k - 1)
    difference = (x - y) - (mx - my)[..., None]
    mse = (difference ** 2).sum(-1) / 2 / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def table3(frame, draws):
    def areas(model, second):
        area = {c: (frame[f"{model}_{c}_tp"] + frame[f"{model}_{c}_{second}"]).to_numpy(float) for c in CLASSES}
        return {"ERR": area["Root"] / area["Tooth"], "Tooth area": area["Tooth"], "Root area": area["Root"]}

    truth = areas("YOLO", "fn")
    predicted = {model: areas(model, "fp") for model in MODELS}
    rows = []
    for category, x in truth.items():
        for metric, function in (("CCC", ccc), ("ICC", icc)):
            row, boot = {"Category": category, "Metric": metric}, {}
            for model in MODELS:
                y = predicted[model][category]
                boot[model] = function(x[draws], y[draws])
                low, high = interval(boot[model])
                row.update({model: float(function(x, y)), f"{model}_CI_Lower": low, f"{model}_CI_Upper": high})
            low, high = interval(boot["YOLO"] - boot["UNet"])
            row.update({"Difference": row["YOLO"] - row["UNet"], "Diff_CI_Lower": low, "Diff_CI_Upper": high,
                        "CI_excludes_zero": bool(low > 0 or high < 0)})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predict", action="store_true", help="run both models instead of reading the saved counts")
    parser.add_argument("--submitted", action="store_true", help="recompute Table 2 as first submitted, before the correction")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--unet-preprocess", choices=("letterbox", "squash"), default="letterbox")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.predict and args.submitted:
        parser.error("--predict and --submitted cannot be combined")
    if args.predict:
        if args.data_root is None:
            parser.error("--predict needs --data-root")
        frame = collect_counts(args.data_root, args.unet_preprocess)
        frame.to_csv(args.out / "per_image_confusion.csv", index=False)
    else:
        if args.unet_preprocess != "letterbox":
            parser.error("--unet-preprocess only has an effect with --predict")
        frame = pd.read_csv(HERE / f"per_image_confusion{'_submitted' if args.submitted else ''}.csv")
    draws = np.random.default_rng(SEED).integers(0, len(frame), size=(N_BOOT, len(frame)))
    if args.submitted:  # the submitted Table 3 used other predictions, so only Table 2 is recomputed
        tables = [("table2_metrics_submitted", table2(frame, draws))]
    else:
        tables = [("table2_metrics", table2(frame, draws)), ("table3_agreement", table3(frame, draws))]
    for name, table in tables:
        table.to_csv(args.out / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
