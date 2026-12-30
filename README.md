# Exposed root quantification: code and masks

Code and ground-truth masks for "Deep learning-based quantification of root exposure in lower anterior teeth using intraoral camera images".

## What is included

- `masks/tooth`, `masks/root`: binary masks for all 266 images. Files with the same name belong to the same image.
- `Root_seg_yolo_best.ipynb`, `Root_seq_UnetPP_best.ipynb`: training and evaluation notebooks.
- `Yolo_app_final.py`, `smp_unetpp_prediction.py`: inference scripts.
- `Statisic_compare_Yolo_Unet/reanalysis`: Table 2 and Table 3, with the per-image pixel counts they are computed from.

Clinical images, participant data and trained weights are not included, to protect participant privacy. The notebooks and inference scripts need them and cannot be run from this repository alone.

## Reproduce Table 2 and Table 3

Needs only Python, numpy and pandas:

```
cd Statisic_compare_Yolo_Unet/reanalysis
python rerun_table2_table3.py               # corrected Table 2 and Table 3
python rerun_table2_table3.py --submitted   # Table 2 before the correction
```

mAP50 is not recomputed by this script.

The 40 test images are the ones listed in `per_image_confusion.csv`; the other 226 masks are the training/validation set.

## Corrections (30 December 2026)

- U-Net++ inference now keeps the aspect ratio and pads to 768 x 768, as in training. The earlier code stretched the image, which lowered the U-Net++ results.
- The YOLO notebook now reads the training folder. The earlier version pointed to the test folder.
- Inference scripts now stop if the trained weights cannot be loaded or a prediction fails. They no longer substitute another model or a simulated mask.
- The ICC error term was corrected, and ICC confidence intervals are now bootstrapped.
- The mAP50 bootstrap in the YOLO notebook now counts an image drawn twice as two images.
- Errors that stopped the notebooks from running were fixed. Training settings were not changed.

`Ratio_compare/ratio_analysis.py` and `test_statistical_analysis.py` are earlier analyses, replaced by `reanalysis`.
