# KolektorSDD pilot data

The first real-data pilot uses the official ViCoS KolektorSDD release. The authors describe it as images of defective production items provided and annotated by Kolektor Group, captured in a controlled industrial environment. It contains 399 views: 52 visibly defective and 347 without a visible defect. Dataset license: CC BY-NC-SA 4.0; cite Tabernik et al., *Segmentation-Based Deep-Learning Approach for Surface-Defect Detection*, Journal of Intelligent Manufacturing (2019).

The project uses the authors' three non-overlapping product-group folds. Within fold 0, whole groups from the official training fold are reserved for validation; the official held-out groups are test only. Defective views from fitting groups are excluded from the normal-only training set. This avoids overlap of a product group between fit and test. The test set is small, so scores are a pilot estimate with substantial sampling uncertainty.

EfficientAD uses the permitted normal training images as its auxiliary ImageFolder for the student penalty and downloads its pretrained teacher weights when needed. This is an in-domain adaptation of EfficientAD's usual broad auxiliary image source, so label the run accordingly; it is not an exact reproduction with ImageNette. Record accelerator (this machine currently exposes CPU only), software versions, and all score definitions.

Recreate the prepared split with:

```bash
python scripts/prepare_ksdd.py
```
