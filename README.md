# KODA

Code for **KODA: Contrastive Representation Comparison and Alignment for Vision-Language Foundation Models** (ICML 2026). KODA finds sample groups that are coherent in a target representation and weakly grouped in a reference representation. [Paper](https://proceedings.mlr.press/v306/wu26y.html)

This repository contains the constrained eigensolver, Gaussian random Fourier features for image and image-text embeddings, feature extraction, and COCO retrieval evaluation.

## Quick start

With Python 3.11 or 3.12, install the core dependencies and run the synthetic example on CPU.

```bash
python -m pip install -r requirements.txt
python run_koda.py --demo
```

The demo writes `results/eigen_results.npz` and runs without data or model weights. The experiment commands below use CUDA-enabled PyTorch on an NVIDIA GPU by default. Use `--device cuda:1` to select another visible GPU or `--device cpu` to run explicitly on CPU.

## Compare saved embeddings

Pass one NPZ file per model. Each file needs a floating-point `img_features` array with one row per sample and a one-dimensional `indices` array of sample IDs or `file_paths` array of image paths. Sample IDs must be unique and appear in the same order in both files. Use `--joint` when each file also contains the matching `text_features` array.

```bash
python run_koda.py \
  --target features/target.npz --reference features/reference.npz \
  --sigma-target 3.5 --sigma-reference 5.0 --mu-q 0.5 \
  --rff 128 --directions 5 --output results/eigen_results.npz
```

Each column of `transformed_vecs` is a discrepancy direction in the input sample order. The output also records the fitted Lagrange multipliers, constraint threshold and values, and the energy of each direction under both kernels. The constraint uses the reference RFF covariance `Phi.T @ Phi / n`. Swapping the two model files reverses which representation supplies the constraint.

`--rff` sets the number of frequencies per model and yields twice as many feature columns. PyTorch computes the random features, covariance, and dense eigensolve on the selected device. CUDA runs use float32 by default. Pass `--dtype float64` for double precision. The scripts use the provided bandwidths for the image and text components of each model's product kernel.

## Extract features

Install the additional dependencies if you need to run an encoder.

```bash
python -m pip install -r requirements-models.txt
```

For an image collection, pass the same image directory to both extractors.

```bash
python extract_features.py --model dinov2 --image-dir data/afhq/train --output-dir features/afhq
python extract_features.py --model openclip --image-dir data/afhq/train --output-dir features/afhq
python run_koda.py \
  --target features/afhq/facebook-dinov2-base/image_features.npz \
  --reference features/afhq/ViT-B-16_laion2b_s34b_b88k/image_features.npz \
  --sigma-target 20 --sigma-reference 3.5 --mu-q 0.5 \
  --output results/afhq.npz
```

For COCO, use the same split and captions JSON for both models. Supported joint encoders are CLIP, OpenCLIP, BLIP, SigLIP, and SigLIP2. DINOv2 supplies image features for image-only comparisons. The joint extractor uses one caption per image.

```bash
python extract_features.py --model siglip --image-dir data/coco/val2017 \
  --annotations data/coco/annotations/captions_val2017.json --output-dir features/coco
python extract_features.py --model clip --image-dir data/coco/val2017 \
  --annotations data/coco/annotations/captions_val2017.json --output-dir features/coco
python run_koda.py --joint \
  --target features/coco/google-siglip-base-patch16-256-i18n/coco_features.npz \
  --reference features/coco/clip_ViT-B-32/coco_features.npz \
  --sigma-target 9.5 --sigma-reference 5 --mu-q 0.5 \
  --output results/coco.npz
```

## COCO retrieval

Evaluate image-to-text and text-to-image recall for the full split and for queries selected by KODA. Both sets of queries use the full split as the retrieval gallery.

```bash
python evaluate_coco_retrieval_top_directions.py \
  --eigen_results results/coco.npz \
  --feature_npz features/coco/google-siglip-base-patch16-256-i18n/coco_features.npz \
                features/coco/clip_ViT-B-32/coco_features.npz \
  --top_k_dirs 1 --top_n_per_dir 100 --output_dir results/retrieval
```

Use `evaluate_coco_retrieval_random_baseline.py` with the same feature files and `--num_random_samples` for the random-subset comparison.

## Citation

```bibtex
@inproceedings{pmlr-v306-wu26y,
  title     = {{KODA}: Contrastive Representation Comparison and Alignment for Vision-Language Foundation Models},
  author    = {Wu, Youqi and Jalali, Mohammad and Farnia, Farzan},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026},
  volume    = {306},
  pages     = {136064--136097},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/wu26y.html}
}
```
