import argparse
import os
from pathlib import Path

from koda.cli import parse_device


COCO_MODELS = {
    "openclip": ("save_coco_features_openclip", "ViT-B-16"),
    "clip": ("save_coco_features_clip", "ViT-B/32"),
    "siglip": ("save_coco_features_siglip", "google/siglip-base-patch16-256-i18n"),
    "siglip2": ("save_coco_features_siglip2", "google/siglip2-base-patch16-256"),
    "blip": ("save_coco_features_blip", "Salesforce/blip-itm-base-coco"),
    "dinov2": ("save_coco_features_dinov2", "facebook/dinov2-base"),
}
IMAGE_MODELS = {
    "openclip": ("save_image_features_openclip", "ViT-B-16"),
    "dinov2": ("save_image_features_dinov2", "facebook/dinov2-base"),
}


def main():
    parser = argparse.ArgumentParser(description="Extract image or COCO image-caption embeddings.")
    parser.add_argument("--model", required=True, choices=COCO_MODELS)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--annotations", type=Path, help="COCO captions JSON. Omit for an image directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("features"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda", help="PyTorch device (default: cuda)")
    args = parser.parse_args()
    if not args.image_dir.is_dir():
        parser.error(f"Image directory does not exist: {args.image_dir}")
    if args.annotations is not None and not args.annotations.is_file():
        parser.error(f"Caption file does not exist: {args.annotations}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    models = COCO_MODELS if args.annotations else IMAGE_MODELS
    if args.model not in models:
        parser.error("Use --annotations for this model.")
    device = parse_device(parser, args.device)
    print(f"Extracting {args.model} features with PyTorch on {device}.")

    # These extractors use PyTorch even in environments that also have TensorFlow.
    os.environ.setdefault("USE_TF", "0")
    from koda import extractors

    extractor_name, model_name = models[args.model]
    options = dict(
        image_dir=str(args.image_dir),
        model_name=model_name,
        batch_size=args.batch_size,
        save_dir=str(args.output_dir),
        device=str(device),
    )
    if args.annotations:
        options["annotation_file"] = str(args.annotations)
    else:
        options["image_ext"] = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
    getattr(extractors, extractor_name)(**options)


if __name__ == "__main__":
    main()
