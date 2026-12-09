"""Evaluate the random-subset baseline for COCO retrieval."""

import argparse
import json
import os
from datetime import datetime
from typing import Dict

import numpy as np

from evaluate_coco_retrieval_top_directions import (
    retrieval_metrics_from_features,
    retrieval_metrics_query_in_full,
)
from koda.cli import parse_device


def evaluate_one_feature_file_random(
    feature_npz_path: str,
    num_random_samples: int,
    rng: np.random.Generator,
    device: str,
    batch_size: int,
    normalize: bool,
) -> Dict:
    data = np.load(feature_npz_path)
    img = data["img_features"]
    txt = data["text_features"]
    idx = data["indices"]

    n = img.shape[0]
    if n == 0:
        raise ValueError(f"No embeddings found in {feature_npz_path}")

    k = min(num_random_samples, n)
    random_rows = np.sort(rng.choice(n, size=k, replace=False).astype(np.int64))

    full_metrics = retrieval_metrics_from_features(
        img_feats=img,
        txt_feats=txt,
        device=device,
        batch_size=batch_size,
        normalize=normalize,
    )

    random_subset_metrics_in_full = retrieval_metrics_query_in_full(
        query_img_feats=img[random_rows],
        query_txt_feats=txt[random_rows],
        full_img_feats=img,
        full_txt_feats=txt,
        gt_full_indices=random_rows,
        device=device,
        batch_size=batch_size,
        normalize=normalize,
    )

    return {
        "feature_npz": feature_npz_path,
        "num_full_samples": int(n),
        "num_random_subset_samples": int(k),
        "random_rows_preview": random_rows[:50].tolist(),
        "random_coco_ids_preview": idx[random_rows][:50].tolist(),
        "full_metrics": full_metrics,
        "random_subset_metrics_in_full": random_subset_metrics_in_full,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate image-to-text and text-to-image retrieval for random queries against the full gallery."
    )
    parser.add_argument(
        "--feature_npz",
        type=str,
        nargs="+",
        required=True,
        help="Paths to coco_features.npz files for one or more models",
    )
    parser.add_argument(
        "--num_random_samples",
        type=int,
        default=100,
        help="Number of randomly sampled queries (default: 100)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--batch_size", type=int, default=256, help="Number of queries per retrieval batch")
    parser.add_argument("--device", default="cuda", help="PyTorch device (default: cuda)")
    parser.add_argument("--no_normalize", action="store_true", help="Disable L2 normalization")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: a timestamped subdirectory of the working directory)",
    )
    args = parser.parse_args()

    if args.num_random_samples <= 0:
        raise ValueError("--num_random_samples must be positive.")
    device = parse_device(parser, args.device)
    print(f"Evaluating the random baseline with PyTorch on {device}.")

    rng = np.random.default_rng(args.seed)

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(
            os.getcwd(),
            f"retrieval_eval_random_baseline_{args.num_random_samples}_{timestamp}",
        )
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    report = {
        "feature_npz_list": args.feature_npz,
        "selection": {
            "type": "random",
            "num_random_samples": args.num_random_samples,
            "seed": args.seed,
        },
        "results_per_feature": [],
    }

    for fp in args.feature_npz:
        one = evaluate_one_feature_file_random(
            feature_npz_path=fp,
            num_random_samples=args.num_random_samples,
            rng=rng,
            device=str(device),
            batch_size=args.batch_size,
            normalize=not args.no_normalize,
        )
        report["results_per_feature"].append(one)

    report_path = os.path.join(output_dir, "retrieval_report_random_baseline.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Done. Random-baseline retrieval evaluation finished.")
    print(f"Saved report to: {report_path}")
    print("=" * 80)

    for item in report["results_per_feature"]:
        print(f"\n[Feature] {item['feature_npz']}")
        fm = item["full_metrics"]
        rm = item["random_subset_metrics_in_full"]
        print(
            f"  Full  ({item['num_full_samples']}): "
            f"I2T R@1/5/10={fm['image_to_text_R@1']:.4f}/{fm['image_to_text_R@5']:.4f}/{fm['image_to_text_R@10']:.4f}, "
            f"T2I R@1/5/10={fm['text_to_image_R@1']:.4f}/{fm['text_to_image_R@5']:.4f}/{fm['text_to_image_R@10']:.4f}"
        )
        print(
            f"  RandomSubset-in-full({item['num_random_subset_samples']} queries): "
            f"I2T R@1/5/10={rm['image_to_text_R@1']:.4f}/{rm['image_to_text_R@5']:.4f}/{rm['image_to_text_R@10']:.4f}, "
            f"T2I R@1/5/10={rm['text_to_image_R@1']:.4f}/{rm['text_to_image_R@5']:.4f}/{rm['text_to_image_R@10']:.4f}"
        )


if __name__ == "__main__":
    main()
