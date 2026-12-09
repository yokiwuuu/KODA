"""Evaluate full-split and KODA-selected COCO retrieval."""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch

from koda.cli import parse_device


def normalize_features(feats: torch.Tensor) -> torch.Tensor:
    return feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def _compute_ranks_chunked(
    query_feats: torch.Tensor,
    db_feats: torch.Tensor,
    gt_indices: torch.Tensor,
    batch_size: int = 256,
) -> torch.Tensor:
    """
    Compute zero-based ranks in batches to avoid a full similarity matrix.
    A rank counts gallery items that score strictly higher than the ground-truth match.
    """
    n = query_feats.shape[0]
    ranks: List[torch.Tensor] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        q = query_feats[start:end]  # (b, d)
        sims = q @ db_feats.T  # (b, n_db)
        gt = gt_indices[start:end]

        gt_scores = sims.gather(1, gt[:, None]).squeeze(1)  # (b,)
        batch_ranks = (sims > gt_scores[:, None]).sum(dim=1)
        ranks.append(batch_ranks)

    return torch.cat(ranks, dim=0)


def _rank_metrics(prefix: str, ranks: torch.Tensor) -> Dict[str, float]:
    ranks = ranks.to(torch.float64)
    cutoffs = ranks.new_tensor([1, 5, 10])
    recalls = (ranks[:, None] < cutoffs).to(ranks.dtype).mean(dim=0)
    values = torch.cat((
        (ranks.mean() + 1).view(1),
        (torch.quantile(ranks, 0.5).floor() + 1).view(1),
        recalls,
    )).tolist()
    names = ("mean_rank", "median_rank", "R@1", "R@5", "R@10")
    return {f"{prefix}_{name}": value for name, value in zip(names, values)}


def retrieval_metrics_from_features(
    img_feats: np.ndarray,
    txt_feats: np.ndarray,
    device: str = "cuda",
    batch_size: int = 256,
    normalize: bool = True,
) -> Dict[str, float]:
    """
    Compute bidirectional retrieval metrics for aligned image and caption embeddings.
    """
    if img_feats.shape[0] != txt_feats.shape[0]:
        raise ValueError("Image and caption embeddings must have the same number of rows.")

    if img_feats.shape[0] == 0:
        raise ValueError("Input embeddings are empty.")

    dev = torch.device(device)

    img = torch.as_tensor(img_feats, device=dev, dtype=torch.float32)
    txt = torch.as_tensor(txt_feats, device=dev, dtype=torch.float32)

    if normalize:
        img = normalize_features(img)
        txt = normalize_features(txt)

    n = img.shape[0]
    gt = torch.arange(n, device=dev, dtype=torch.long)

    # image -> text
    i2t_ranks = _compute_ranks_chunked(
        query_feats=img,
        db_feats=txt,
        gt_indices=gt,
        batch_size=batch_size,
    )
    # text -> image
    t2i_ranks = _compute_ranks_chunked(
        query_feats=txt,
        db_feats=img,
        gt_indices=gt,
        batch_size=batch_size,
    )

    metrics: Dict[str, float] = {}
    metrics.update(_rank_metrics("image_to_text", i2t_ranks))
    metrics.update(_rank_metrics("text_to_image", t2i_ranks))
    metrics["num_samples"] = float(n)
    return metrics


def retrieval_metrics_query_in_full(
    query_img_feats: np.ndarray,
    query_txt_feats: np.ndarray,
    full_img_feats: np.ndarray,
    full_txt_feats: np.ndarray,
    gt_full_indices: np.ndarray,
    device: str = "cuda",
    batch_size: int = 256,
    normalize: bool = True,
) -> Dict[str, float]:
    """
    Evaluate subset queries against the full gallery in both directions.
    Each entry in gt_full_indices identifies the matching gallery row for a query.
    """
    if query_img_feats.shape[0] != query_txt_feats.shape[0]:
        raise ValueError("Query image and caption embeddings must have the same number of rows.")
    if full_img_feats.shape[0] != full_txt_feats.shape[0]:
        raise ValueError("Gallery image and caption embeddings must have the same number of rows.")
    if query_img_feats.shape[0] != gt_full_indices.shape[0]:
        raise ValueError("Provide one ground-truth gallery index per query.")
    if query_img_feats.shape[0] == 0:
        raise ValueError("Query embeddings are empty.")
    if full_img_feats.shape[0] == 0:
        raise ValueError("Gallery embeddings are empty.")

    n_full = full_img_feats.shape[0]
    if np.any(gt_full_indices < 0) or np.any(gt_full_indices >= n_full):
        raise ValueError("A ground-truth index is outside the gallery.")

    dev = torch.device(device)

    q_img = torch.as_tensor(query_img_feats, device=dev, dtype=torch.float32)
    q_txt = torch.as_tensor(query_txt_feats, device=dev, dtype=torch.float32)
    d_img = torch.as_tensor(full_img_feats, device=dev, dtype=torch.float32)
    d_txt = torch.as_tensor(full_txt_feats, device=dev, dtype=torch.float32)
    gt = torch.as_tensor(gt_full_indices, device=dev, dtype=torch.long)

    if normalize:
        q_img = normalize_features(q_img)
        q_txt = normalize_features(q_txt)
        d_img = normalize_features(d_img)
        d_txt = normalize_features(d_txt)

    i2t_ranks = _compute_ranks_chunked(
        query_feats=q_img,
        db_feats=d_txt,
        gt_indices=gt,
        batch_size=batch_size,
    )
    t2i_ranks = _compute_ranks_chunked(
        query_feats=q_txt,
        db_feats=d_img,
        gt_indices=gt,
        batch_size=batch_size,
    )

    metrics: Dict[str, float] = {}
    metrics.update(_rank_metrics("image_to_text", i2t_ranks))
    metrics.update(_rank_metrics("text_to_image", t2i_ranks))
    metrics["num_queries"] = float(query_img_feats.shape[0])
    metrics["num_full_db"] = float(n_full)
    return metrics


def choose_top_direction_positions(
    transformed_vecs: np.ndarray,
    eigenvalues: np.ndarray,
    top_k_dirs: int = 10,
    top_n_per_dir: int = 1000,
    flip_rule: str = "energy",
) -> Dict[int, np.ndarray]:
    """
    Return row positions in transformed_vecs for the samples selected by each direction.
    """
    sorted_dirs = np.argsort(eigenvalues)[::-1][:top_k_dirs]
    out: Dict[int, np.ndarray] = {}

    for rank, vec_idx in enumerate(sorted_dirs):
        vec = transformed_vecs[:, vec_idx].copy()

        if flip_rule == "energy":
            pos_sum = np.sum(np.abs(vec[vec > 0]))
            neg_sum = np.sum(np.abs(vec[vec < 0]))
            if neg_sum > pos_sum:
                vec = -vec
        elif flip_rule == "sum":
            if vec.sum() < 0:
                vec = -vec
        else:
            raise ValueError(f"Unknown direction sign rule: {flip_rule}")

        order = np.argsort(vec)[::-1]
        out[rank] = order[: min(top_n_per_dir, len(order))]

    return out


def unique_preserve_order(arr: np.ndarray) -> np.ndarray:
    seen = set()
    out = []
    for x in arr.tolist():
        if x not in seen:
            out.append(x)
            seen.add(x)
    return np.array(out, dtype=np.int64)


def map_coco_ids_to_feature_rows(
    feature_indices: np.ndarray,
    target_coco_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map COCO image IDs to embedding rows.
    Return the matching row positions and their COCO IDs in the same order.
    """
    id_to_row = {int(cid): i for i, cid in enumerate(feature_indices.tolist())}
    rows = []
    kept = []
    for cid in target_coco_ids.tolist():
        row = id_to_row.get(int(cid))
        if row is not None:
            rows.append(row)
            kept.append(int(cid))
    return np.array(rows, dtype=np.int64), np.array(kept, dtype=np.int64)


def evaluate_one_feature_file(
    feature_npz_path: str,
    all_selected_coco_ids: np.ndarray,
    per_dir_coco_ids: Dict[int, np.ndarray],
    device: str,
    batch_size: int,
    normalize: bool,
) -> Dict:
    data = np.load(feature_npz_path)
    img = data["img_features"]
    txt = data["text_features"]
    idx = data["indices"]

    full_metrics = retrieval_metrics_from_features(
        img_feats=img,
        txt_feats=txt,
        device=device,
        batch_size=batch_size,
        normalize=normalize,
    )

    subset_rows, subset_kept_ids = map_coco_ids_to_feature_rows(
        feature_indices=idx,
        target_coco_ids=all_selected_coco_ids,
    )

    subset_metrics = retrieval_metrics_query_in_full(
        query_img_feats=img[subset_rows],
        query_txt_feats=txt[subset_rows],
        full_img_feats=img,
        full_txt_feats=txt,
        gt_full_indices=subset_rows,
        device=device,
        batch_size=batch_size,
        normalize=normalize,
    )

    per_direction_metrics = {}
    for d, coco_ids_d in per_dir_coco_ids.items():
        rows_d, kept_ids_d = map_coco_ids_to_feature_rows(idx, coco_ids_d)
        if len(rows_d) == 0:
            continue
        per_direction_metrics[str(d)] = {
            "num_samples": int(len(rows_d)),
            "metrics_in_full": retrieval_metrics_query_in_full(
                query_img_feats=img[rows_d],
                query_txt_feats=txt[rows_d],
                full_img_feats=img,
                full_txt_feats=txt,
                gt_full_indices=rows_d,
                device=device,
                batch_size=batch_size,
                normalize=normalize,
            ),
            "kept_coco_ids_preview": kept_ids_d[:20].tolist(),
        }

    return {
        "feature_npz": feature_npz_path,
        "num_full_samples": int(img.shape[0]),
        "num_subset_samples": int(len(subset_rows)),
        "subset_kept_coco_ids_preview": subset_kept_ids[:50].tolist(),
        "full_metrics": full_metrics,
        "subset_union_metrics_in_full": subset_metrics,
        "per_direction_metrics": per_direction_metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare COCO retrieval for all queries and for KODA-selected subsets."
    )
    parser.add_argument(
        "--eigen_results",
        type=str,
        required=True,
        help="Path to eigen_results.npz from the joint KODA run",
    )
    parser.add_argument(
        "--feature_npz",
        type=str,
        nargs="+",
        required=True,
        help="Paths to coco_features.npz files for one or more models",
    )
    parser.add_argument("--top_k_dirs", type=int, default=10, help="Number of top directions to evaluate")
    parser.add_argument("--top_n_per_dir", type=int, default=1000, help="Number of samples to select per direction")
    parser.add_argument(
        "--flip_rule",
        type=str,
        default="energy",
        choices=["energy", "sum"],
        help="Rule for choosing the sign of each discrepancy direction",
    )
    parser.add_argument("--batch_size", type=int, default=256, help="Number of queries per retrieval batch")
    parser.add_argument("--device", default="cuda", help="PyTorch device (default: cuda)")
    parser.add_argument("--no_normalize", action="store_true", help="Disable L2 normalization")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: a timestamped subdirectory next to eigen_results.npz)",
    )
    args = parser.parse_args()
    device = parse_device(parser, args.device)
    print(f"Evaluating COCO retrieval with PyTorch on {device}.")

    eig = np.load(args.eigen_results)
    transformed_vecs = eig["transformed_vecs"]
    eigenvalues = eig["eigenvalues"]
    # KODA stores COCO image IDs in the same order as the direction rows.
    selected_run_coco_ids = eig["indices"]

    direction_to_positions = choose_top_direction_positions(
        transformed_vecs=transformed_vecs,
        eigenvalues=eigenvalues,
        top_k_dirs=args.top_k_dirs,
        top_n_per_dir=args.top_n_per_dir,
        flip_rule=args.flip_rule,
    )

    # Convert selected row positions back to COCO image IDs.
    direction_to_coco_ids = {
        d: selected_run_coco_ids[pos_arr] for d, pos_arr in direction_to_positions.items()
    }

    union_coco_ids = unique_preserve_order(
        np.concatenate(list(direction_to_coco_ids.values()), axis=0)
    )

    if args.output_dir is None:
        base = os.path.dirname(os.path.abspath(args.eigen_results))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(base, f"retrieval_eval_topdirs_{timestamp}")
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    np.savez(
        os.path.join(output_dir, "selected_samples.npz"),
        union_coco_ids=union_coco_ids,
        **{f"direction_{d}_coco_ids": v for d, v in direction_to_coco_ids.items()},
    )

    report = {
        "eigen_results": args.eigen_results,
        "feature_npz_list": args.feature_npz,
        "selection": {
            "top_k_dirs": args.top_k_dirs,
            "top_n_per_dir": args.top_n_per_dir,
            "flip_rule": args.flip_rule,
            "num_union_samples": int(len(union_coco_ids)),
        },
        "results_per_feature": [],
    }

    for fp in args.feature_npz:
        one = evaluate_one_feature_file(
            feature_npz_path=fp,
            all_selected_coco_ids=union_coco_ids,
            per_dir_coco_ids=direction_to_coco_ids,
            device=str(device),
            batch_size=args.batch_size,
            normalize=not args.no_normalize,
        )
        report["results_per_feature"].append(one)

    report_path = os.path.join(output_dir, "retrieval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Done. Retrieval evaluation finished.")
    print(f"Saved selected ids to: {os.path.join(output_dir, 'selected_samples.npz')}")
    print(f"Saved report to      : {report_path}")
    print("=" * 80)

    for item in report["results_per_feature"]:
        print(f"\n[Feature] {item['feature_npz']}")
        fm = item["full_metrics"]
        sm = item["subset_union_metrics_in_full"]
        print(
            f"  Full  ({item['num_full_samples']}): "
            f"I2T R@1/5/10={fm['image_to_text_R@1']:.4f}/{fm['image_to_text_R@5']:.4f}/{fm['image_to_text_R@10']:.4f}, "
            f"T2I R@1/5/10={fm['text_to_image_R@1']:.4f}/{fm['text_to_image_R@5']:.4f}/{fm['text_to_image_R@10']:.4f}"
        )
        print(
            f"  Subset-in-full({item['num_subset_samples']} queries): "
            f"I2T R@1/5/10={sm['image_to_text_R@1']:.4f}/{sm['image_to_text_R@5']:.4f}/{sm['image_to_text_R@10']:.4f}, "
            f"T2I R@1/5/10={sm['text_to_image_R@1']:.4f}/{sm['text_to_image_R@5']:.4f}/{sm['text_to_image_R@10']:.4f}"
        )


if __name__ == "__main__":
    main()
