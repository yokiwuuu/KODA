import argparse
from pathlib import Path

import numpy as np
import torch

from koda import gaussian_rff, topm_with_k2_constraint_bisect_lambda
from koda.cli import parse_device


def load_embeddings(path, joint, device, dtype):
    with np.load(path, allow_pickle=False) as archive:
        image = torch.as_tensor(archive["img_features"], device=device, dtype=dtype)
        text = None
        if joint:
            text = torch.as_tensor(archive["text_features"], device=device, dtype=dtype)
        id_field = "indices" if "indices" in archive else "file_paths"
        ids = archive[id_field]
    if image.ndim != 2 or ids.shape != (image.shape[0],):
        raise ValueError(f"{path} must have one sample ID for each embedding row.")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{path} contains duplicate sample IDs.")
    if not torch.isfinite(image).all() or (text is not None and not torch.isfinite(text).all()):
        raise ValueError(f"{path} contains non-finite embeddings.")
    return image, text, ids, id_field


def demo_embeddings(device, dtype):
    rng = np.random.default_rng(42)
    target = rng.normal(size=(120, 8))
    reference = rng.normal(size=(120, 8))
    target[:24] = rng.normal(loc=2.5, scale=0.15, size=(24, 8))
    return (
        torch.as_tensor(target, device=device, dtype=dtype),
        torch.as_tensor(reference, device=device, dtype=dtype),
        np.arange(len(target)),
    )


def main():
    parser = argparse.ArgumentParser(description="Compare two aligned embeddings using KODA.")
    parser.add_argument("--target", type=Path, help="Embeddings in which to find coherent slices")
    parser.add_argument("--reference", type=Path, help="Embeddings used for the coherence constraint")
    parser.add_argument("--joint", action="store_true", help="Use paired image and text embeddings")
    parser.add_argument("--demo", action="store_true", help="Run a synthetic image-only example")
    parser.add_argument("--sigma-target", type=float, default=3.0)
    parser.add_argument("--sigma-reference", type=float, default=3.0)
    parser.add_argument("--mu-q", type=float, default=0.5, help="Quantile of the reference covariance spectrum")
    parser.add_argument("--rff", type=int, default=64, help="Number of frequencies per model")
    parser.add_argument("--directions", type=int, default=3)
    parser.add_argument("--device", help="PyTorch device (default: cuda, or cpu for --demo)")
    parser.add_argument(
        "--dtype", choices=("float32", "float64"),
        help="Floating-point precision (default: float32 on CUDA, float64 on CPU)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/eigen_results.npz"))
    args = parser.parse_args()
    if args.demo and (args.target or args.reference or args.joint):
        parser.error("--demo uses synthetic image-only embeddings.")
    if not args.demo and not (args.target and args.reference):
        parser.error("Provide --target and --reference, or use --demo.")
    if not 0 <= args.mu_q <= 1:
        parser.error("--mu-q must lie in [0, 1].")

    device = parse_device(parser, args.device or ("cpu" if args.demo else "cuda"))
    precision = args.dtype or ("float32" if device.type == "cuda" else "float64")
    dtype = getattr(torch, precision)
    print(f"Running PyTorch KODA on {device} ({precision}).")
    if args.demo:
        target, reference, ids = demo_embeddings(device, dtype)
        target_text = reference_text = None
        id_field = "indices"
    else:
        target, target_text, ids, id_field = load_embeddings(args.target, args.joint, device, dtype)
        reference, reference_text, reference_ids, reference_id_field = load_embeddings(
            args.reference, args.joint, device, dtype
        )
        if id_field != reference_id_field or not np.array_equal(ids, reference_ids):
            parser.error("The target and reference must contain the same sample IDs in the same order.")
    if not 1 <= args.directions < len(ids):
        parser.error("--directions must be positive and smaller than the number of samples.")

    phi_target = gaussian_rff(target, args.rff, args.sigma_target, text=target_text, seed=args.seed)
    phi_reference = gaussian_rff(
        reference, args.rff, args.sigma_reference, text=reference_text, seed=args.seed
    )
    reference_covariance = (phi_reference.T @ phi_reference) / len(ids)
    spectrum = torch.linalg.eigvalsh(reference_covariance).clamp_min(0)
    threshold = torch.quantile(spectrum, args.mu_q).item()
    directions, lambdas, coherence, eigenvalues = topm_with_k2_constraint_bisect_lambda(
        phi_target, phi_reference, mu_k2=threshold, m=args.directions
    )
    if not torch.isfinite(directions).all() or (directions.norm(dim=0) < 0.99).any():
        raise RuntimeError("The eigensolver did not produce unit directions. Try fewer directions.")
    target_energy = (phi_target.T @ directions).square().sum(dim=0) / len(ids)
    reference_energy = (phi_reference.T @ directions).square().sum(dim=0) / len(ids)
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **{id_field: ids},
        transformed_vecs=directions.cpu().numpy(),
        eigenvalues=eigenvalues.cpu().numpy(),
        lambdas=lambdas.cpu().numpy(),
        constraint_values=coherence.cpu().numpy(),
        constraint_threshold=threshold,
        target_energy=target_energy.cpu().numpy(),
        reference_energy=reference_energy.cpu().numpy(),
        mu_q=args.mu_q,
        rff_frequencies=args.rff,
        sigma_target=args.sigma_target,
        sigma_reference=args.sigma_reference,
        seed=args.seed,
    )
    print(f"Saved {args.directions} directions over {len(ids)} samples to {args.output}")


if __name__ == "__main__":
    main()
