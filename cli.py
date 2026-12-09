import torch


def parse_device(parser, value):
    """Validate an explicit PyTorch device before starting an experiment."""
    try:
        device = torch.device(value)
    except (RuntimeError, ValueError) as error:
        parser.error(f"Invalid --device {value!r}: {error}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error(
                "CUDA is unavailable. Run on a GPU node with a CUDA-enabled PyTorch build "
                "or explicitly pass --device cpu."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            parser.error(f"CUDA device {device} is not visible to PyTorch.")
    return device
