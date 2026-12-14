"""Export a native checkpoint as weights, TorchScript or a dynamic-batch ONNX model."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import rootutils
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from hydra.utils import call as initialize

from source.engine.checkpoint import load_weights


def export_onnx(model, path, shape):
    """Validate structure and compare logits at two batch sizes before publishing."""
    try:
        import onnx
        import onnxruntime as ort
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise ImportError('Install ONNX support: python -m pip install -e ".[onnx]"') from exc
    example = torch.randn(2, *shape)
    torch.onnx.export(
        model,
        (example,),
        path,
        dynamo=True,
        opset_version=18,
        external_data=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
    )
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for x in (example, example[:1]):
            (actual,) = session.run(None, {"input": x.numpy()})
            torch.testing.assert_close(torch.from_numpy(actual), model(x), rtol=1e-4, atol=1e-5)


def export_model(model, checkpoint, output, shape=(1, 28, 28)):
    output = Path(output)
    if output.exists() or output.resolve() == Path(checkpoint).resolve():
        raise FileExistsError(f"Refusing to overwrite {output}")
    model.cpu().eval()
    load_weights(model, checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        match output.suffix.lower():
            case ".pt" | ".pth":
                torch.save(model.state_dict(), path)
            case ".torchscript":
                torch.jit.script(model).save(str(path))
            case ".onnx":
                export_onnx(model, path, shape)
            case _:
                raise ValueError("Expected .pt, .pth, .torchscript or .onnx")
        path.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Native checkpoint or state dict")
    parser.add_argument("output", type=Path, help="New .pt, .pth, .torchscript or .onnx file")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Trusted model YAML or snapshot resolved.yaml",
    )
    parser.add_argument(
        "--shape",
        nargs="+",
        type=int,
        default=[1, 28, 28],
        help="ONNX input dimensions without batch",
    )
    args = parser.parse_args()
    from source.config import PRESETS

    cfg = (
        OmegaConf.load(args.config)
        if args.config
        else OmegaConf.create(PRESETS["groups"]["model"]["mnist"])
    )
    model = initialize(cfg.get("model", cfg))
    export_model(model, args.checkpoint, args.output, args.shape)
    print(f"Exported {args.output.resolve()}")


if __name__ == "__main__":
    main()
