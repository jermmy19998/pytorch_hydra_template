"""Export a native checkpoint as weights, TorchScript or a dynamic-batch ONNX model."""

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import rootutils
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".project-root").is_file():
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from configs import CONFIG_DIR, PRESETS
from source.engine.checkpoint import load_weights
from source.utils.runtime import build_model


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


def model_config(path):
    """External files may select only model factories declared by the local project."""
    config = OmegaConf.load(path)
    model = config.get("model", config)
    allowed = set()

    def visit(node, *, trusted=False):
        if isinstance(node, dict):
            if "_target_" in node:
                target = node["_target_"]
                if trusted:
                    allowed.add(target)
                elif target not in allowed:
                    raise ValueError(f"Unknown model target: {target}")
            for item in node.values():
                visit(item, trusted=trusted)
        elif isinstance(node, list):
            for item in node:
                visit(item, trusted=trusted)

    visit(PRESETS["groups"]["model"], trusted=True)
    resolved = OmegaConf.to_container(model, resolve=True)
    visit(resolved)
    return OmegaConf.create(resolved)


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="export")
def main(cfg):
    target = model_config(cfg.config) if cfg.config else cfg.model
    model = build_model(target, restore=True)
    export_model(model, cfg.checkpoint, cfg.output, cfg.shape)
    print(f"Exported {Path(cfg.output).resolve()}")


if __name__ == "__main__":
    main()
