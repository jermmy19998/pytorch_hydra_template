"""Refresh the training reference in both READMEs from Hydra's help template."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    template = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))["groups"][
        "help"
    ]["train"]["template"]
    sections = [part.split("]\n", 1)[1].rstrip() for part in template.split("\n[")[1:]]
    for filename in ("README.md", "README.zh-CN.md"):
        path = ROOT / filename
        text = path.read_text(encoding="utf-8")
        blocks = list(
            re.finditer(r"<summary>[^\n]+</summary>\n\n```text\n(.*?)\n```", text, re.DOTALL)
        )
        for block, section in reversed(list(zip(blocks, sections, strict=True))):
            text = text[: block.start(1)] + section + text[block.end(1) :]
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
