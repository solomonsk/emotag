import os

for d in ["src", "serve", "tests", "results", "data", "notebooks"]:
    os.makedirs(d, exist_ok=True)

SEED = """import random
import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
"""

README = """# EmoTag
Rare-emotion recognition under domain shift: LoRA vs full fine-tuning, Reddit to app reviews.

## Research question
(written in M1)

## Success criteria
(written in M1, before running experiments)

## Hardware and versions
(fill in after M0)

## How to reproduce
(fill in at the end)
"""

files = {
    "src/__init__.py": "",
    "tests/__init__.py": "",
    "results/.gitkeep": "",
    "src/seed.py": SEED,
    ".gitignore": "data/\n.venv/\n__pycache__/\n*.pt\n*.bin\n*.safetensors\n.ipynb_checkpoints/\n",
    "requirements-train.txt": "# On Colab: torch is preinstalled, install only the extras\ntorch\ntransformers\npeft\ndatasets\naccelerate\nscikit-learn\nnumpy\npandas\nmatplotlib\npytest\n",
    "requirements-serve.txt": "# CPU build of torch for the API\ntorch\ntransformers\npeft\nfastapi\nuvicorn\n",
    "Dockerfile": "# written in M9\n",
    "README.md": README,
}
for path, content in files.items():
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
print("done")
