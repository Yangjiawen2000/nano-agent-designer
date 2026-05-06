# nano-agent-designer

AI nano-drug design research scaffold using PyTorch, PyTorch Geometric, RDKit,
Gymnasium, Stable-Baselines3, and wandb.

## Environment

Recommended on macOS ARM:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If RDKit wheel resolution fails in your local Python version, use Python 3.10 or
3.11. Those versions currently have the smoothest package coverage on Apple
Silicon.

## Layout

```text
app/
  data/      Data loading and preprocessing
  models/    PyTorch and PyTorch Geometric models
  rl/        Gymnasium environments and RL utilities
  train/     Training entry points
configs/     Experiment configuration
notebooks/   Research notebooks
scripts/     Utility scripts
tests/       Smoke tests
```

## Quick Checks

```bash
python -m app.train.train_gnn
pytest
```

