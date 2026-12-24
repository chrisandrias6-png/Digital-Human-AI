# Digital Human AI

An educational, from-scratch foundation for exploring language-model components with Python, PyTorch, and NumPy. The long-term goal is a fictional digital character with a consistent identity, memory, and future voice and avatar integrations.

> **Status:** early educational scaffold. This repository does not contain a trained language model and its current components do not provide intelligent or human-level conversation. No pretrained model weights are downloaded or reused. The character is fictional and must never be presented as a real person.

## Project principles

- Implement and understand components incrementally; do not mistake a randomly initialized model for a capable assistant.
- Build the tokenizer, vocabulary, embeddings, attention, and Transformer components in this repository.
- Keep experiments, data, and model artifacts separate from source code. Use only data you are permitted to use.
- Make limitations and safety boundaries explicit, including the distinction between a fictional character and a real human.
- Keep modules small, testable, and usable in Colab or a standard Python environment.

## Repository map

| Path | Purpose |
| --- | --- |
| `brain/` | Tokenization and educational neural-network/Transformer components |
| `training/` | Dataset, training, loss, optimizer, and evaluation helpers |
| `memory/` | Minimal in-process memory interfaces (not persistent storage) |
| `personality/` | Fictional identity and bounded behavior configuration |
| `config/` | Starter YAML configuration |
| `data/` | Data-use notes and ignored local datasets |
| `docs/` | Vision, architecture, roadmap, and learning resources |
| `notebooks/` | Small, runnable learning exercises |
| `tests/` | Focused tests for the initial tokenizer, embeddings, and model |
| `voice/`, `avatar/` | Future integration notes; no voice or 3D runtime is implemented |

## Quick start (local)

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
python main.py
```

`main.py` runs a tiny forward pass through a randomly initialized model to verify imports and tensor shapes. Its output is not generated language and is not evidence of training or intelligence.

## Google Colab

1. Open a notebook from `notebooks/` in Colab (upload it or open it from the public GitHub repository).
2. In a Colab cell, install the CPU-compatible project dependencies with `!pip install numpy PyYAML pytest torch`.
3. If you cloned the repository in a notebook, use `%cd /content/Digital-Human-AI`; otherwise upload the project directory and change to its path.
4. Run the notebook cells in order. For tests, run `!python -m pytest` from the repository root.

Colab may provide an accelerator, but these exercises do not require one. The project does not download pretrained weights.

## Configuration and data

Review `config/config.yaml` before using it. Keep raw and processed datasets under `data/`; dataset contents are ignored by Git. See [`data/README.md`](data/README.md) for privacy, provenance, and licensing guidance. Never commit secrets, private conversations, credentials, or model checkpoints.

## Roadmap and design

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the staged development plan and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for module boundaries. This initial setup intentionally favors small, understandable building blocks over a full training pipeline.

## License

Released under the MIT License; see [`LICENSE`](LICENSE). Dataset, voice, and avatar assets may have separate terms and are not covered by the source-code license.
