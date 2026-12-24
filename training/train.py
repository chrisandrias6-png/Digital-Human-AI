"""Training-loop entry point placeholder.

Training is intentionally not launched automatically: the project has no
included dataset, and model quality must not be implied without evaluation.
"""

from training.loss import next_token_loss
from training.optimizer import make_optimizer

__all__ = ["make_optimizer", "next_token_loss"]
