"""MPHBNN training and flow stress evaluation with StressBench."""

__version__ = "1.0.0"

# Default settings shared by the lightweight CLI and the PyTorch API.

BAYES_SEED = 711
FAN_IN_DIVISOR = 8.0 / 7.0
EVIDENCE_LR = 0.05
