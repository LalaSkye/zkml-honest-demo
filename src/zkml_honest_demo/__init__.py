"""zkml-honest-demo: a small, honest demonstrator of proof-of-inference.

Proves  y = ReLU(W @ x + b)  was computed correctly with the weights W kept
committed (hidden) — the mechanism behind zero-knowledge machine learning.

This demonstrates the exact place the hard problem lives: the non-arithmetic
ReLU needs a per-neuron gadget, and prover cost grows with model size. It is
a SMALL-NET demonstrator, NOT a solution to frontier-scale zkML. See README.
"""

from . import field
from .commit import commit, verify_opening, Commitment, Opening
from .prover import prove, verify, LinearReLUProof

__all__ = [
    "field", "commit", "verify_opening", "Commitment", "Opening",
    "prove", "verify", "LinearReLUProof",
]
__version__ = "0.1.0"
