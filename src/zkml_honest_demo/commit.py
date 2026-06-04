"""A hiding, binding commitment over the field.

To prove "I ran a model" without revealing the weights, the prover first
*commits* to the weights. A commitment is hiding (reveals nothing about the
value) and binding (the prover cannot later change the committed value).

This is a hash-based commitment: Commit(value, randomness) = H(value || r).
It is hiding under the random-oracle assumption and binding under collision
resistance. It is NOT homomorphic; richer ZK systems use Pedersen/KZG
commitments that support arithmetic on commitments. See the claim boundary
in the README.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass


@dataclass(frozen=True)
class Commitment:
    digest: str

    def __eq__(self, other) -> bool:
        return isinstance(other, Commitment) and \
            hashlib.sha256(self.digest.encode()).hexdigest() == \
            hashlib.sha256(other.digest.encode()).hexdigest()


@dataclass(frozen=True)
class Opening:
    """The secret needed to open a commitment. Held by the prover."""
    value: tuple[int, ...]
    randomness: str


def commit(values: tuple[int, ...]) -> tuple[Commitment, Opening]:
    r = secrets.token_hex(16)
    return _commit_with(values, r), Opening(tuple(values), r)


def _commit_with(values: tuple[int, ...], r: str) -> Commitment:
    h = hashlib.sha256()
    for v in values:
        h.update(int(v).to_bytes(32, "big", signed=False))
    h.update(r.encode())
    return Commitment(h.hexdigest())


def verify_opening(c: Commitment, opening: Opening) -> bool:
    """Check that an opening matches a commitment (binding check)."""
    recomputed = _commit_with(opening.value, opening.randomness)
    return recomputed.digest == c.digest
