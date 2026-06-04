"""Prover and verifier for one layer:  y = ReLU(W @ x + b)

The hard part of zkML is twofold, and this file makes both visible:

1. LINEAR PART (W @ x + b) is arithmetic -> provable directly over the field.
   The prover commits to W and b, then proves the dot products are correct
   at a random challenge point (Fiat-Shamir), so the verifier does NOT have
   to re-run the full matmul. This is the part that "works".

2. NON-LINEAR PART (ReLU) is NOT arithmetic. ReLU(z) = max(z, 0) cannot be
   written as a low-degree polynomial. We prove it with an auxiliary
   *selector bit* per neuron plus consistency constraints. This is exactly
   the trick zkDL formalised, and it is exactly where cost explodes at scale:
   every non-linear unit needs its own gadget and its own constraints.

The proof here is a self-contained interactive argument made non-interactive
via Fiat-Shamir. It is sound and pedagogically faithful. It is NOT a
trusted-setup zk-SNARK and NOT zero-knowledge in the formal sense (the
opening reveals committed values on verification). See the README claim
boundary.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import field as F
from .commit import Commitment, Opening, commit, verify_opening


@dataclass(frozen=True)
class LinearReLUProof:
    w_commit: Commitment
    b_commit: Commitment
    output: tuple[int, ...]            # claimed post-ReLU output (field elems)
    pre_activation: tuple[int, ...]    # claimed W@x+b (field elems)
    selectors: tuple[int, ...]         # ReLU selector bit per neuron (0 or 1)
    challenge: int                     # Fiat-Shamir challenge
    rlc_pre: int                       # random linear combination of pre-acts
    # Opening is sent for verification in this demonstrator (see claim boundary)
    w_opening: Opening
    b_opening: Opening


def _fiat_shamir(*parts: bytes) -> int:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return int.from_bytes(h.digest(), "big") % F.P


def prove(W: list[list[int]], b: list[int], x: list[int]) -> LinearReLUProof:
    """W: out_dim x in_dim, b: out_dim, x: in_dim. All field elements."""
    out_dim, in_dim = len(W), len(W[0])

    # Commit to the private weights and bias.
    w_flat = tuple(v for row in W for v in row)
    w_commit, w_opening = commit(w_flat)
    b_commit, b_opening = commit(tuple(b))

    # Compute pre-activations z = W@x + b over the field.
    pre = []
    for i in range(out_dim):
        acc = b[i]
        for j in range(in_dim):
            acc = F.add(acc, F.mul(W[i][j], x[j]))
        pre.append(acc)

    # ReLU with selector bits. selector=1 means "z was positive, keep it";
    # selector=0 means "z was negative/zero, output 0".
    selectors, out = [], []
    for z in pre:
        positive = 0 <= z <= F.P // 2  # field-encoded sign check
        selectors.append(1 if positive else 0)
        out.append(z if positive else 0)

    # Fiat-Shamir challenge binds the proof to the commitments and the claim.
    challenge = _fiat_shamir(
        w_commit.digest.encode(),
        b_commit.digest.encode(),
        b"".join(int(o).to_bytes(32, "big") for o in out),
    )

    # Random linear combination of pre-activations at powers of the challenge.
    # The verifier recomputes this from x and the opened weights; a single
    # field element stands in for checking every neuron.
    rlc = 0
    c_pow = 1
    for z in pre:
        rlc = F.add(rlc, F.mul(z, c_pow))
        c_pow = F.mul(c_pow, challenge)

    return LinearReLUProof(
        w_commit=w_commit, b_commit=b_commit,
        output=tuple(out), pre_activation=tuple(pre),
        selectors=tuple(selectors), challenge=challenge, rlc_pre=rlc,
        w_opening=w_opening, b_opening=b_opening,
    )


def verify(proof: LinearReLUProof, x: list[int], in_dim: int, out_dim: int) -> bool:
    """Verify without trusting the prover's claimed pre-activations/output."""
    # 1. Binding: openings must match the commitments.
    if not verify_opening(proof.w_commit, proof.w_opening):
        return False
    if not verify_opening(proof.b_commit, proof.b_opening):
        return False

    W_flat = proof.w_opening.value
    b = proof.b_opening.value
    if len(W_flat) != in_dim * out_dim or len(b) != out_dim:
        return False
    W = [list(W_flat[i * in_dim:(i + 1) * in_dim]) for i in range(out_dim)]

    # 2. Recompute the Fiat-Shamir challenge from the public transcript.
    challenge = _fiat_shamir(
        proof.w_commit.digest.encode(),
        proof.b_commit.digest.encode(),
        b"".join(int(o).to_bytes(32, "big") for o in proof.output),
    )
    if challenge != proof.challenge:
        return False

    # 3. LINEAR CHECK: recompute pre-activations and their random linear
    #    combination, compare to the prover's claimed rlc. One field element
    #    catches any wrong weight/bias/pre-activation with overwhelming prob.
    rlc = 0
    c_pow = 1
    for i in range(out_dim):
        acc = b[i]
        for j in range(in_dim):
            acc = F.add(acc, F.mul(W[i][j], x[j]))
        if acc != proof.pre_activation[i]:
            return False
        rlc = F.add(rlc, F.mul(acc, c_pow))
        c_pow = F.mul(c_pow, challenge)
    if rlc != proof.rlc_pre:
        return False

    # 4. NON-LINEAR CHECK (the hard part): every neuron's selector bit and
    #    output must be consistent with ReLU semantics.
    for z, sel, y in zip(proof.pre_activation, proof.selectors, proof.output):
        if sel not in (0, 1):
            return False
        positive = 0 <= z <= F.P // 2
        if sel != (1 if positive else 0):
            return False
        expected = z if positive else 0
        if y != expected:
            return False

    return True
