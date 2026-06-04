# zkml-honest-demo

A small, honest demonstrator of **zero-knowledge proof-of-inference**: proving
that `y = ReLU(W @ x + b)` was computed correctly while the weights `W` stay
**committed (hidden)** — and showing exactly where this stops scaling.

## The hard problem this points at

The hardest open problem at the cryptography x AI seam is **scalable
zero-knowledge proofs of frontier-scale model inference**: proving a large
model ran honestly, without revealing its weights or the input, in practical
proving time and proof size. Two structural walls keep it open:

1. **Non-arithmetic operations.** ZK proof systems work over arithmetic
   circuits. Neural-net non-linearities (ReLU, softmax, attention) are not
   low-degree polynomials, so each must be re-expressed with custom gadgets at
   high cost.
2. **Proving cost at scale.** Cost grows with model size; frontier LLMs are
   orders of magnitude out of reach of today's systems.

This repo builds the **mechanism** at small scale so the wall is visible, not
hand-waved.

## What it actually does

- Commits to private weights and bias (hiding + binding hash commitment).
- Proves the **linear part** (`W @ x + b`) via a Fiat-Shamir random linear
  combination, so the check is one field element, not a full re-run.
- Proves the **non-linear part** (`ReLU`) with a per-neuron selector bit and
  consistency constraints — the exact trick zkDL formalised, and the exact
  place cost explodes at scale.
- Rejects every tampering: wrong output, lied-about ReLU, altered
  pre-activation, swapped weights, wrong input.

## Usage

```python
from zkml_honest_demo import field as F, prove, verify

W = [[F.encode(1.0), F.encode(-2.0)], [F.encode(-1.0), F.encode(0.5)]]
b = [F.encode(0.25), F.encode(0.0)]
x = [F.encode(2.0), F.encode(1.0)]

proof = prove(W, b, x)
assert verify(proof, x, in_dim=2, out_dim=2)   # True, weights never re-sent in the clear to a third party
```

## See where the wall is

```
python examples/show_the_wall.py
```

Prints prover time, ReLU-gadget count, and field-multiply count as the layer
grows. Extrapolate to ~100 layers, billions of parameters, plus attention and
softmax — that gap is the open research problem.

## Run the suite

```
pip install -e ".[test]"
pytest
```

CI runs the suite and the scaling harness on Python 3.10-3.12.

## Claim boundary (read this)

This is **public-surface, pedagogical demonstrator work only**.

- **It does NOT solve scalable zkML.** It is a SMALL-NET demonstrator of the
  mechanism. It demonstrates *where the hard problem begins*, not a solution.
- The proof is a **self-contained interactive argument made non-interactive via
  Fiat-Shamir**. It is sound and faithful to the real technique, but it is
  **NOT a trusted-setup zk-SNARK** and **NOT formally zero-knowledge** — this
  demonstrator sends the commitment opening at verification time, which a real
  zero-knowledge system would replace with a succinct proof that reveals
  nothing. Use a vetted library (e.g. halo2, gnark, ezkl) for anything real.
- The commitment is hash-based and **not homomorphic**; production zkML uses
  Pedersen/KZG commitments.
- **PLAUSIBLE** as a faithful teaching artifact for the mechanism and the wall.
  **NOT** certified, audited, novel, or production-grade.

Demonstrated only on the path exercised by the tests and example.

## License

Apache-2.0. See [LICENSE](LICENSE).
