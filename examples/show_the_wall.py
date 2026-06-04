"""Scaling harness: show WHERE the cost wall is.

Runs the prover at growing layer sizes and prints prover time + the number
of non-linear (ReLU) gadgets. The point: prover work grows with model size,
and every neuron adds a non-arithmetic gadget. Extrapolate to a frontier LLM
(billions of parameters, attention, softmax) and you see why scalable zkML
is the open problem.

Run:  python examples/show_the_wall.py
"""

import random
import time

from zkml_honest_demo import field as F
from zkml_honest_demo import prove, verify


def run(in_dim: int, out_dim: int):
    rnd = random.Random(0)
    W = [[F.encode(rnd.uniform(-1, 1)) for _ in range(in_dim)] for _ in range(out_dim)]
    b = [F.encode(rnd.uniform(-1, 1)) for _ in range(out_dim)]
    x = [F.encode(rnd.uniform(-1, 1)) for _ in range(in_dim)]

    t0 = time.perf_counter()
    proof = prove(W, b, x)
    prove_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ok = verify(proof, x, in_dim, out_dim)
    verify_ms = (time.perf_counter() - t0) * 1000

    relu_gadgets = out_dim
    mults = in_dim * out_dim
    return prove_ms, verify_ms, ok, relu_gadgets, mults


print(f"{'layer (in x out)':>18} | {'prove ms':>9} | {'verify ms':>10} | "
      f"{'ReLU gadgets':>12} | {'field mults':>12} | ok")
print("-" * 86)
for n in (8, 32, 128, 512, 1024):
    p, v, ok, relu, mults = run(n, n)
    print(f"{f'{n} x {n}':>18} | {p:9.2f} | {v:10.2f} | {relu:12d} | {mults:12d} | {ok}")

print("\nEach row is ONE linear layer. A frontier LLM is ~100 layers, billions of")
print("parameters, plus attention and softmax (far harder than ReLU). The gadget")
print("count and field-multiply count are what explode. That gap is the open problem.")
