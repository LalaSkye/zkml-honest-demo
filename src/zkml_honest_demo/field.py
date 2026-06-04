"""Finite field arithmetic over a prime modulus.

Zero-knowledge proof systems operate over a finite field, not the reals.
This is the first thing that makes ML hard to prove: every weight, input,
and activation must be a field element, and every operation must be a field
operation. Real-valued ML is approximated via fixed-point encoding.
"""

from __future__ import annotations

# A 61-bit prime. Big enough for the demo's fixed-point range; small enough
# to keep the arithmetic readable. Real systems use ~254-bit primes.
P = 2305843009213693951  # 2**61 - 1 (a Mersenne prime)


def add(a: int, b: int) -> int:
    return (a + b) % P


def sub(a: int, b: int) -> int:
    return (a - b) % P


def mul(a: int, b: int) -> int:
    return (a * b) % P


def inv(a: int) -> int:
    if a % P == 0:
        raise ZeroDivisionError("no inverse for 0 in the field")
    return pow(a, P - 2, P)  # Fermat's little theorem


def to_field(x: int) -> int:
    return x % P


# --- fixed-point encoding of real values ---------------------------------
# We encode reals as integers scaled by 2**SCALE_BITS, then reduce mod P.
# Negative numbers wrap to the top of the field, which is standard.

SCALE_BITS = 16
SCALE = 1 << SCALE_BITS


def encode(x: float) -> int:
    return to_field(round(x * SCALE))


def decode(f: int) -> float:
    # Map the top half of the field back to negative reals.
    if f > P // 2:
        f -= P
    return f / SCALE
