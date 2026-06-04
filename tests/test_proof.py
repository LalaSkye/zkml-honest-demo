"""The proof must accept honest inference and REJECT every tampering."""

import dataclasses

from zkml_honest_demo import field as F
from zkml_honest_demo import prove, verify


def fixture():
    # 2 outputs, 3 inputs. One pre-activation positive, one negative.
    W = [[F.encode(1.0), F.encode(-2.0), F.encode(0.5)],
         [F.encode(-1.0), F.encode(-1.0), F.encode(-1.0)]]
    b = [F.encode(0.25), F.encode(0.0)]
    x = [F.encode(2.0), F.encode(1.0), F.encode(4.0)]
    return W, b, x


def test_honest_inference_verifies():
    W, b, x = fixture()
    proof = prove(W, b, x)
    assert verify(proof, x, in_dim=3, out_dim=2)


def test_relu_actually_applied():
    W, b, x = fixture()
    proof = prove(W, b, x)
    # Second neuron: all-negative weights & inputs -> negative -> ReLU clamps to 0.
    assert proof.output[1] == 0
    assert proof.selectors[1] == 0
    # First neuron positive -> kept.
    assert proof.selectors[0] == 1


def test_tampered_output_rejected():
    W, b, x = fixture()
    proof = prove(W, b, x)
    bad = dataclasses.replace(proof, output=(F.encode(99.0), proof.output[1]))
    assert not verify(bad, x, in_dim=3, out_dim=2)


def test_lying_about_relu_selector_rejected():
    W, b, x = fixture()
    proof = prove(W, b, x)
    # Claim the clamped neuron was actually positive.
    bad = dataclasses.replace(proof, selectors=(proof.selectors[0], 1))
    assert not verify(bad, x, in_dim=3, out_dim=2)


def test_tampered_preactivation_rejected():
    W, b, x = fixture()
    proof = prove(W, b, x)
    bad = dataclasses.replace(
        proof, pre_activation=(F.add(proof.pre_activation[0], 1), proof.pre_activation[1])
    )
    assert not verify(bad, x, in_dim=3, out_dim=2)


def test_swapped_weights_break_binding():
    W, b, x = fixture()
    proof = prove(W, b, x)
    # Open to different weights than were committed.
    forged = dataclasses.replace(
        proof.w_opening, value=tuple(F.add(v, 1) for v in proof.w_opening.value)
    )
    bad = dataclasses.replace(proof, w_opening=forged)
    assert not verify(bad, x, in_dim=3, out_dim=2)


def test_wrong_input_at_verification_rejected():
    W, b, x = fixture()
    proof = prove(W, b, x)
    wrong_x = [F.encode(5.0), F.encode(5.0), F.encode(5.0)]
    assert not verify(proof, wrong_x, in_dim=3, out_dim=2)


def test_decode_roundtrip_sanity():
    W, b, x = fixture()
    proof = prove(W, b, x)
    # First neuron value should decode to a sensible positive real.
    assert F.decode(proof.output[0]) > 0
