#!/usr/bin/env python3
"""Check that Tcheran's NEON SDOT path preserves the scalar NNUE arithmetic.

Tcheran's L0 activation is floor(clamp(a, 0, 255) * clamp(b, 0, 255) / 512).
Its maximum is 127, so the NEON SDOT signed-byte operand is numerically equal
 to the scalar unsigned-byte activation. This script checks that bound
exhaustively and checks the 4-byte dot-product grouping used by dpbusd/dpbusdx2.
"""

from __future__ import annotations

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIMD = (ROOT / "engine/src/engine/eval/nnue/simd.rs").read_text()
SCALAR = (ROOT / "engine/src/engine/eval/nnue/inference/scalar.rs").read_text()
VECTOR = (ROOT / "engine/src/engine/eval/nnue/inference/vectorised.rs").read_text()
NETWORK = (ROOT / "engine/src/engine/eval/nnue/network.rs").read_text()


def require_source_contract() -> None:
    required = (
        'target_feature = "dotprod" => vdotq_s32(acc, u8s, i8s)',
        "pub unsafe fn dpbusd(",
        "pub unsafe fn dpbusdx2(",
        "pub const L0_SHIFT: u32 = 9;",
        "pub const Q0: i32 = 255;",
    )
    combined = SIMD + NETWORK
    for snippet in required:
        if snippet not in combined:
            raise SystemExit(f"DotProd arithmetic source contract missing: {snippet}")
    if "(pairwise >> L0_SHIFT) as u8" not in SCALAR:
        raise SystemExit("Scalar L0 activation formula changed; update this arithmetic test")
    if "dpbusdx2(*sum, ft1, w1, ft2, w2)" not in VECTOR:
        raise SystemExit("Vectorised NNUE no longer uses the tested dpbusdx2 path")
    if "dpbusd(*sum, ft1, w1)" not in VECTOR:
        raise SystemExit("Vectorised NNUE no longer uses the tested dpbusd path")


def activation(a: int, b: int) -> int:
    # Mirrors scalar::activate_ft after both accumulators are clamped.
    return (max(0, min(a, 255)) * max(0, min(b, 255))) >> 9


def signed_i8(value: int) -> int:
    value &= 0xFF
    return value if value < 0x80 else value - 0x100


def scalar_dot(acc: list[int], activations: list[int], weights: list[int]) -> list[int]:
    result = acc.copy()
    for lane in range(4):
        base = lane * 4
        result[lane] += sum(activations[base + i] * weights[base + i] for i in range(4))
    return result


def sdot_model(acc: list[int], activations: list[int], weights: list[int]) -> list[int]:
    # vdotq_s32 is signed-byte SDOT. Tcheran's activations must therefore
    # stay in 0..127 for them to equal the scalar u8 values.
    result = acc.copy()
    for lane in range(4):
        base = lane * 4
        result[lane] += sum(
            signed_i8(activations[base + i]) * signed_i8(weights[base + i])
            for i in range(4)
        )
    return result


def neon_widening_model(acc: list[int], activations: list[int], weights: list[int]) -> list[int]:
    # Mirrors vmull_s8 + vpaddq_s16 + vpadalq_s16. The two widening
    # multiplies produce 8 low and 8 high products; pairwise-add then
    # pairwise-add-long groups each four input products into one i32 lane.
    products = [
        signed_i8(activations[i]) * signed_i8(weights[i])
        for i in range(16)
    ]
    low_pairwise = [products[i] + products[i + 1] for i in range(0, 8, 2)]
    high_pairwise = [products[i] + products[i + 1] for i in range(8, 16, 2)]
    pairwise = low_pairwise + high_pairwise
    result = acc.copy()
    for lane in range(4):
        result[lane] += pairwise[lane * 2] + pairwise[lane * 2 + 1]
    return result


def main() -> None:
    require_source_contract()

    # Exhaustively verify all possible clamped L0 input pairs.
    maximum = 0
    for a in range(256):
        for b in range(256):
            value = activation(a, b)
            if value != ((a * b) >> 9):
                raise AssertionError(f"L0 activation mismatch for {a}, {b}: {value}")
            maximum = max(maximum, value)
            if value > 127:
                raise AssertionError(f"SDOT input is not signed-byte safe: {value}")
    if maximum != 127:
        raise AssertionError(f"Unexpected maximum L0 activation: {maximum}")

    rng = random.Random(0x5443484552414E)
    boundary = [0, 1, 2, 63, 64, 126, 127]
    weight_boundary = [-128, -127, -1, 0, 1, 126, 127]

    # Explicit boundary cases, followed by deterministic randomized vectors.
    cases = 256
    for case in range(cases):
        if case < len(boundary) ** 2:
            activations1 = [boundary[(case + i) % len(boundary)] for i in range(16)]
            activations2 = [boundary[(case * 3 + i) % len(boundary)] for i in range(16)]
            weights1 = [weight_boundary[(case + 2 * i) % len(weight_boundary)] for i in range(16)]
            weights2 = [weight_boundary[(case + 3 * i) % len(weight_boundary)] for i in range(16)]
        else:
            activations1 = [rng.randrange(128) for _ in range(16)]
            activations2 = [rng.randrange(128) for _ in range(16)]
            weights1 = [rng.randrange(-128, 128) for _ in range(16)]
            weights2 = [rng.randrange(-128, 128) for _ in range(16)]

        accumulators = [rng.randrange(-(1 << 20), 1 << 20) for _ in range(4)]
        expected = scalar_dot(accumulators, activations1, weights1)
        actual = sdot_model(accumulators, activations1, weights1)
        if actual != expected:
            raise AssertionError(f"SDOT dpbusd mismatch in case {case}: {actual} != {expected}")
        widened = neon_widening_model(accumulators, activations1, weights1)
        if widened != expected:
            raise AssertionError(f"NEON widening dpbusd mismatch in case {case}: {widened} != {expected}")

        # dpbusdx2 is two successive dpbusd operations; compare it to one
        # scalar sum over both 16-byte blocks.
        expected_pair = scalar_dot(expected, activations2, weights2)
        actual_pair = sdot_model(actual, activations2, weights2)
        if actual_pair != expected_pair:
            raise AssertionError(f"SDOT dpbusdx2 mismatch in case {case}: {actual_pair} != {expected_pair}")
    print("DotProd and NEON widening arithmetic checks passed")
    print("  L0 activation pairs checked: 65,536")
    print("  Maximum activation: 127 (safe for signed SDOT input)")
    print(f"  dpbusd/dpbusdx2 vector cases checked: {cases}")
    print("  Scalar and signed-SDOT dpbusd/dpbusdx2 results matched")
    print("  NEON widening dpbusd results matched scalar arithmetic")


if __name__ == "__main__":
    main()
