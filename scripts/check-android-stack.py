#!/usr/bin/env python3
"""Static Android search-stack budget check for Tcheran."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEARCH = (ROOT / "engine/src/engine/search.rs").read_text()
TYPES = (ROOT / "engine/src/engine/search/types.rs").read_text()
PICKER = (ROOT / "engine/src/engine/search/move_picker.rs").read_text()
PV = (ROOT / "engine/src/engine/search/principal_variation.rs").read_text()
NNUE = (ROOT / "engine/src/engine/eval/nnue/nnue.rs").read_text()
UCI = (ROOT / "engine/src/engine/uci/uci.rs").read_text()
OPTIONS = (ROOT / "engine/src/engine/options.rs").read_text()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Android stack audit failed: {message}")


def main() -> None:
    require("pub const MAX_SEARCH_DEPTH: u8 = u8::MAX - 1;" in SEARCH,
            "search-depth definition changed; review the stack estimate")
    require("pub const MAX_PLIES_ARRAY_SIZE: usize = MAX_SEARCH_DEPTH as usize + 1;" in SEARCH,
            "ply-array bound changed; review the stack estimate")
    max_ply_guard = SEARCH.find("if plies == MAX_SEARCH_DEPTH {")
    next_ply_accesses = [match.start() for match in re.finditer(r"ctx\.stack\.get\(plies \+ 1\)", SEARCH)]
    require(max_ply_guard >= 0 and next_ply_accesses and all(pos > max_ply_guard for pos in next_ply_accesses),
            "all next-ply SearchStack accesses must follow the maximum-ply terminal guard")
    require("pub const MAX_LEGAL_MOVES: usize = 218;" in (ROOT / "engine/src/chess/moves/types.rs").read_text(),
            "legal-move capacity changed; review the stack estimate")
    require("moves: ArrayVec<MoveEntry, MAX_LEGAL_MOVES>" in PICKER and
            "bad_tacticals: ArrayVec<MoveEntry, MAX_LEGAL_MOVES>" in PICKER,
            "MovePicker layout changed; review the stack estimate")
    require("pub struct PrincipalVariation(ArrayVec<Move, MAX_PLIES_ARRAY_SIZE>);" in PV,
            "principal-variation storage changed; review the stack estimate")
    require("pub(super) stack: Vec<NetworkStackEntry>" in NNUE or
            "pub stack: Vec<NetworkStackEntry>" in NNUE,
            "NNUE per-ply storage is no longer heap-backed")
    require("pub(super) cache: Box<AccumulatorCache>" in NNUE,
            "NNUE accumulator cache is no longer heap-backed")
    require("const ANDROID_SEARCH_THREAD_STACK_SIZE: usize = 4 * 1024 * 1024;" in UCI,
            "Android worker stack is not explicitly set to 4 MiB")
    require("builder.stack_size(ANDROID_SEARCH_THREAD_STACK_SIZE)" in UCI,
            "Android Thread::Builder does not apply the explicit stack size")

    # Structural estimate using current source layouts:
    # MoveEntry is Move(2 bytes) + i32(4 bytes), aligned to 4 => 8 bytes.
    # ArrayVec adds one usize length. MovePicker owns two ArrayVecs plus small
    # enum/option fields; PV is 255 two-byte moves; negamax also owns two MoveLists.
    max_moves = 218
    max_plies = 255
    move_entry_bytes = 8
    usize_bytes = 8  # Android target is AArch64.
    def align_up(value: int, alignment: int) -> int:
        return (value + alignment - 1) // alignment * alignment

    def array_vec_bytes(element_bytes: int, count: int) -> int:
        data_bytes = element_bytes * count
        length_offset = align_up(data_bytes, usize_bytes)
        return align_up(length_offset + usize_bytes, usize_bytes)

    move_entry_array = array_vec_bytes(move_entry_bytes, max_moves)
    move_picker_fields_before_second_array = align_up(move_entry_array + 2 + 1 + 1, usize_bytes)
    move_picker_bytes = move_picker_fields_before_second_array + move_entry_array
    pv_bytes = array_vec_bytes(2, max_plies)
    move_list_bytes = array_vec_bytes(2, max_moves)
    explicit_local_bytes_per_negamax_ply = move_picker_bytes + pv_bytes + 2 * move_list_bytes
    recursive_local_estimate = explicit_local_bytes_per_negamax_ply * max_plies
    configured_stack = 4 * 1024 * 1024

    require(recursive_local_estimate < configured_stack,
            "estimated fixed-capacity recursive locals exceed the Android worker stack")
    require(configured_stack // recursive_local_estimate >= 2,
            "less than 2x margin remains after fixed-capacity recursive locals")

    default_threads = re.search(r"pub const THREADS: usize = (\d+);", OPTIONS)
    require(default_threads is not None, "could not parse default thread count")

    print("Android recursive-search stack audit passed")
    print(f"  Maximum search ply slots: {max_plies}")
    print(f"  MovePicker estimated size: {move_picker_bytes:,} bytes")
    print(f"  PrincipalVariation estimated size: {pv_bytes:,} bytes")
    print(f"  Two MoveLists estimated size: {2 * move_list_bytes:,} bytes")
    print(f"  Explicit fixed-capacity locals per negamax ply: {explicit_local_bytes_per_negamax_ply:,} bytes")
    print(f"  Recursive explicit-local estimate: {recursive_local_estimate:,} bytes ({recursive_local_estimate / 1024 / 1024:.2f} MiB)")
    print(f"  Configured Android search-worker stack: {configured_stack:,} bytes (4 MiB)")
    print(f"  Structural headroom: {configured_stack - recursive_local_estimate:,} bytes")
    print(f"  Default engine threads: {default_threads.group(1)}")
    print("  NNUE accumulator stack/cache: heap-backed (Vec + Box)")
    print("  Note: this is a source-layout estimate, not compiler stack-watermark profiling.")


if __name__ == "__main__":
    main()
