# Tcheran Android search-stack review

## Result

The original worker threads used `std::thread::spawn`, which left stack size to the platform default. That is not a safe assumption for Android pthread workers: the engine has recursive negamax/quiescence search and fixed-capacity local containers.

Android search workers now request **4 MiB** using `std::thread::Builder::stack_size`. This is Android-only; desktop behavior is unchanged.

## Stack-resident recursive objects

At each `negamax` node the main explicit fixed-capacity locals include:

- `MovePicker`: two `ArrayVec<MoveEntry, 218>` buffers. `MoveEntry` contains a 16-bit `Move` and a 32-bit score, with 4-byte alignment; estimated object size is about 3.5 KiB.
- `PrincipalVariation`: 255 two-byte moves plus its length, about 518 bytes.
- Two `MoveList` buffers: each supports up to 218 two-byte moves plus its length, about 444 bytes apiece.

Together these explicit local containers are approximately 4.9 KiB per `negamax` ply. The maximum search depth is 254 plies and the per-ply arrays have 255 slots, giving a structural recursive-local estimate of about 1.2 MiB before compiler-generated temporaries and nested helper frames. Quiescence also recurses but uses fewer explicit fixed-capacity containers per frame.

The worker stack is configured to 4 MiB, leaving approximately 2.8 MiB beyond that explicit-local estimate for ordinary call frames, compiler temporaries, and nested helper calls.

## Large data that is not on the recursive stack

- `NNUE.stack` is a `Vec<NetworkStackEntry>`; its per-ply accumulators are heap-allocated.
- `NNUE.cache` is a `Box<AccumulatorCache>`.
- Search-history tables are stored in `Box` values.
- `SearchStack` is a small fixed array held in `ThreadData`; it is not recreated in every recursive search call.
- The network itself is a static object embedded in the executable.

## Arithmetic validation

The L0 activation is `((a * b) >> 9)` after clamping both signed 16-bit inputs to 0..255. Its maximum is `floor(255 * 255 / 512) = 127`. This permits the existing signed `vdotq_s32` / SDOT intrinsic to match the scalar unsigned-byte activation exactly. The added Python test exhaustively checks all input pairs and randomized vector accumulations.

## What the audit does and does not prove

The CI stack audit checks the current source-level capacities, recursion limit, heap-backed NNUE buffers, and explicit Android stack setting. Its byte estimate is structural, not compiler-emitted stack frame profiling or a runtime stack high-water measurement. A successful Android build and device search stress test are still required to validate runtime behavior on the device.
