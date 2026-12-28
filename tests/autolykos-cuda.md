# Offline CUDA checks

Use an NVIDIA GPU with at least 2 GiB of available device memory plus
scratch space, and enough system memory for a 408 MiB mapped allocation.
The test needs no wallet, pool, or network. The GPU test is opt-in.

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DSOAT_CUDA_TESTS=ON
cmake --build build --config Release --target test-autolykos-cuda
ctest --test-dir build -C Release -R "^autolykos-cuda$" --output-on-failure
```

The test checks the known hit at height 500012 in full and mapped modes.
It also uses an easier target over a fixed range and compares the returned
nonces and hits. The mapped path must match the full set. Filtered paths
skip candidates, so this checks their returned results only. It does not
prove completeness of the filtered search or validate pool behavior.

For a separate offline benchmark, run the CUDA binary with
`--bench --algo autolykos2 --bench-height 1947792 --interval 3 --plain`.
Use `--vram-cap full` to request the full table on device, `auto` for
automatic placement, or a positive MiB value for the device portion.
The cap excludes driver and scratch memory. If the tail is large the
miner can skip work and counts only completed evaluations in the rate.

`--duty 70` requests pacing, not a power or temperature limit.
Check the selected mode in the log. Compare repeated runs at the same
height, pacing and desktop load, excluding setup. The miner's offline
rate is not a pool share measurement.

For a local Stratum regression test, send a clean notify while the table
is building, then another after a few batches. Change only the job ID.
The first launch after the build should use the updated ID. After the
second notify, allow an in-flight batch to finish with its original ID,
then check that new submissions use the latest ID. Expect one build at
that height, even if the pool also refreshes the target.
