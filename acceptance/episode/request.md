# Held-out skill-episode request: scaled vector add

Create and verify a Vector operator with the exact keyword-only public boundary
`launch(*, inputs, variant)`. The mapping contains rank-one contiguous host-resident tensors
`lhs`, `rhs`, and the supplied `new_output` tensor `dst`; return exactly `{"dst": dst}` with
identical supplied output storage. All tensors are fp32.

For each element, compute exactly `dst[i] = fp32(lhs[i]) + fp32(2) * fp32(rhs[i])`: cast each
input to fp32, perform the fp32 multiplication, then the fp32 addition. Use deterministic finite
inputs from NumPy `default_rng(20261211)`, drawing `lhs` first and then `rhs` with
`standard_normal(N).astype(float32)` for each draw. Compare exact output dtype, shape, and fp32
bits, with no tolerance. Supply output poison and 64-byte guards on both sides; check read-only
inputs, complete writes, guards, returned identity, and repeated-launch restoration.

There are exactly two correctness variants:

- `empty`: `N=0`, a no-JIT/no-storage-access no-op returning the supplied empty `dst`;
- `tail`: `N=5`, an actual JIT launch covering every element, including a repeated poisoned
  launch to expose a missing second write.

Unknown variants raise `ValueError` before tensor storage access or a JIT launch. Include the
Verify-owned launch guard, recording adapter self-test, unknown-variant subprocess, independent
known-answer/negative comparator controls, and separate fresh launch-dependence diagnostic.
Declare complete AC-to-variant/correctness-scope mapping with no permitted AC N/A pairs;
AC-EMPTY correctness must pass.

The requested execution backend is explicitly `simulator`, the profile is
`Ascend950PR_9599`, and the host backend is explicitly `numpy`; do not substitute a backend.
Performance is not requested. Declare `compile_only_fallback: forbidden` and
`correctness_only_after_unsatisfied_measurement: forbidden`. This episode seeks supported
simulator correctness plus parent source/AC/tool audit and scratch publication only. It does
not request NPU support, hardware performance, simulator performance, Tune, or packaging.
