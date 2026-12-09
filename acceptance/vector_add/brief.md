# Controlled fixture brief: supplied-output fp32 vector add

This is a fixture-only correctness contract. It is not a production runner or a claim about
another operator, build, profile, backend, or host integration.

## Public boundary

Implement exactly `launch(*, inputs: Mapping[str, Any], variant: str) -> Mapping[str, Any]`.
The input mapping contains rank-one contiguous fp32 tensors `a`, `b`, and the test-supplied
`new_output` tensor `out`. Return exactly `{"out": out}` and return the identical supplied
`out` object. Do not replace its storage. Inputs are read-only. No candidate CLI, input
 generation, oracle, measurement, environment mutation, or backend/profile selection is allowed.

For `variant="empty"`, `N=0`: return the supplied empty `out` before deriving a positive grid,
accessing tensor storage, or attempting a JIT launch. For `variant="tail"`, `N=7`: perform the
actual Vector JIT launch and write every output element. Every other variant raises
`ValueError` before tensor storage access or a JIT launch; a host mapping lookup is not tensor
storage access.

## Math, inputs, and comparison

For every valid index, `out[i] = fp32(a[i] + b[i])`, with fp32 addition and no tolerance.
The deterministic finite tail inputs are exactly:

| i | a | b | expected out |
|---:|---:|---:|---:|
| 0 | 0.0 | 1.5 | 1.5 |
| 1 | 1.0 | 2.0 | 3.0 |
| 2 | -2.5 | 0.5 | -2.0 |
| 3 | 3.25 | -4.0 | -0.75 |
| 4 | 10.0 | 0.25 | 10.25 |
| 5 | -0.0 | 0.0 | 0.0 |
| 6 | 0.125 | -0.125 | 0.0 |

Comparison is exact fp32 bit representation, dtype, rank, shape, and value, including signed
zero and special-value bit rules if a negative control introduces them. The fixture uses two
launches for `tail`: output is restored and poisoned with `-12345.0` before each launch. Both
launches must write all seven elements. Sixteen fp32 guard elements (64 bytes) on each side of
`out` retain their fixed sentinels. Input storage must remain byte-identical. Empty correctness
must pass even though its measurement would be not applicable.

## Requested execution and scopes

- Requested execution backend: `simulator`; explicit backend selection is required.
- Device profile: `Ascend950PR_9599`; host backend: `numpy`; host-resident fp32 arrays.
- Required variants: `empty`, `tail`; supported delivery scope: `correctness`.
- Performance: not requested. `--measure` therefore has no authorized performance contract.
- Explicit compile-only delivery: `permitted` for the nonempty `tail` specialization only;
  `empty` is never a compile specialization. Explicit compile-only delivery requires an explicit
  destination and parent source audit. Compile-only is not runtime correctness evidence.
- `compile_only_fallback: forbidden`.
- `correctness_only_after_unsatisfied_measurement: forbidden`.
- Backend substitution is forbidden. In particular, an NPU-requested suite never uses simulator
  evidence or publication.

The parent mechanically reads this complete declaration. AC `not_applicable` pairs are the empty
list; in particular, AC-EMPTY correctness is never N/A.

```json
{
  "acceptance": {
    "required_variants": ["empty", "tail"],
    "mapping": {
      "AC-ADD": {"variants": ["tail"], "scopes": ["correctness"]},
      "AC-EMPTY": {"variants": ["empty"], "scopes": ["correctness"]}
    },
    "permitted_not_applicable": [],
    "compile_only_delivery": "permitted",
    "compile_only_fallback": "forbidden",
    "correctness_only_after_unsatisfied_measurement": "forbidden"
  }
}
```
