# Fixed-point rounding reference

`Rounding.lean` models exact integer fixed-point inputs and a positive integer
step. It rounds to the nearest code, with half-step ties toward positive
infinity, then clamps to the inclusive code interval. `half_step` proves the
absolute reconstruction error is at most half a step when the rounded code is
within the clipping bounds. `half_step_in_range` proves the same when the input
lies between the reconstruction endpoints. Clipping outside these conditions
can violate the bound. These are mathematical integers, not floating-point or
overflowing machine arithmetic.

The Lean 4.19.0 toolchain is pinned in `lean-toolchain`. From this directory:

```sh
lean -j1 -DwarningAsError=true Rounding.lean
```

The proof contains no `sorry` or user-declared axioms. Lean reports the standard
logical axioms `propext`, `Classical.choice`, and `Quot.sound` used by the proof.

`rounding_reference.hpp` implements the same code selection using C++17
`int64_t`, without overflow for any valid inputs. It rejects nonpositive steps
and inverted bounds. It does not compute a reconstructed value, which may not
fit in `int64_t`. `rounding_tests.cpp` covers signed ties, endpoints, clipping,
integer extremes and a bounded exhaustive comparison with an independent oracle.

From the repository root, configure and run the CTest tests with:

```sh
cmake -S . -B /tmp/sid-build -DSID_TEST_LEAN=ON
cmake --build /tmp/sid-build --target sid_rounding_tests
ctest --test-dir /tmp/sid-build --output-on-failure -R '^formal\.'
```

Omit `-DSID_TEST_LEAN=ON` to run only the C++ test without Lean.
