# Cold start, warm-up and accelerator placement

## Why warm-up is a separate metric

The Motorola MediaTek NPU may perform expensive on-device compilation. The
observed first initialization has been approximately 12–19 seconds, while later
frames are much faster. Combining both phases into one average makes neither
cold-start cost nor steady-state behavior interpretable.

## Required scenarios

Measure and label these scenarios independently:

1. cold installation or cleared application state;
2. first model initialization after application launch;
3. repeated acquisition in the same application process;
4. steady-state inference after warm-up.

Do not remove the first frame from raw data. Mark the warm-up boundary and apply
steady-state filtering only in derived analysis.

## Placement evidence

The requested accelerator is not sufficient evidence. Preserve:

- configured backend;
- fallback reason;
- available runtime accelerators;
- runtime/delegate API;
- MediaTek compiler/DispatchDelegate evidence for NPU diagnostics;
- model and plugin hashes.

`acceleratorPlacementVerified=false` can remain a limitation of the public Java
API even when MediaTek compiler and DispatchDelegate logs provide strong dispatch
evidence. The thesis must describe this distinction accurately.

## Caching question

Determine whether compiled artifacts persist across acquisitions, process
restarts, application updates and reinstalls. This is also one of the appropriate
questions for Lenovo/MediaTek. Any cache-dependent speedup must be documented as
such.

