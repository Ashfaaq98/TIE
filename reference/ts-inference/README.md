# TypeScript inference reference

CTID's browser-side TIE implementation, rescued from `src/tie-web-interface/` when the Vue app
was removed. **Kept as an independent cross-check on `src/tie_serve/`**, not as shipped code.

Two implementations of the same maths, written independently, agreeing on an input is far
stronger evidence of correctness than one implementation passing its own tests.

## What's here

| Path | Contents |
|---|---|
| `Recommenders/WalsRecommender.ts` | The WALS cold-start solve — the direct counterpart to `TIEModel._solve_embedding` |
| `Numpy/` | A `.npz` / `.npy` reader in TypeScript |
| `DataSource/` | Model and enrichment-file loading |
| `Results/` | Prediction result types |

## Notes

- It uses `@tensorflow/tfjs` for tensor operations and `vectorious` for the matrix inverse
  (tfjs has no general `inv`). It is **not** TensorFlow-free — the Python serving layer is.
- Self-contained: every relative import resolves inside this directory. To run it you'd need
  `@tensorflow/tfjs`, `vectorious`, and `@zip.js/zip.js`.
- Nothing here is on the Python path or in the test suite. It's a reading and comparison
  reference.

The full original application remains in git history at the `pre-phase0` tag.
