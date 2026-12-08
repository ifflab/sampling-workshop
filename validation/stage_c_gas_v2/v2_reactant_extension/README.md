# Frozen Stage-C gas-v2 reactant-extension benchmark

## Scope

This is a fixed-model evaluation, not a fit, PMF estimate, or reweighting calculation. The frozen descriptor and weights are identified by SHA256 in `metrics.json`; the evaluator loaded them from the main-branch snapshot recorded there. The labeled extension comprises B1 DFTB2/mio-1-1 configurations from 20 serially seeded windows, with 50 ORCA 6.1.0 labels per window.

The evaluator scored every frame in the 1,000-frame pool. The #90 farthest-point subset of 100 frames is reported separately for training-set planning; it is a deterministic diversity sample and must not be interpreted as an ensemble sample or D-ensemble weight.

Inference ran in the pre-existing WSL2 `emle-gpu` environment with MACE 0.3.17, Torch 2.14.1 and two CPU threads. CUDA was available but unused; `emle-engine` was installed but not called by this vacuum MACE scorer. No packages were installed.

The scored input's raw working-tree SHA256 and canonical Git-blob SHA256 are both recorded in `metrics.json`. The WSL run read a CRLF Windows working-tree checkout; its bytes match the recorded source commit after CRLF→LF normalization. This line-ending difference does not change parsed frame data.

## Overall results

- Full set: 1000 frames, 42000 force components; mean signed MACE−ORCA energy residual 4.221 kcal/mol (frame SD 2.924; descriptive iid SE 0.092); energy RMSE 5.134 kcal/mol.
- FPS subset: 100 frames; mean signed residual 4.805 kcal/mol; energy RMSE 5.916 kcal/mol.
- #58 original held-out mean (same MACE−ORCA sign): 0.711 kcal/mol.
- The full-set window-46 mean is 1.143 kcal/mol; the FPS100 window-46 mean is 0.723 kcal/mol.

## Full-set window means

Residuals and contrasts are in kcal/mol. `vs #58` is the window mean minus the frozen original held-out mean. `vs w46` is the window mean minus the full-set w46 mean. SE is the descriptive frame-level sample SD/√n.

| Window | n | Mean | SE | vs #58 | vs w46 | RC range (Å) |
|---:|---:|---:|---:|---:|---:|---:|
| 46 | 50 | 1.143 | 0.089 | 0.431 | 0.000 | -2.752…-2.388 |
| 47 | 50 | 1.220 | 0.109 | 0.509 | 0.077 | -2.863…-2.496 |
| 48 | 50 | 1.448 | 0.093 | 0.736 | 0.305 | -2.928…-2.652 |
| 49 | 50 | 1.406 | 0.107 | 0.694 | 0.263 | -3.105…-2.743 |
| 50 | 50 | 1.748 | 0.097 | 1.037 | 0.606 | -3.135…-2.870 |
| 51 | 50 | 2.076 | 0.138 | 1.365 | 0.933 | -3.278…-2.972 |
| 52 | 50 | 2.137 | 0.141 | 1.426 | 0.994 | -3.361…-3.028 |
| 53 | 50 | 2.546 | 0.168 | 1.835 | 1.403 | -3.491…-3.195 |
| 54 | 50 | 3.296 | 0.190 | 2.585 | 2.153 | -3.610…-3.174 |
| 55 | 50 | 3.465 | 0.173 | 2.754 | 2.322 | -3.665…-3.389 |
| 56 | 50 | 4.417 | 0.187 | 3.705 | 3.274 | -3.769…-3.497 |
| 57 | 50 | 4.677 | 0.174 | 3.966 | 3.534 | -3.830…-3.589 |
| 58 | 50 | 4.916 | 0.200 | 4.205 | 3.773 | -3.982…-3.615 |
| 59 | 50 | 5.259 | 0.205 | 4.548 | 4.116 | -4.000…-3.690 |
| 60 | 50 | 5.536 | 0.167 | 4.825 | 4.393 | -4.106…-3.826 |
| 61 | 50 | 5.403 | 0.223 | 4.691 | 4.260 | -4.139…-3.752 |
| 62 | 50 | 5.692 | 0.198 | 4.981 | 4.549 | -4.263…-3.977 |
| 63 | 50 | 8.934 | 0.279 | 8.222 | 7.791 | -4.497…-4.110 |
| 64 | 50 | 9.717 | 0.274 | 9.006 | 8.575 | -4.565…-4.147 |
| 65 | 50 | 9.379 | 0.201 | 8.668 | 8.236 | -4.609…-4.272 |

## Interpretation limits

- The B1 configurations were generated with DFTB2/mio-1-1, so this evaluates v2 on geometries visited by that Hamiltonian. It does not establish that v2 dynamics remains in the extension basin.
- The windows are one serially seeded chain rather than 20 independent replicas. Frame-level SEs ignore time correlation; lower- and upper-frame-ID half means and their difference are included in the window CSV as a simple drift diagnostic. Frame IDs preserve source trajectory ordering. In particular, the previously reported slow torsional correlation in w55 limits iid interpretations.
- Windows 60–62 are retained separately in the full window table to show the off-centre extension region.
- No v3 model is fitted here. Any future fit must declare new held-out data because these public benchmark labels have now been scored.

## Artifacts

- `extension_frames_1000.csv`: per-frame IDs, window/RC, signed energy residual, force-error summaries, and model hashes.
- `extension_frames_fps100.csv`: separate per-frame table for the deterministic #90 subset.
- `window_metrics_1000.csv` and `window_metrics_fps100.csv`: per-window summary tables.
- `window_residuals.svg`: full-set and FPS100 signed residuals by window, with descriptive SE bars and the #58 mean reference.
- `metrics.json`: source commit, model and data hashes, summary metrics, selector provenance, and uncertainty note.
