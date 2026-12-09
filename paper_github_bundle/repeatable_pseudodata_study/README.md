# Pseudodata Jacobian Analysis/Extraction Study

This folder provides a pipeline to test jacobian diagnostics for CFF extractions.

The preferred workflow is now the combined workflow: one Slurm array task handles
one selected kinematic point, computes all Jacobian metrics for the configured
observable subsets, runs the 200-replica LBFGS extractions for those subsets,
and writes one combined output file.  This mirrors the cleaner experimental
study workflow and avoids a later Jacobian/extraction merge.

The pipeline now has four stages:

1. generate a GEPARD-fit-based kinematic grid with optional truth-CFF perturbations;
2. build a selected-point joblist;
3. run one combined Slurm array task per selected kinematic point;
4. aggregate the combined point outputs into diagnostic CSVs and HTML.


## Main Knobs

Each run is controlled by one JSON config.  Start from one of:

- `configs/baseline_uncertainty.json`
- `configs/baseline_uncertainty_varied_km15.json`
- `configs/experimental_like_uncertainty.json`
- `study_config_template.json`

Important fields:

- `sigma_floors`: the pseudodata uncertainty model used both by the Jacobian
  whitening and by noisy extraction replicas.
- `truth.source`: the GEPARD fit used for the source CFFs, e.g. `KM15` or
  `KM20`. This maps to `gepard.fits.th_KM15`, `gepard.fits.th_KM20`, etc.
- `truth.variation_mode`: either `none` or
  `gaussian_relative_to_source`.
- `truth.gaussian_relative_width`: for `gaussian_relative_to_source`, the
  Gaussian width as a fraction of each nonzero source-fit CFF.
- `truth.random_seed`: deterministic seed for `gaussian_relative_to_source`.
- `extraction.min_nobs`, `extraction.max_nobs`: subset sizes to extract.
- `extraction.n_replicas`: replica count per point/subset.

For `gaussian_relative_to_source`, nonzero source-fit CFFs are perturbed by
additive Gaussian noise with width

```text
sigma_i = gaussian_relative_width * |source_i|.
```

If the source fit predicts a CFF to be zero, that CFF is instead assigned the
median width from the nonzero CFFs at the same kinematic point.  The random
seed is deterministic and point-index dependent, so the generated
`kin_grid.json` fully records the varied truth used downstream.

For no-noise studies, `sigma_floors` may be set to zero.  Internally the code
clips sigmas to `1e-10` to avoid division by zero.

## Preferred One-Command Rivanna Workflow

From this folder on Rivanna:

```bash
mkdir -p logs
sbatch --export=ALL,CONFIG=configs/baseline_uncertainty.json run_combined_study.slurm
```

For another uncertainty/truth setting:

```bash
cp study_config_template.json configs/my_new_study.json
# edit configs/my_new_study.json, especially study_name and sigma_floors
sbatch --export=ALL,CONFIG=configs/my_new_study.json run_combined_study.slurm
```

Outputs go to:

```text
runs/<study_name>/
  study_config.json
  kin_grid.json
  combined_joblist.json
  selected_points.csv
  combined_outputs/                 combined_point_*.npz
  diagnostics/
    extraction_jacobian_diagnostics_wide.csv
    extraction_jacobian_diagnostics_long.csv
    interactive_diagnostics.html
```

The initial Slurm job is only an orchestrator.  It submits:

1. `combined_point_array.slurm`, one task per selected kinematic point;
2. `finalize_combined_study.slurm`, which aggregates the combined outputs.

Each point task loops over the configured observable subsets.  For each subset,
it computes the finite-difference Jacobian using the same truth observables and
uncertainty model used in the extraction loss, then runs the requested number
of LBFGS replicas.

## Manual Workflow

For debugging or local smoke tests:

```bash
python generate_kin_grid.py --config configs/baseline_uncertainty.json --out runs/test/kin_grid.json
python build_combined_joblist.py --config configs/baseline_uncertainty.json --grid runs/test/kin_grid.json --outdir runs/test
python combined_point_worker.py --config configs/baseline_uncertainty.json --joblist runs/test/combined_joblist.json --task-id 0 --outdir runs/test/combined_outputs --n-replicas 2 --n-procs 1 --lbfgs-steps 2
python aggregate_combined_results.py --indir runs/test/combined_outputs --outdir runs/test/diagnostics
```

## Notes

- The Jacobian metrics and the extraction replicas share the same uncertainty
  model through the config file.  In the combined workflow, they are computed
  inside the same point task from the same generated pseudodata arrays.
- `delta_i^2` in the diagnostics is computed using `cff_scales` from
  the same config:

  ```text
  delta_i^2 = (bias_i / scale_i)^2 + (std_i / scale_i)^2
  Delta^2 = sum_i delta_i^2
  ```

- The truth CFFs are written directly into `kin_grid.json`.  Downstream stages
  never recompute truth values, so each run is reproducible from its
  `study_config.json` and `kin_grid.json`.
