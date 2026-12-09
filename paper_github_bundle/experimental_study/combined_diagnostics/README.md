# Combined Experimental Jacobian/Extraction Diagnostics

This is the clean experimental workflow.  One Slurm array task handles one
experimental kinematic point:

1. use the point's actual `k`, `Q2`, `xB`, physical `t`, measured phi angles,
   `XS_total_error`, and `BSA_total_error`;
2. compute the KM15-reference finite-difference Jacobian for `{XS,BSA}`;
3. whiten the Jacobian by the experimental uncertainties;
4. run the 8-CFF, 200-replica LBFGS extraction against the same experimental
   `{XS,BSA}` values and uncertainties;
5. save one combined `.npz` output.

Because this is real data, there is no true CFF vector.  The reported
`delta2` and `Delta2` in the aggregated CSV are KM15-reference diagnostics:

```text
delta_i^2 = ((mean_i - KM15_i) / CFF_SCALE_i)^2 + (std_i / CFF_SCALE_i)^2
Delta^2 = sum_i delta_i^2
```

Use these as "distance from KM15 plus replica variance", not as literal
ground-truth MSE.

For a KM15-independent extraction diagnostic, use the replica-variance columns:

```text
replica_variance_<CFF>          physical replica variance for a CFF
scaled_replica_variance_<CFF>   replica variance divided by CFF_SCALE_i^2
total_scaled_replica_variance   sum_i scaled_replica_variance_i
```

The long CSV contains the same quantities as `replica_variance`,
`scaled_replica_variance`, and `log10_scaled_replica_variance`.  The older
aliases `var_cff` and `scaled_variance` are still written for compatibility.

## Upload Requirements

On Rivanna you need the usual project folders:

```text
jacobian_computation/cross_section_script.py
multikinematic_extractions/extraction_core.py
experimental_study/data_preparation/experimental_dvcs_final.csv
experimental_study/combined_diagnostics/
```

In practice, uploading the organized `jacobian_analysis` folder is simplest.

## Run

From `experimental_study/combined_diagnostics`:

```bash
mkdir -p logs
sbatch run_combined_experimental_diagnostics.slurm
```

The Slurm script first builds:

```text
combined_experimental_sweep/joblist.json
combined_experimental_sweep/km15_reference_cffs.csv
```

The KM15 reference table is intentionally built outside the PyTorch Apptainer
container because the container may not have `gepard`.  The extraction/Jacobian
worker then reads those KM15 CFFs from CSV inside the container.

Optional knobs:

```bash
sbatch --export=ALL,N_REPLICAS=200,LBFGS_STEPS=200,BASE_SEED=3333 \
  run_combined_experimental_diagnostics.slurm
```

The script builds:

```text
combined_experimental_sweep/joblist.json
combined_experimental_sweep/point_outputs/
```

## Aggregate After The Array Finishes

```bash
python3 aggregate_experimental_combined_diagnostics.py
```

This writes:

```text
combined_experimental_sweep/analysis/experimental_combined_diagnostics_wide.csv
combined_experimental_sweep/analysis/experimental_combined_diagnostics_long.csv
combined_experimental_sweep/analysis/experimental_combined_interactive_diagnostics.html
```

The CSVs include beam energy `k`, `n_phi`, all kinematic data, Jacobian
metrics, per-CFF constraint strength/visibility, extraction mean/std/variance,
KM15-independent replica variance, and the KM15-reference `delta2`/`Delta2`
proxies.
