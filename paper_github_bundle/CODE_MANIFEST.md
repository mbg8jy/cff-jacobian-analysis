# Production code manifest

This manifest identifies the scripts required to execute the studies and
distinguishes them from legacy or exploratory scripts in the larger working
directory.

## Repeatable pseudodata study

Production entry point:

```text
repeatable_pseudodata_study/run_combined_study.slurm
```

Execution chain:

1. `generate_kin_grid.py` generates the grid and KM15 or perturbed-KM15 truth.
2. `build_combined_joblist.py` selects kinematic points and constructs jobs.
3. `combined_point_array.slurm` launches one point per Slurm array task.
4. `combined_point_worker.py` computes all subset Jacobians and performs the
   simultaneous eight-CFF replica extractions.
5. `cross_section_script.py` supplies the DVCS forward model.
6. `extraction_core.py` supplies the PyTorch/L-BFGS extraction implementation.
7. `study_common.py` supplies shared configuration and truth-variation logic.
8. `finalize_combined_study.slurm` invokes `aggregate_combined_results.py`.
9. `make_interactive_diagnostics_html.py` is the optional diagnostic-report
   backend used by the aggregator.

The three production configurations are in `configs/`. The same workflow can
be run locally at reduced settings using the commands in the study README.

Paper analysis entry points:

- `figures/compare_generalized_observable_contributions.py`: reconstructs the
  six double-averaged xi/eta tables and compares the two variations with the
  baseline. It imports the shared calculations from
  `figures/compute_generalized_observable_averages.py`.
- `figures/make_baseline_correlation_paper_outputs.py`: generates Figs. 1 and 2,
  the Kendall table, and its audit CSVs.
- `figures/make_bca_xi_eta_paper_figure.py`: generates Fig. 3.

## Experimental study

Data preparation:

- `experimental_study/data_preparation/prepare_experimental_dvcs_data.py`
  validates and harmonizes the experimental inputs. The exact prepared CSV
  used by the study is included beside it.

Production entry point:

```text
experimental_study/combined_diagnostics/run_combined_experimental_diagnostics.slurm
```

Execution chain:

1. `build_experimental_combined_joblist.py` groups the prepared measurements
   into extraction points.
2. `build_km15_reference_cffs.py` evaluates the reference CFFs used for the
   Jacobian and diagnostic comparisons.
3. `experimental_combined_worker.py` computes the `{XS,BSA}` Jacobian and runs
   the eight-CFF replica extraction for each experimental point.
4. `jacobian_computation/cross_section_script.py` supplies the forward model.
5. `multikinematic_extractions/extraction_core.py` supplies the extraction
   implementation imported by the experimental worker.
6. `aggregate_experimental_combined_diagnostics.py` aggregates point outputs;
   `make_combined_interactive_html.py` supplies its optional HTML report.
7. `experimental_study/final_csvs/plot_experimental_strength_delta_correlations.py`
   generates Fig. 4 and the associated correlation tables.

## Deliberately excluded code

The larger working directory contains earlier separate Jacobian/extraction
pipelines, superseded observable-contribution definitions, plotting drafts,
and exploratory diagnostics. They are not imported by either production chain
above and are therefore not needed to reproduce the study described in the
paper. Excluding them keeps the public repository small and prevents obsolete
definitions from being mistaken for the final analysis.

