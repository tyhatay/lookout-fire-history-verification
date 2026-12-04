# Verification scope

The Gaussian, coverage and epsilon modules are byte-identical copies of the production mathematical core. Their SHA256 digests are listed in `production_core_manifest.json`. Test bodies are copied from the study's synthetic validation suite; only private report-writing launchers were removed. No empirical input, selected coordinate or GIS orchestration script was copied.

Synthetic validation is a meaningful check of equations and implementation on the tested cases. Exhaustive enumeration supplies an independent optimum for small instances. It is not a proof of correctness for all possible floating-point inputs, nor a formal certificate for the large empirical solutions.

The three test suites run in separate Python processes, matching their original execution. HiGHS maintains a process-global scheduler; running suites with different thread options sequentially in one interpreter can cause a solver setup failure. Process isolation avoids changing the mathematical modules or their solver settings to accommodate the test harness.

Version 0.1.1 includes a fourth, six-test suite for the new aggregate diagnostic checker, bringing the total to 39 tests. `verify_robustness.py` separately recalculates the existing recurrence-subset, omit-one-directorate, paired-change and bandwidth/layout summaries. See [ROBUSTNESS_CHECKS.md](ROBUSTNESS_CHECKS.md) for their manuscript links and limits. Source-coordinate flags and actual site intersections are not reconstructed by this public checker.

`verify_aggregates.py` recomputes totals, differences, percentages, signs and gain-retention medians from disclosed method/region/year summaries. It cannot independently reconstruct forest-hectare medians from unseen cell masks. Solver bounds are training-objective bounds; they are not lower bounds on test-year advantages. Remaining time-limited constrained designs are feasible examples, not certified optima or a complete Pareto frontier.

Directorates and overlapping training windows are descriptive comparisons, not independent replications. Exact-coordinate recurrence checks do not establish positional accuracy. Geometric line of sight is not detection probability, reporting latency or avoided burned area.

To reproduce the raw empirical pipeline, authorised inputs and the private preprocessing/execution environment are required. This public verification package intentionally documents that boundary instead of representing synthetic examples as an end-to-end empirical replication.
