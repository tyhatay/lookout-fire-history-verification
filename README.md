# Lookout expansion verification package

Code and aggregate-result checks for *Does fire history improve lookout network expansion? Coverage of subsequent recorded fire locations and forest-area trade-offs*.

This package contains the actual three portable mathematical modules used in the private study, copied without modification: whole-forest Gaussian KDE weights, nonnegative weighted maximum coverage and the conservative integer-cell area constraint. The synthetic tests compare these implementations with independently evaluated Gaussian expressions and exhaustive small-instance solutions.

## Run

Use Python 3.11 or later. In a new virtual environment, from this directory:

```sh
python -m pip install -r requirements.txt
python verify_all.py
python examples/synthetic_comparison.py
```

The verification command checks package hashes, runs the original synthetic test classes and independently recomputes reported aggregate differences, gain-retention medians and constrained-design recovery percentages from the included CSVs. It does not access the private workspace, the internet or GIS inputs. Small synthetic MILPs are solved; the empirical regional optimisation is not rerun. The software is also installable with `python -m pip install .`.

Version 0.1.1 adds the existing descriptive robustness checks: exact-coordinate recurrence subsets, omission of one directorate, paired training-to-test advantage, and bandwidth/layout stability. Run `python verify_robustness.py` for these alone. The full runner includes 39 synthetic tests (33 original mathematical tests and six diagnostic edge-case tests). [The check-to-manuscript guide](docs/ROBUSTNESS_CHECKS.md) explains the available recalculations and the source-level checks requiring restricted inputs.

## What can be verified publicly

- Gaussian evaluation at cell centres, whole-forest normalisation, uniform mixture and bandwidth tie rule (Eq. 1).
- Identical-signature reduction, exact-K selection, union coverage, greedy bounds and tiny MILP optima against exhaustive enumeration (Eq. 2).
- Conservative decimal rounding of the extra-area floor and tiny constrained optima (Eq. 3).
- Aggregate arithmetic behind the primary, location–day, expansion-size and area-constrained comparisons.
- Descriptive diagnostic arithmetic and consistency with the disclosed primary comparison, without reselecting locations or exposing source coordinates.

## What requires authorised inputs

An end-to-end empirical rerun requires the archived elevation surface, administrative boundaries, forest map, road extract, tower inventory, fire records, preprocessing rules and derived incidence matrices. Those materials and the complete private GIS orchestration are not included. The portable modules can be reused with independently prepared inputs following `docs/INPUT_CONTRACT.md`; that is not a claim that the original GIS workflow can be reproduced from this public download alone. Native HiGHS warm-start refinement belongs to the private execution workflow, not to this SciPy-facing core package.

The source GDF inventories, tower and candidate coordinates, incident identifiers, point-level outcomes and viewshed rasters are not redistributed. Included CSVs contain directorate/year/method summaries only. They support arithmetic checking, not independent validation of location accuracy, the terrain surface or physical detection performance. See `DATA_AVAILABILITY.md` and `docs/VERIFICATION_SCOPE.md`.

The MIT licence covers the software and synthetic examples. It grants no rights to third-party GIS data. The public repository is [https://github.com/tyhatay/lookout-fire-history-verification](https://github.com/tyhatay/lookout-fire-history-verification). No publication DOI has been assigned. This repository accompanies the present study and is separate from the earlier lookout study.

Version 0.1.2 adds [study screening and execution details](docs/STUDY_EXECUTION_DETAILS.md) supporting the concise Methods description. The mathematical code, test suites, data and reported numerical results are unchanged.
