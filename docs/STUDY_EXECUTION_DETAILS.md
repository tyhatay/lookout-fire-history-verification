# Candidate screening and solver execution details

These details accompany the concise candidate and numerical-solution descriptions in Methods §§2.3 and 2.5. They document the closed study workflow. Reading this file does not provide the restricted GIS inputs, regenerate the candidate catalogue, or rerun the private native-HiGHS refinement workflow.

## Candidate representatives

Within each directorate and 10 × 10 km sampling cell, eligible peaks were ordered by decreasing elevation, then increasing slope, road distance and screening-grid x and y indices. The first point at each road threshold (50, 100, 200 and 500 m) contributed to the base catalogue; visibility gain did not determine this ranking. The present comparison retained new candidates within 200 m of roads, while keeping all existing positions.

Candidate eligibility was defined on the 90 m screening grid by elevation ≥30 m, slope ≤20°, a local maximum in a 7 × 7 neighbourhood and elevation ≥3 m above the mean in an 11 × 11 neighbourhood, with at most one missing cell in that mean. These thresholds and the present 200 m road screen remain specified in the manuscript. Existing lookouts were retained independently of that screen.

## Road-extract classes

Road distances used regional Universal Transverse Mercator (UTM) projections and the OpenStreetMap (OSM) extract. Eligible extract classes were primary, secondary, tertiary, unclassified, residential, living_street, service, road, track and track_grade1–track_grade5. The grade classes are supplied extract labels. Bridge- and tunnel-flagged features were excluded.

The track_grade labels are derived labels in the supplied extract, not separate standard OSM highway tags. The screen represents proximity to mapped roads; it does not establish passability, travel time or operational accessibility.

## Solver execution and refinement

Initial models used HiGHS through SciPy 1.16.3 (Huangfu & Hall 2018; Virtanen et al. 2020), with 600 s, one thread and a 0.001 relative-gap target. Without an incumbent, area-constrained cases retained the prechecked AREA layout. The 47 layouts exceeding the gap target were subsequently refined with a 3,600 s limit and feasible warm starts, using the same model, inputs and gap target through a version-pinned native HiGHS interface. Refinement followed the initial evaluation; final layouts were selected using the training objective under a fixed tie rule, with no selection on test performance. Feasible values, upper bounds, termination status and model dimensions were recorded for both stages; remaining time-limited solutions retained their reported gaps.

The public mathematical modules retain their original code and hashes. They expose the portable SciPy-facing core, not the complete private GIS or version-pinned native-interface orchestration. The release does not claim to reproduce native warm starts from the aggregate tables. Solver gaps bound the specified training objective; they do not bound subsequent-record advantages or quantify uncertainty in source data.
