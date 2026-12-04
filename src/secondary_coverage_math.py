"""Nonnegative KDE coverage with an exact-K conservative extra-area floor.

This new module leaves the closed coverage_math module unchanged. All inputs
are existing residual-forest coverage signatures; baseline hectares must not
be included in area_weights_ha. No GIS files or outcomes are read or written.

The model uses binary candidate x and continuous 0 <= y <= 1 with y <= A*x.
For every feasible x,y, replace y by the actual coverage OR of x: uncovered y
is already forced to zero, and covered y can be increased to one. Both the
nonnegative KDE objective and the >= area floor are preserved or improved.
Thus the optimum equals actual constrained coverage, including zero KDE
weights, without extra binary y or lower-linking constraints. Returned x is
always independently recounted against the integer-cell floor.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

from decimal import Decimal, ROUND_CEILING, localcontext
import time
from unittest.mock import patch

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack

import coverage_math as cm


def area_floor(epsilon, area_upper_bound_ha, cell_area_ha=.09):
    """Ceil the persisted decimal rule exactly; never subtract a tolerance.

    Decimal(str(value)) prevents binary products such as .3*9/.09 from
    spuriously becoming 30.000000000000004. An explicitly outward upper
    bound just above a cell boundary is retained and can legitimately add a
    required cell. This is separate from reconstructing known cell weights.
    """
    values = [float(epsilon), float(area_upper_bound_ha), float(cell_area_ha)]
    if not np.isfinite(values).all() or not 0 <= values[0] <= 1 or values[1] < 0 or values[2] <= 0:
        raise ValueError('epsilon must be in [0,1]; area upper bound nonnegative and cell area positive; all finite.')
    with localcontext() as context:
        context.prec = 60
        eps = Decimal(str(epsilon))
        upper = Decimal(str(area_upper_bound_ha))
        cell = Decimal(str(cell_area_ha))
        raw = (Decimal(1) - eps) * upper
        cells = int((raw / cell).to_integral_value(rounding=ROUND_CEILING))
        rounded = Decimal(cells) * cell
        return dict(
            epsilon=float(eps), area_endpoint_upper_bound_ha=float(upper),
            cell_area_ha=float(cell), area_floor_cells=cells,
            area_floor_ha=float(rounded), unrounded_area_floor_ha=float(raw),
            unrounded_area_floor_ha_decimal=str(raw),
            area_floor_rounding_excess_ha=float(rounded - raw),
            area_floor_rounding_rule='Decimal(str(U))*(1-Decimal(str(epsilon)))/Decimal(str(cell_area)); ROUND_CEILING; no tolerance subtraction',
        )


def _serial_milp(*args, **kwargs):
    options = dict(kwargs.pop('options', {}) or {})
    options.update(threads=1, parallel=False, random_seed=0)
    return milp(*args, options=options, **kwargs)


def _area_cells(weights_ha, count, cell_area_ha):
    weights = np.asarray(weights_ha, dtype=np.float64)
    if weights.ndim != 1 or len(weights) != count or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('area_weights_ha must be finite nonnegative extra-area weights matching signature rows.')
    floating_cells = weights / cell_area_ha
    rounded = np.rint(floating_cells)
    tolerance = np.maximum(1e-9, 32 * np.finfo(np.float64).eps * np.maximum(1, np.abs(floating_cells)))
    if np.any(np.abs(floating_cells - rounded) > tolerance):
        raise ValueError('Area weights are not integer multiples of the declared cell area.')
    if np.any(rounded >= np.iinfo(np.int64).max):
        raise ValueError('Area cell counts exceed int64 capacity.')
    cells = rounded.astype(np.int64)
    if sum(int(v) for v in cells) >= np.iinfo(np.int64).max:
        raise ValueError('Total area cell count exceeds int64 capacity.')
    return cells, float(np.max(np.abs(floating_cells - rounded), initial=0))


def solve_epsilon_coverage(
    patterns, kde_weights, area_weights_ha, n_candidates, K, *,
    epsilon, area_upper_bound_ha, area_reference,
    time_limit_s=600., relative_gap=.001, candidate_ids=None,
    max_model_nnz=1_000_000, cell_area_ha=.09,
):
    """Maximise KDE extra mass subject to an exact-K integer-cell area floor.

    area_reference is the frozen same-K AREA selected-index list. It must
    itself meet ceil((1-epsilon)*AREA_upper_bound/cell_area); otherwise the
    function reports area_endpoint_not_certified without running a MILP.
    This does not claim the actual constrained problem is infeasible. A floor
    above full-pool area is separately proved infeasible by geometry alone.

    The AREA layout supplies a known feasible lower bound on interruption.
    A feasible unconstrained greedy layout may improve that lower bound;
    neither layout is a solver warm start. No result-dependent retry occurs.
    Ordinary maximum-coverage endpoints are delegated to the old cm solver
    when the area floor is zero; no endpoint solver is reimplemented here.
    """
    start = time.monotonic()
    p, q, n = cm._validated(patterns, kde_weights, n_candidates)
    K = cm._k(K, n)
    order, ids = cm._order(candidate_ids, n)
    reference = cm._selection(area_reference, n)
    if len(reference) != K:
        raise ValueError('area_reference must select exactly K unique candidates.')
    if not np.isfinite(time_limit_s) or time_limit_s < 0 or not np.isfinite(relative_gap) or relative_gap < 0:
        raise ValueError('Solver time limit and relative gap must be finite and nonnegative.')
    if max_model_nnz is not None and (not isinstance(max_model_nnz, (int, np.integer)) or max_model_nnz < 0):
        raise ValueError('max_model_nnz must be a nonnegative integer or None.')
    floor = area_floor(epsilon, area_upper_bound_ha, cell_area_ha)
    cells, cell_error = _area_cells(area_weights_ha, len(p), cell_area_ha)
    required = floor['area_floor_cells']
    ref_covered = cm.covered_rows(p, n, reference)
    ref_cells = int(cells[ref_covered].sum())
    ref_q = float(q[ref_covered].sum())
    # Only the endpoint bound consistency check has a float summation tolerance;
    # all final area feasibility decisions are exact integer comparisons.
    reference_ha = ref_cells * cell_area_ha
    consistency_tol = 64 * np.finfo(float).eps * max(1., abs(reference_ha), abs(area_upper_bound_ha))
    if reference_ha > area_upper_bound_ha + consistency_tol:
        raise ValueError('AREA upper bound lies below the recounted frozen AREA reference.')
    inc0 = cm.incidence_csc(p, n)
    reachable = np.asarray(inc0.sum(axis=1)).ravel() > 0
    full_pool_cells = int(cells[reachable].sum())
    base = dict(
        **floor, candidate_count=n, input_group_count=len(q), K=K,
        objective_units='extra_whole_forest_training_KDE_mass',
        area_reference_indices=[int(j) for j in reference],
        area_reference_candidate_ids=[ids[j] for j in reference],
        area_reference_cells=ref_cells, area_reference_ha=reference_ha,
        area_reference_KDE_value=ref_q, full_pool_area_cells=full_pool_cells,
        area_weights_reconstructed_cell_maximum_error=cell_error,
        area_feasibility_tolerance_cells=0,
        area_reference_certifies_floor=bool(ref_cells >= required),
        scipy_version=scipy_version, time_limit_s=float(time_limit_s),
        relative_gap_target=float(relative_gap),
        highs_options={'threads': 1, 'parallel': False, 'random_seed': 0},
        numerical_bound_type='float64_solver_and_submodular_bounds_not_formal_integer_certificate',
        coverage_formulation='binary x; continuous 0<=y<=1; y<=A*x; nonnegative KDE and >=area floor',
        area_reference_is_solver_warm_start=False,
    )

    def finish_no_solution(status, message, proven_infeasible=False):
        return dict(base, status=status, solver_status=None, solver_message=message,
                    feasible=False, proven_infeasible=proven_infeasible,
                    selected_indices=[], selected_candidate_ids=[], feasible_value=None,
                    global_upper_bound=None, milp_upper_bound=None,
                    absolute_gap=None, relative_gap=None, area_value_cells=None,
                    area_value_ha=None, area_floor_slack_cells=None,
                    model_groups=0, model_variables=0, model_constraints=0,
                    model_nnz=0, elapsed_seconds=time.monotonic() - start)

    if required > full_pool_cells:
        return finish_no_solution('infeasible_full_pool_area',
                                  'Required area exceeds even the full candidate-pool union.', True)
    if ref_cells < required:
        return finish_no_solution('area_endpoint_not_certified',
                                  'Frozen AREA lower bound does not certify the conservative rounded floor; not a proof of true infeasibility.')

    def recount(chosen):
        covered = cm.covered_rows(p, n, chosen)
        actual_cells = int(cells[covered].sum())
        if actual_cells < required:
            raise ArithmeticError(f'Recounted selected layout violates integer area floor: {actual_cells} < {required}.')
        return float(q[covered].sum()), actual_cells

    def add_feasibility(answer):
        value, actual_cells = recount(answer['selected_indices'])
        if not np.isclose(value, answer['feasible_value'], rtol=1e-12, atol=1e-14):
            raise ArithmeticError('Reported KDE feasible value differs from direct coverage recount.')
        answer.update(feasible=True, proven_infeasible=False,
                      area_value_cells=actual_cells, area_value_ha=actual_cells * cell_area_ha,
                      area_floor_slack_cells=actual_cells - required,
                      actual_area_loss_relative_to_upper=(1 - actual_cells * cell_area_ha / area_upper_bound_ha
                                                          if area_upper_bound_ha else None))
        answer['elapsed_seconds'] = time.monotonic() - start
        return answer

    if required == 0:
        with patch.object(cm, 'milp', _serial_milp):
            endpoint = cm.solve_max_coverage(
                p, q, n, K, time_limit_s=time_limit_s, relative_gap=relative_gap,
                candidate_ids=ids, max_model_nnz=max_model_nnz,
            )
        return add_feasibility(dict(base, **endpoint,
                                    endpoint_delegated_to='coverage_math.solve_max_coverage',
                                    selected_layout_source='unconstrained_endpoint'))

    greedy = cm.greedy_select(p, q, n, K, ids)
    greedy_cells = int(cells[cm.covered_rows(p, n, greedy['selected_indices'])].sum())
    chosen = [int(j) for j in reference]
    value = ref_q
    chosen_source = 'frozen_AREA_reference'
    if greedy_cells >= required and greedy['value'] > value:
        chosen, value = greedy['selected_indices'], greedy['value']
        chosen_source = 'feasible_unconstrained_greedy'
    base.update(unconstrained_greedy_value=greedy['value'],
                unconstrained_greedy_upper_bound=greedy['global_upper_bound'],
                unconstrained_greedy_area_cells=greedy_cells,
                greedy_is_solver_warm_start=False)
    if K == 0 or K == n or not np.any(q[reachable] > 0):
        return add_feasibility(dict(
            base, status='trivial_exact', solver_status=0, solver_message='No search needed.',
            selected_indices=chosen, selected_candidate_ids=[ids[j] for j in chosen],
            selected_layout_source=chosen_source, feasible_value=value,
            global_upper_bound=value, milp_upper_bound=None, absolute_gap=0., relative_gap=0.,
            model_groups=0, model_variables=0, model_constraints=0, model_nnz=0,
        ))
    use = reachable & ((q > 0) | (cells > 0))
    inc = inc0[use, :][:, order].tocsc()
    qq, aa = q[use], cells[use]
    groups = len(qq)
    nnz = int(inc.nnz) + groups + n + int(np.count_nonzero(aa))
    if max_model_nnz is not None and nnz > max_model_nnz:
        raise MemoryError(f'Model nnz {nnz} exceeds caller limit {max_model_nnz}; no MILP run.')
    scaling = 1_000_000. / float(q.sum())
    coverage = hstack((-inc, eye(groups, format='csc')), format='csc')
    cardinality = csc_matrix((np.ones(n), (np.zeros(n, np.int32), np.arange(n))), shape=(1, n + groups))
    area_row = hstack((csc_matrix((1, n)), csc_matrix(aa.reshape(1, -1))), format='csc')
    matrix = vstack((coverage, cardinality, area_row), format='csc')
    matrix.eliminate_zeros()
    if matrix.nnz != nnz:
        raise ArithmeticError('Sparse model nonzero count differs from its pre-solve budget.')
    matrix.indices = matrix.indices.astype(np.int32, copy=False)
    matrix.indptr = matrix.indptr.astype(np.int32, copy=False)
    objective = np.r_[np.zeros(n), -qq * scaling]
    result = _serial_milp(
        objective, integrality=np.r_[np.ones(n), np.zeros(groups)],
        bounds=Bounds(np.zeros(n + groups), np.ones(n + groups)),
        constraints=LinearConstraint(matrix, np.r_[np.full(groups, -np.inf), K, required],
                                     np.r_[np.zeros(groups), K, np.inf]),
        options={'time_limit': float(time_limit_s), 'mip_rel_gap': float(relative_gap), 'presolve': True},
    )
    if result.status not in (0, 1):
        raise RuntimeError(f'Solver failure despite a recounted feasible frozen AREA reference: {result.message}')
    incumbent = None
    incumbent_cells = None
    if result.x is not None:
        x = result.x[:n]
        if not np.isfinite(x).all() or np.max(np.abs(x - np.rint(x)), initial=0) > 1e-5:
            raise ArithmeticError('Solver returned nonintegral/nonfinite candidate decisions.')
        candidate = sorted(int(order[j]) for j in np.flatnonzero(x > .5))
        if len(candidate) != K:
            raise ArithmeticError('Solver incumbent does not select exactly K candidates.')
        incumbent, incumbent_cells = recount(candidate)
        if incumbent > value:
            chosen, value, chosen_source = candidate, incumbent, 'MILP_incumbent'
    dual = getattr(result, 'mip_dual_bound', None)
    # SciPy minimises -scaled KDE: its lower/dual bound becomes an upper
    # bound on maximum KDE after negating and undoing the scaling.
    mip_upper = cm._float_upper(-float(dual) / scaling, float(q.sum()), len(q) + K) if dual is not None and np.isfinite(dual) else None
    upper = greedy['global_upper_bound'] if mip_upper is None else min(greedy['global_upper_bound'], mip_upper)
    if upper + 1e-8 * max(1., float(q.sum())) < value:
        raise ArithmeticError('Numerical KDE upper bound lies materially below the recounted feasible value.')
    upper = max(upper, value)
    raw_gap = getattr(result, 'mip_gap', None)
    raw_gap = float(raw_gap) if raw_gap is not None and np.isfinite(raw_gap) else None
    return add_feasibility(dict(
        base, status='solver_finished' if result.status == 0 else 'solver_stopped_with_bounded_solution',
        solver_status=int(result.status), solver_message=str(result.message),
        selected_indices=chosen, selected_candidate_ids=[ids[j] for j in chosen],
        selected_layout_source=chosen_source, feasible_value=float(value),
        global_upper_bound=upper, milp_upper_bound=mip_upper,
        absolute_gap=upper - value, relative_gap=(upper - value) / abs(upper) if upper else 0.,
        milp_incumbent_recounted_value=incumbent, milp_incumbent_recounted_area_cells=incumbent_cells,
        raw_mip_gap=raw_gap,
        mip_node_count=None if getattr(result, 'mip_node_count', None) is None else int(result.mip_node_count),
        model_groups=groups, model_variables=n + groups, model_constraints=groups + 2,
        model_nnz=nnz, objective_scaling=scaling,
    ))
