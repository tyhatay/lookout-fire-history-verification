"""Nonnegative weighted maximum-coverage utilities, with auditable bounds.

Rows are target-cell/event coverage signatures; columns are candidate sites.
Incidence is explicit confirmed binary coverage only. Unknown visibility must
be dealt with by the caller's documented scenario, not passed as code 2/NaN.
This module reads no GIS files and never writes an output by itself.
"""
from __future__ import annotations

import math
import time
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack


def pack_incidence(incidence: np.ndarray) -> np.ndarray:
    """Pack an explicit binary row-by-candidate matrix, NumPy big bit order."""
    a = np.asarray(incidence)
    if a.ndim != 2 or not np.all(np.isin(a, (0, 1))):
        raise ValueError('Incidence must be a two-dimensional explicit binary array; unknowns are not zeros.')
    return np.packbits(a.astype(np.uint8), axis=1, bitorder='big')


def _validated(patterns: np.ndarray, weights: np.ndarray, n_candidates: int):
    p = np.asarray(patterns)
    w = np.asarray(weights, dtype=np.float64)
    if not isinstance(n_candidates, (int, np.integer)) or n_candidates < 0:
        raise ValueError('n_candidates must be a nonnegative integer.')
    n = int(n_candidates)
    if p.dtype != np.uint8 or p.ndim != 2 or p.shape[1] != (n+7)//8:
        raise ValueError('Packed signatures must be uint8 with ceil(n_candidates/8) columns.')
    if w.ndim != 1 or len(w) != len(p) or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError('Weights must be finite, nonnegative, and match signature rows.')
    if n % 8 and len(p) and np.any(p[:, -1] & np.uint8((1 << (8-n % 8))-1)):
        raise ValueError('Unused packed padding bits must be zero.')
    return p, w, n


def _selection(selected: Iterable[int], n: int) -> np.ndarray:
    values = list(selected)
    if any(not isinstance(j,(int,np.integer)) or isinstance(j,(bool,np.bool_)) for j in values):
        raise ValueError('Candidate indices must be integers, not rounded values.')
    a = np.asarray(values, dtype=np.int64)
    if a.ndim != 1 or len(np.unique(a)) != len(a) or np.any(a < 0) or np.any(a >= n):
        raise ValueError('Selected candidate indices must be unique and inside the candidate set.')
    return a


def _k(K: int, n: int) -> int:
    if not isinstance(K, (int, np.integer)) or not 0 <= K <= n:
        raise ValueError('K must be an integer between zero and the candidate count.')
    return int(K)


def _order(candidate_ids: Sequence[str] | None, n: int) -> tuple[np.ndarray, list[str]]:
    ids = [f'{j:012d}' for j in range(n)] if candidate_ids is None else [str(s) for s in candidate_ids]
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError('candidate_ids must uniquely label all candidate columns.')
    return np.asarray(sorted(range(n), key=lambda j: ids[j]), dtype=np.int64), ids


def covered_rows(patterns: np.ndarray, n_candidates: int, selected: Iterable[int]) -> np.ndarray:
    p, _, n = _validated(patterns, np.zeros(len(patterns)), n_candidates)
    chosen = _selection(selected, n)
    mask = np.zeros((n+7)//8, dtype=np.uint8)
    for j in chosen:
        mask[j//8] |= np.uint8(1 << (7-j % 8))
    return np.any(p & mask, axis=1)


def coverage_value(patterns, weights, n_candidates, selected) -> float:
    p, w, n = _validated(patterns, weights, n_candidates)
    return float(w[covered_rows(p, n, selected)].sum(dtype=np.float64))


def group_signatures(packed_rows, weights, n_candidates: int) -> dict:
    """Exactly group identical incidence; return inverse to retain original IDs.

    This operation must be applied separately to area/KDE weights. It does not
    deduplicate events. The inverse/count arrays let callers retain each input
    row's event, class, year, region, or resampling-block membership.
    """
    p, w, n = _validated(packed_rows, weights, n_candidates)
    if not len(p):
        patterns = np.empty((0, p.shape[1]), np.uint8)
        inverse = np.empty(0, np.int64)
        counts = np.empty(0, np.int64)
    elif not p.shape[1]:
        patterns = np.empty((1, 0), np.uint8)
        inverse = np.zeros(len(p), np.int64)
        counts = np.asarray([len(p)], np.int64)
    else:
        patterns, inverse, counts = np.unique(p, axis=0, return_inverse=True, return_counts=True)
    grouped = np.bincount(inverse, weights=w, minlength=len(patterns)).astype(np.float64)
    return {'patterns':patterns, 'weights':grouped, 'inverse':inverse,
            'counts':counts, 'n_candidates':n}


def incidence_csc(patterns, n_candidates: int) -> csc_matrix:
    """Decode columnwise into sparse incidence without a dense rows x sites array."""
    p, _, n = _validated(patterns, np.zeros(len(patterns)), n_candidates)
    indices, starts = [], [0]
    for j in range(n):
        rows = np.flatnonzero((p[:, j//8] & np.uint8(1 << (7-j % 8))) != 0)
        indices.append(rows.astype(np.int32, copy=False))
        starts.append(starts[-1]+len(rows))
    ind = np.concatenate(indices) if indices else np.empty(0, np.int32)
    return csc_matrix((np.ones(len(ind), dtype=np.float64), ind, np.asarray(starts, np.int32)), shape=(len(p),n))


def _float_upper(value: float, total: float, n_terms: int = 1) -> float:
    # Practical roundoff allowance, not a formal interval-arithmetic certificate.
    eps = np.finfo(np.float64).eps
    operations = max(64,2*int(n_terms)+2)
    gamma = operations*eps/(1-operations*eps)
    slack = gamma*max(abs(total), 1.0)
    return float(np.nextafter(float(value)+slack, np.inf))


def _bound_from_sparse(inc, w, K, reference, full_pool_value):
    if K == 0:
        return 0.0
    covered = np.asarray(inc[:, reference].sum(axis=1)).ravel() > 0 if len(reference) else np.zeros(len(w),bool)
    value = float(w[covered].sum(dtype=np.float64))
    residual = w.copy()
    residual[covered] = 0
    marginals = np.asarray(inc.T @ residual).ravel()
    available = np.ones(inc.shape[1],bool)
    available[reference] = False
    choices = marginals[available]
    take = min(K,len(choices))
    top = float(np.partition(choices,len(choices)-take)[-take:].sum()) if take else 0.0
    return _float_upper(min(full_pool_value,value+top), float(w.sum()), len(w)+K)


def submodular_upper_bound(patterns, weights, n_candidates, K, reference=()) -> float:
    """Global OPT_K bound f(S)+top-K current outside-S marginals, capped at f(A).

    The K is not K-len(S): OPT_K is not required to contain the reference S.
    """
    p, w, n = _validated(patterns,weights,n_candidates)
    K = _k(K,n)
    chosen = _selection(reference,n)
    inc = incidence_csc(p,n)
    full = float(w[np.asarray(inc.sum(axis=1)).ravel()>0].sum())
    return _bound_from_sparse(inc,w,K,chosen,full)


def greedy_select(patterns, weights, n_candidates, K, candidate_ids=None) -> dict:
    p, w, n = _validated(patterns,weights,n_candidates)
    K = _k(K,n)
    order, ids = _order(candidate_ids,n)
    inc = incidence_csc(p,n)
    full = float(w[np.asarray(inc.sum(axis=1)).ravel()>0].sum())
    covered = np.zeros(len(w),bool)
    selected, gains, bounds = [], [], []
    for _ in range(K):
        bounds.append(_bound_from_sparse(inc,w,K,np.asarray(selected,np.int64),full))
        residual = w.copy()
        residual[covered] = 0
        marginals = np.asarray(inc.T @ residual).ravel()
        available = np.asarray([j for j in order if j not in selected],np.int64)
        j = int(available[np.argmax(marginals[available])])
        selected.append(j)
        gains.append(float(marginals[j]))
        covered[inc.indices[inc.indptr[j]:inc.indptr[j+1]]] = True
    value = float(w[covered].sum())
    bounds.append(_bound_from_sparse(inc,w,K,np.asarray(selected,np.int64),full))
    upper = min(bounds) if bounds else 0.0
    return {'selected_indices':selected, 'selected_candidate_ids':[ids[j] for j in selected],
            'value':value, 'global_upper_bound':upper, 'prefix_upper_bounds':bounds,
            'marginal_gains':gains, 'full_pool_value':full,
            'numerical_bound_type':'float64_with_explicit_roundoff_allowance',
            'candidate_count':n, 'group_count':len(w), 'incidence_nnz':int(inc.nnz)}


def brute_force_optimum(patterns, weights, n_candidates, K) -> dict:
    p,w,n = _validated(patterns,weights,n_candidates)
    K = _k(K,n)
    best, chosen = -math.inf, None
    for subset in combinations(range(n),K):
        value = coverage_value(p,w,n,subset)
        if value > best:
            best,chosen = value,subset
    return {'selected_indices':list(chosen), 'value':float(best)}


def solve_max_coverage(patterns, weights, n_candidates, K, *, time_limit_s=600.,
                       relative_gap=0.001, candidate_ids=None, max_model_nnz=None) -> dict:
    """Solve fixed-K maximum coverage and retain an independently recomputed LB.

    Greedy supplies a comparison lower bound; scipy.milp does not accept it as
    a warm start. Numeric model/solver bounds do not certify data quality.
    No extra location constraints are silently inserted.
    """
    start = time.monotonic()
    p,w,n = _validated(patterns,weights,n_candidates)
    K = _k(K,n)
    order,ids = _order(candidate_ids,n)
    greedy = greedy_select(p,w,n,K,ids)
    base = {'candidate_count':n,'input_group_count':len(w),'K':K,
            'scipy_version':scipy_version,'time_limit_s':float(time_limit_s),
            'relative_gap_target':float(relative_gap),
            'greedy_value':greedy['value'],'greedy_upper_bound':greedy['global_upper_bound'],
            'greedy_is_solver_warm_start':False,
            'numerical_bound_type':'float64_solver_and_submodular_bounds_not_formal_integer_certificate'}
    inc0 = incidence_csc(p,n)
    use = (w>0) & (np.asarray(inc0.sum(axis=1)).ravel()>0)
    if K==0 or not np.any(use) or K==n:
        value = greedy['value']
        base.update(status='trivial_exact', solver_status=0, solver_message='No search needed.',
            selected_indices=greedy['selected_indices'], selected_candidate_ids=greedy['selected_candidate_ids'],
            feasible_value=value, global_upper_bound=value, milp_upper_bound=None,
            absolute_gap=0., relative_gap=0., model_groups=int(use.sum()),
            model_variables=n+int(use.sum()), model_constraints=1+int(use.sum()), model_nnz=0,
            elapsed_seconds=time.monotonic()-start)
        return base
    inc = inc0[use,:][:,order].tocsc()
    ww = w[use]
    g = len(ww)
    nnz = int(inc.nnz)+g+n
    if max_model_nnz is not None and nnz > max_model_nnz:
        raise MemoryError(f'Model nnz {nnz} exceeds caller limit {max_model_nnz}; no MILP run.')
    scaling = 1_000_000.0/float(w.sum())
    # -A*x + y <= 0 and sum(x)=K. y continuous is sufficient at optimum.
    coverage = hstack((-inc,eye(g,format='csc')),format='csc')
    cardinality = csc_matrix((np.ones(n),(np.zeros(n,np.int32),np.arange(n))),shape=(1,n+g))
    matrix = vstack((coverage,cardinality),format='csc')
    # HiGHS' sparse backend expects platform-independent C-int indices.
    matrix.indices = matrix.indices.astype(np.int32,copy=False)
    matrix.indptr = matrix.indptr.astype(np.int32,copy=False)
    objective = np.r_[np.zeros(n),-ww*scaling]
    result = milp(objective,integrality=np.r_[np.ones(n),np.zeros(g)],
        bounds=Bounds(np.zeros(n+g),np.ones(n+g)),
        constraints=LinearConstraint(matrix,np.r_[np.full(g,-np.inf),K],np.r_[np.zeros(g),K]),
        options={'time_limit':float(time_limit_s),'mip_rel_gap':float(relative_gap),'presolve':True})
    if result.status not in (0,1):
        raise RuntimeError(f'Solver reported an unexpected failure despite a known feasible greedy layout: {result.message}')
    chosen = greedy['selected_indices']
    value = greedy['value']
    incumbent = None
    if result.x is not None:
        x = result.x[:n]
        if np.max(np.abs(x-np.rint(x)),initial=0) > 1e-5:
            raise RuntimeError('Solver returned nonintegral incumbent candidate vector.')
        candidate = sorted(int(order[j]) for j in np.flatnonzero(x>0.5))
        if len(candidate) != K:
            raise RuntimeError('Solver incumbent does not select exactly K candidates.')
        incumbent = coverage_value(p,w,n,candidate)
        if incumbent > value:
            chosen,value = candidate,incumbent
    dual = getattr(result,'mip_dual_bound',None)
    mip_upper = _float_upper(-float(dual)/scaling,float(w.sum()),len(w)+K) if dual is not None and np.isfinite(dual) else None
    upper = greedy['global_upper_bound'] if mip_upper is None else min(greedy['global_upper_bound'],mip_upper)
    if upper+1e-8*max(1.,float(w.sum())) < value:
        raise RuntimeError('Numerical upper bound lies materially below verified feasible value.')
    upper = max(upper,value)
    gap = upper-value
    raw_gap = getattr(result,'mip_gap',None)
    raw_gap = float(raw_gap) if raw_gap is not None and np.isfinite(raw_gap) else None
    base.update(status='solver_finished' if result.status==0 else 'solver_stopped_with_bounded_solution',
        solver_status=int(result.status),solver_message=str(result.message),
        selected_indices=chosen, selected_candidate_ids=[ids[j] for j in chosen],
        feasible_value=value,global_upper_bound=upper,milp_upper_bound=mip_upper,
        milp_incumbent_recounted_value=incumbent,
        raw_mip_gap=raw_gap,
        mip_node_count=None if getattr(result,'mip_node_count',None) is None else int(result.mip_node_count),
        absolute_gap=gap,relative_gap=(gap/abs(upper) if upper else 0.),
        model_groups=g, model_variables=n+g, model_constraints=g+1,model_nnz=nnz,
        objective_scaling=scaling,elapsed_seconds=time.monotonic()-start)
    return base
