"""Tiny exhaustive tests only; never read GIS or write historical artifacts."""
from __future__ import annotations

from itertools import combinations
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

import coverage_math as cm
import secondary_coverage_math as secondary


def enumerate_layouts(incidence, q, cells, K, floor):
    answers = []
    for selected in combinations(range(incidence.shape[1]), K):
        covered = incidence[:, selected].any(axis=1) if selected else np.zeros(len(q), bool)
        area = int(cells[covered].sum())
        if area >= floor:
            answers.append((float(q[covered].sum()), selected, area))
    return answers


class SecondaryCoverageMathTests(unittest.TestCase):
    def solve(self, incidence, q, cells, K, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected')
            return secondary.solve_epsilon_coverage(
                cm.pack_incidence(incidence), np.asarray(q, float), np.asarray(cells) * .09,
                incidence.shape[1], K, time_limit_s=20, relative_gap=0, **kwargs)

    def test_decimal_floor_exact_multiple_and_outward_bound(self):
        self.assertEqual(secondary.area_floor(.7, 9.)['area_floor_cells'], 30)
        self.assertEqual(secondary.area_floor(0., .9)['area_floor_cells'], 10)
        self.assertEqual(secondary.area_floor(0., .9000000000000001)['area_floor_cells'], 11)
        value = secondary.area_floor(.01, 100.)
        self.assertEqual(value['area_floor_cells'], 1100)
        self.assertGreaterEqual(value['area_floor_rounding_excess_ha'], 0)
        self.assertLess(value['area_floor_rounding_excess_ha'], .09)

    def test_exhaustive_small_constrained_optima_and_bound_signs(self):
        rng = np.random.default_rng(324)
        for trial in range(6):
            incidence = (rng.random((8, 5)) < .4).astype(np.uint8)
            incidence[-1] = 0  # unreachable forest mass is preserved, never counted
            cells = rng.integers(1, 8, size=8)
            q = rng.random(8)
            q[::3] = 0
            for K in [1, 2, 3]:
                layouts = enumerate_layouts(incidence, q, cells, K, 0)
                area_best = max(layouts, key=lambda x: x[2])
                upper = area_best[2] * .09
                for epsilon in [.01, .2, .5]:
                    floor = secondary.area_floor(epsilon, upper)['area_floor_cells']
                    exact = max(v[0] for v in layouts if v[2] >= floor)
                    answer = self.solve(incidence, q, cells, K, epsilon=epsilon,
                                        area_upper_bound_ha=upper, area_reference=area_best[1],
                                        candidate_ids=['E', 'C', 'D', 'A', 'B'])
                    self.assertTrue(answer['feasible'], (trial, K, epsilon, answer))
                    self.assertEqual(answer['solver_status'], 0)
                    self.assertAlmostEqual(answer['feasible_value'], exact, places=10)
                    self.assertGreaterEqual(answer['global_upper_bound'] + 1e-10, exact)
                    self.assertGreaterEqual(answer['milp_upper_bound'] + 1e-10, exact)
                    self.assertGreaterEqual(answer['area_value_cells'], floor)
                    self.assertEqual(len(set(answer['selected_indices'])), K)
                    self.assertEqual(answer['model_constraints'], answer['model_groups'] + 2)
                    json.dumps(answer, allow_nan=False)

    def test_zero_KDE_groups_must_supply_area_and_true_coverage(self):
        incidence = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]], np.uint8)
        cells = np.asarray([10, 9, 1])
        q = np.asarray([0., 0., 1.])
        answer = self.solve(incidence, q, cells, 2, epsilon=.1,
                            area_upper_bound_ha=19 * .09, area_reference=[0, 1])
        self.assertEqual(answer['area_floor_cells'], 18)
        self.assertEqual(set(answer['selected_indices']), {0, 1})
        self.assertEqual(answer['feasible_value'], 0.)
        self.assertEqual(answer['area_value_cells'], 19)

    def test_all_zero_KDE_has_certified_feasible_exact_zero(self):
        incidence = np.eye(3, dtype=np.uint8)
        answer = self.solve(incidence, np.zeros(3), np.asarray([6, 5, 1]), 2,
                            epsilon=.1, area_upper_bound_ha=11 * .09, area_reference=[0, 1])
        self.assertTrue(answer['feasible'])
        self.assertEqual(answer['feasible_value'], answer['global_upper_bound'])
        self.assertEqual(answer['global_upper_bound'], 0.)
        self.assertGreaterEqual(answer['area_value_cells'], answer['area_floor_cells'])

    def test_unreachable_floor_has_geometric_infeasibility_certificate(self):
        incidence = np.zeros((2, 3), dtype=np.uint8)
        answer = self.solve(incidence, [1., 0.], np.asarray([5, 5]), 1,
                            epsilon=0., area_upper_bound_ha=.09, area_reference=[0])
        self.assertEqual(answer['status'], 'infeasible_full_pool_area')
        self.assertFalse(answer['feasible'])
        self.assertTrue(answer['proven_infeasible'])
        self.assertIsNone(answer['feasible_value'])

    def test_uncertified_reference_is_not_claimed_infeasible(self):
        incidence = np.eye(3, dtype=np.uint8)
        answer = self.solve(incidence, [1., 2., 3.], np.asarray([4, 3, 3]), 1,
                            epsilon=0., area_upper_bound_ha=.45, area_reference=[0])
        self.assertEqual(answer['status'], 'area_endpoint_not_certified')
        self.assertFalse(answer['feasible'])
        self.assertFalse(answer['proven_infeasible'])
        self.assertEqual(answer['model_nnz'], 0)

    def test_zero_floor_delegates_old_endpoint(self):
        incidence = np.eye(3, dtype=np.uint8)
        with patch.object(cm, 'solve_max_coverage', wraps=cm.solve_max_coverage) as endpoint:
            answer = self.solve(incidence, [1., 3., 2.], np.asarray([4, 3, 2]), 1,
                                epsilon=1., area_upper_bound_ha=.36, area_reference=[0])
        endpoint.assert_called_once()
        self.assertEqual(answer['feasible_value'], 3.)
        self.assertEqual(answer['area_floor_cells'], 0)

    def test_time_limit_without_incumbent_keeps_frozen_AREA_lower_bound(self):
        incidence = np.eye(3, dtype=np.uint8)
        fake = SimpleNamespace(status=1, message='time limit', x=None,
                               mip_dual_bound=-1_000_000., mip_gap=None, mip_node_count=0)
        with patch.object(secondary, 'milp', return_value=fake):
            answer = self.solve(incidence, [1., 2., 9.], np.asarray([10, 9, 1]), 1,
                                epsilon=.1, area_upper_bound_ha=.9, area_reference=[0])
        self.assertTrue(answer['feasible'])
        self.assertEqual(answer['solver_status'], 1)
        self.assertEqual(answer['selected_indices'], [0])
        self.assertEqual(answer['feasible_value'], 1.)
        self.assertGreaterEqual(answer['global_upper_bound'], answer['feasible_value'])

    def test_invalid_solver_area_incumbent_is_fatal(self):
        incidence = np.eye(3, dtype=np.uint8)
        fake = SimpleNamespace(status=0, message='bad solver', x=np.asarray([0., 0., 1., 0., 0., 1.]),
                               mip_dual_bound=-1_000_000., mip_gap=0., mip_node_count=0)
        with patch.object(secondary, 'milp', return_value=fake):
            with self.assertRaises(ArithmeticError):
                self.solve(incidence, [1., 2., 9.], np.asarray([10, 9, 1]), 1,
                           epsilon=.1, area_upper_bound_ha=.9, area_reference=[0])

    def test_memory_budget_and_noncell_area_rejected_before_MILP(self):
        incidence = np.eye(3, dtype=np.uint8)
        with patch.object(secondary, 'milp') as solver:
            with self.assertRaises(MemoryError):
                self.solve(incidence, [1., 2., 3.], np.asarray([3, 2, 1]), 1,
                           epsilon=.1, area_upper_bound_ha=.27, area_reference=[0], max_model_nnz=1)
            solver.assert_not_called()
        with self.assertRaises(ValueError):
            secondary.solve_epsilon_coverage(cm.pack_incidence(incidence), np.ones(3),
                                            [.1, .18, .09], 3, 1, epsilon=.1,
                                            area_upper_bound_ha=.27, area_reference=[0])

    def test_empty_and_exact_all_candidate_cases(self):
        empty = np.empty((0, 0), np.uint8)
        answer = self.solve(empty, [], np.asarray([], np.int64), 0,
                            epsilon=.1, area_upper_bound_ha=0., area_reference=[])
        self.assertEqual(answer['feasible_value'], 0.)
        self.assertEqual(answer['selected_indices'], [])
        incidence = np.eye(3, dtype=np.uint8)
        answer = self.solve(incidence, [1., 2., 3.], np.asarray([3, 2, 1]), 3,
                            epsilon=.1, area_upper_bound_ha=.54, area_reference=[0, 1, 2])
        self.assertEqual(answer['status'], 'trivial_exact')
        self.assertEqual(answer['feasible_value'], 6.)
        self.assertEqual(answer['area_value_cells'], 6)
