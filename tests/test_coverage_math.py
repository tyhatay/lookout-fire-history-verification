"""Synthetic, exhaustive correctness checks; no restricted GIS inputs read."""
from __future__ import annotations

from datetime import datetime
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys
import time
import unittest

import numpy as np
import scipy

from coverage_math import (pack_incidence, group_signatures, coverage_value,
    covered_rows, incidence_csc, greedy_select, submodular_upper_bound,
    brute_force_optimum, solve_max_coverage)


def all_subsets(n):
    return [s for k in range(n+1) for s in combinations(range(n),k)]


class CoverageMathTests(unittest.TestCase):
    def setUp(self):
        self.a = np.asarray([
            [1,0,0,0,1], [1,0,0,0,1], [0,1,0,0,0], [0,1,1,0,0],
            [0,0,1,0,0], [0,0,0,1,1], [0,0,0,1,1], [0,0,0,0,0],
            [1,1,0,0,0], [0,0,1,1,0], [0,0,0,0,1]],dtype=np.uint8)
        self.w = np.asarray([3,7,1,4,2,8,1,6,4,3,2],dtype=float)
        self.p = pack_incidence(self.a)

    def test_grouping_preserves_every_layout_value(self):
        g = group_signatures(self.p,self.w,5)
        np.testing.assert_array_equal(g['patterns'][g['inverse']], self.p)
        self.assertEqual(int(g['counts'].sum()),len(self.a))
        self.assertEqual(float(g['weights'].sum()),float(self.w.sum()))
        for subset in all_subsets(5):
            direct = float(self.w[self.a[:,subset].any(axis=1) if subset else np.zeros(len(self.w),bool)].sum())
            self.assertEqual(coverage_value(self.p,self.w,5,subset),direct)
            self.assertEqual(coverage_value(g['patterns'],g['weights'],5,subset),direct)

    def test_fixed_baseline_extraction_equivalence_every_layout(self):
        baseline = np.asarray([1,0,1,0,0,0,0,1,0,0,1],dtype=bool)
        base_value = float(self.w[baseline].sum())
        p = pack_incidence(self.a[~baseline])
        w = self.w[~baseline]
        for subset in all_subsets(5):
            new = self.a[:,subset].any(axis=1) if subset else np.zeros(len(self.w),bool)
            extra = float(self.w[baseline|new].sum())-base_value
            self.assertEqual(extra,coverage_value(p,w,5,subset))

    def test_upper_bound_for_every_reference_and_K(self):
        for k in range(6):
            opt = brute_force_optimum(self.p,self.w,5,k)['value']
            for reference in all_subsets(5):
                ub = submodular_upper_bound(self.p,self.w,5,k,reference)
                self.assertGreaterEqual(ub+1e-10,opt,(k,reference,ub,opt))

    def test_global_bound_does_not_use_remaining_budget(self):
        a = np.eye(3,dtype=np.uint8)
        w = np.asarray([10.,9.,8.])
        p = pack_incidence(a)
        true_opt = 19.
        reference = [1,2]
        wrong_remaining_budget_bound = coverage_value(p,w,3,reference)
        self.assertLess(wrong_remaining_budget_bound,true_opt)
        self.assertGreaterEqual(submodular_upper_bound(p,w,3,2,reference),true_opt)

    def test_submodularity_all_nested_subsets(self):
        sets = all_subsets(5)
        values = {s:coverage_value(self.p,self.w,5,s) for s in sets}
        for a in sets:
            for b in sets:
                if not set(a) <= set(b): continue
                self.assertLessEqual(values[a],values[b])
                for j in set(range(5))-set(b):
                    da = coverage_value(self.p,self.w,5,(*a,j))-values[a]
                    db = coverage_value(self.p,self.w,5,(*b,j))-values[b]
                    self.assertGreaterEqual(da,db)

    def test_greedy_and_bruteforce_and_bounds_agree_on_inequalities(self):
        for k in range(6):
            g = greedy_select(self.p,self.w,5,k)
            opt = brute_force_optimum(self.p,self.w,5,k)['value']
            self.assertEqual(len(g['selected_indices']),k)
            self.assertLessEqual(g['value'],opt)
            self.assertGreaterEqual(g['global_upper_bound']+1e-10,opt)
            if k:
                self.assertGreaterEqual(g['value']+1e-10,(1-(1-1/k)**k)*opt)

    def test_greedy_ties_follow_candidate_ids(self):
        p = pack_incidence(np.eye(4,dtype=np.uint8))
        g = greedy_select(p,np.ones(4),4,2,candidate_ids=['D','B','A','C'])
        self.assertEqual(g['selected_candidate_ids'],['A','B'])

    def test_sparse_and_packed_match(self):
        np.testing.assert_array_equal(incidence_csc(self.p,5).toarray(),self.a)
        for subset in all_subsets(5):
            expected = self.a[:,subset].any(axis=1) if subset else np.zeros(len(self.w),bool)
            np.testing.assert_array_equal(covered_rows(self.p,5,subset),expected)

    def test_same_signature_keeps_two_events_not_one(self):
        # Different physical identities are not deduplicated by the grouping.
        p = pack_incidence(np.asarray([[1,0],[1,0]],np.uint8))
        grouped = group_signatures(p,np.ones(2),2)
        self.assertEqual(len(grouped['patterns']),1)
        self.assertEqual(grouped['weights'][0],2.)
        self.assertEqual(grouped['counts'][0],2)
        self.assertEqual(coverage_value(grouped['patterns'],grouped['weights'],2,[0]),2.)

    def test_unknown_negative_nonfinite_and_bad_padding_rejected(self):
        for value in (2.,np.nan,-1.):
            with self.assertRaises(ValueError): pack_incidence(np.asarray([[0,value]]))
        for bad in (np.asarray([-1.]*len(self.w)),np.full(len(self.w),np.nan)):
            with self.assertRaises(ValueError): group_signatures(self.p,bad,5)
        bad = self.p.copy()
        bad[0,-1] |= 1
        with self.assertRaises(ValueError): group_signatures(bad,self.w,5)
        with self.assertRaises(ValueError): coverage_value(self.p,self.w,5,[0,0])
        with self.assertRaises(ValueError): coverage_value(self.p,self.w,5,[0.9])
        with self.assertRaises(ValueError): greedy_select(self.p,self.w,5,6)

    def test_empty_zero_and_unreachable_cases(self):
        p = np.empty((0,1),np.uint8)
        r = solve_max_coverage(p,np.empty(0),3,2)
        self.assertEqual(r['feasible_value'],0.)
        self.assertEqual(r['global_upper_bound'],0.)
        self.assertEqual(len(r['selected_indices']),2)
        g = group_signatures(np.empty((3,0),np.uint8),np.asarray([1.,2.,3.]),0)
        self.assertEqual(g['weights'][0],6.)
        self.assertEqual(solve_max_coverage(g['patterns'],g['weights'],0,0)['feasible_value'],0.)
        r = solve_max_coverage(np.zeros((3,1),np.uint8),np.ones(3),4,2)
        self.assertEqual(r['global_upper_bound'],0.)
        r = solve_max_coverage(self.p,np.zeros(len(self.w)),5,3)
        self.assertEqual(r['feasible_value'],0.)

    def test_milp_maximization_signs_and_recount(self):
        grouped = group_signatures(self.p,self.w,5)
        for k in (1,2,3):
            answer = solve_max_coverage(grouped['patterns'],grouped['weights'],5,k,time_limit_s=20,relative_gap=0)
            exact = brute_force_optimum(self.p,self.w,5,k)['value']
            self.assertEqual(answer['solver_status'],0,answer)
            self.assertAlmostEqual(answer['feasible_value'],exact,places=8)
            self.assertGreaterEqual(answer['global_upper_bound']+1e-8,exact)
            self.assertGreaterEqual(answer['milp_upper_bound']+1e-8,exact)
            self.assertEqual(len(answer['selected_indices']),k)
            self.assertEqual(coverage_value(self.p,self.w,5,answer['selected_indices']),answer['feasible_value'])
            self.assertGreater(answer['model_nnz'],0)
            self.assertEqual(answer['model_variables'],5+answer['model_groups'])
            self.assertEqual(answer['model_constraints'],1+answer['model_groups'])
            self.assertFalse(answer['greedy_is_solver_warm_start'])

    def test_milp_fractional_weights(self):
        w = self.w/float(self.w.sum())
        answer = solve_max_coverage(self.p,w,5,2,time_limit_s=20,relative_gap=0)
        opt = brute_force_optimum(self.p,w,5,2)['value']
        self.assertAlmostEqual(answer['feasible_value'],opt,places=11)
        self.assertGreaterEqual(answer['global_upper_bound']+1e-10,opt)

    def test_milp_memory_limit_checked_before_solver(self):
        with self.assertRaises(MemoryError):
            solve_max_coverage(self.p,self.w,5,2,max_model_nnz=1)

    def test_solver_time_limit_keeps_valid_greedy_fallback(self):
        answer = solve_max_coverage(self.p,self.w,5,2,time_limit_s=0,relative_gap=0)
        opt = brute_force_optimum(self.p,self.w,5,2)['value']
        self.assertEqual(len(answer['selected_indices']),2)
        self.assertLessEqual(answer['feasible_value'],opt)
        self.assertGreaterEqual(answer['global_upper_bound']+1e-10,opt)
        json.dumps(answer,allow_nan=False)
