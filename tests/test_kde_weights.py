"""Synthetic correctness checks for continuous Gaussian forest cell masses."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import unittest

import numpy as np
from kde_weights import density_mass, select_bandwidth


def direct_mass(rows, cols, box, points, h, epsilon):
    """Independent unseparated expression on a tiny toy grid only."""
    x = (box[0]+cols+.5)*30.
    y = -(box[1]+rows+.5)*30.
    differences = np.stack([x,y],axis=1)[:,None,:]-points[None,:,:]
    q = np.exp(-np.sum(differences*differences,axis=2)/(2*h*h)).sum(axis=1)
    return (1-epsilon)*q/q.sum()+epsilon/len(q)


class KDETests(unittest.TestCase):
    def setUp(self):
        mask = np.ones((8,9),dtype=bool)
        mask[1:3,3:5] = False
        mask[7,0:2] = False
        self.rows,self.cols = np.nonzero(mask)
        self.box = (-7,12,2,20)
        self.points = np.array([[-148.,-405.],[-18.,-541.],[72.,-351.],[-148.,-405.]])

    def test_separable_matches_direct_gaussian(self):
        for h in (70.,2500.,20000.):
            got = density_mass(self.rows,self.cols,self.box,self.points,h,block_rows=3)
            expected = direct_mass(self.rows,self.cols,self.box,self.points,h,1e-6)
            np.testing.assert_allclose(got,expected,rtol=4e-15,atol=4e-17)

    def test_chunking_and_row_blocks_preserve_model(self):
        a,meta = density_mass(self.rows,self.cols,self.box,self.points,90.,block_rows=1,
                              max_x_kernel_bytes=9*8,return_metadata=True)
        b = density_mass(self.rows,self.cols,self.box,self.points,90.,block_rows=128)
        np.testing.assert_allclose(a,b,rtol=4e-15,atol=4e-17)
        self.assertEqual(meta['event_chunks'],4)
        self.assertEqual(meta['maximum_X_kernel_bytes'],72)
        self.assertAlmostEqual(a.sum(),1.,places=14)

    def test_uniform_mixture_formula_and_full_forest_denominator(self):
        epsilon = .2
        raw = density_mass(self.rows,self.cols,self.box,self.points,70.,epsilon=0)
        mixed = density_mass(self.rows,self.cols,self.box,self.points,70.,epsilon=epsilon)
        np.testing.assert_allclose(mixed,(1-epsilon)*raw+epsilon/len(raw),rtol=4e-15,atol=4e-17)
        # Toy covered/unreachable cells still contribute to the shared normalizer.
        residual = np.arange(len(raw)) % 3 == 0
        self.assertLess(mixed[residual].sum(),1.)
        self.assertGreater(mixed[residual].sum(),0.)
        self.assertAlmostEqual(float(mixed.sum()),1.,places=14)

    def test_duplicate_coordinates_remain_weighted_records(self):
        got = density_mass(self.rows,self.cols,self.box,self.points,70.)
        without_one_record = density_mass(self.rows,self.cols,self.box,self.points[:-1],70.)
        self.assertGreater(float(np.max(np.abs(got-without_one_record))),1e-5)

    def test_positive_subnormal_normalizer_does_not_overflow(self):
        mass = density_mass(np.array([0]),np.array([0]),(0,0,1,1),
                            np.array([[53.,-15.]]),1.)
        np.testing.assert_array_equal(mass,np.array([1.]))

    def test_invalid_and_empty_inputs_raise(self):
        with self.assertRaises(ValueError):
            density_mass(self.rows,self.cols,self.box,np.empty((0,2)),70.)
        with self.assertRaises(ValueError):
            density_mass(np.array([],dtype=int),np.array([],dtype=int),self.box,self.points,70.)
        with self.assertRaises(ValueError):
            density_mass(self.rows[::-1],self.cols[::-1],self.box,self.points,70.)
        with self.assertRaises(ValueError):
            density_mass(self.rows,self.cols,self.box,self.points,-1.)
        with self.assertRaises(ValueError):
            density_mass(self.rows,self.cols,self.box,self.points,70.,epsilon=1.)

    def test_bandwidth_tie_rule_and_invalid_scores(self):
        self.assertEqual(select_bandwidth({2500:-2.,5000:-1.,10000:-1.-1e-13}),10000.)
        self.assertEqual(select_bandwidth({2500:-2.,5000:-1.,10000:-1.-1e-9}),5000.)
        with self.assertRaises(ValueError): select_bandwidth({})
        with self.assertRaises(ValueError): select_bandwidth({2500:float('nan')})
