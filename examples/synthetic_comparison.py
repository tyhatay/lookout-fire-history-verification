"""Entirely synthetic fixed-baseline AREA/KDE/epsilon comparison."""
from pathlib import Path
import sys
import json
import warnings
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from kde_weights import density_mass
import coverage_math as cm
from secondary_coverage_math import solve_epsilon_coverage, _serial_milp


def main():
    visibility = np.array([[1,0,0,0],[1,1,0,0],[0,1,0,1],
                           [0,0,1,0],[0,0,1,1],[0,0,0,1]], dtype=np.uint8)
    baseline = np.array([True,False,False,False,False,False])
    mass = density_mass(np.zeros(6,dtype=np.int64), np.arange(6,dtype=np.int64),
                        [0,0,6,1], np.array([[45.,-15.],[45.,-15.],[135.,-15.]]), 35.)
    residual = ~baseline
    packed = cm.pack_incidence(visibility[residual])
    kde = cm.group_signatures(packed, mass[residual], 4)
    area = cm.group_signatures(packed, np.full(residual.sum(),.09), 4)
    assert np.array_equal(kde['patterns'],area['patterns'])
    with warnings.catch_warnings(), patch.object(cm, 'milp', _serial_milp):
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        a = cm.solve_max_coverage(area['patterns'],area['weights'],4,2,time_limit_s=10,relative_gap=0)
        d = cm.solve_max_coverage(kde['patterns'],kde['weights'],4,2,time_limit_s=10,relative_gap=0)
        e = solve_epsilon_coverage(kde['patterns'],kde['weights'],area['weights'],4,2,
                                  epsilon=.05,area_upper_bound_ha=a['global_upper_bound'],
                                  area_reference=a['selected_indices'],time_limit_s=10,relative_gap=0)
    assert np.isclose(mass.sum(),1) and len(a['selected_indices']) == len(d['selected_indices']) == 2
    assert e['feasible'] and e['area_value_cells'] >= e['area_floor_cells']
    print(json.dumps({'synthetic_only':True,'K':2,'full_forest_KDE_mass':float(mass.sum()),
                      'baseline_mass_not_removed_before_normalisation':float(mass[baseline].sum()),
                      'AREA_extra_ha':a['feasible_value'],'KDE_extra_mass':d['feasible_value'],
                      'epsilon_floor_cells':e['area_floor_cells'],'epsilon_covered_cells':e['area_value_cells']},indent=2))


if __name__=='__main__':main()
