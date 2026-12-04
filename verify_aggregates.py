"""Recompute disclosed arithmetic; do not claim raw GIS replication."""
from pathlib import Path
import csv
import math
import statistics

ROOT = Path(__file__).resolve().parent


def table(name):
    with (ROOT / 'data' / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-8), (a, b)


def verify():
    yearly = table('k10_regional_comparisons.csv')
    cases = table('train_test_forest_cases.csv')
    summary = table('forest_summary.csv')
    assert len(yearly) == 112 and len(cases) == 1008
    checked = 0
    for row in cases:
        close(row['test_gain_pp'], 100 * float(row['test_added']) / float(row['test_N']))
        close(row['train_gain_pp'], 100 * float(row['train_added']) / float(row['train_N']))
        if row['eligible'].lower() == 'true':
            close(row['retention_pct'], 100 * float(row['test_gain_pp']) / float(row['train_gain_pp']))
        checked += 1
    lookup = {}
    for row in summary:
        key = (row['unit'], int(row['K']), row['method'])
        assert key not in lookup
        lookup[key] = row
        selected = [x for x in cases if (x['unit'], int(x['K']), x['method']) == key]
        assert len(selected) == int(row['cases']) == 56
        close(sum(int(x['test_N']) for x in selected), row['events'])
        close(sum(int(x['test_added']) for x in selected), row['additional_visible_records'])
        close(row['extra_gain_pp'], 100 * float(row['additional_visible_records']) / float(row['events']))
        valid = [float(x['retention_pct']) for x in selected if x['eligible'].lower() == 'true']
        close(statistics.median(valid), row['median_train_test_retention_pct'])
    for (unit, k, method), row in lookup.items():
        area, kde = lookup[unit, k, 'AREA'], lookup[unit, k, 'KDE']
        diff = int(row['additional_visible_records']) - int(area['additional_visible_records'])
        close(diff, row['difference_vs_AREA_units'])
        close(100*diff/int(row['events']), row['difference_vs_AREA_pp'])
        if method.startswith('EPS'):
            assert k == 10
            close(100*diff/(int(kde['additional_visible_records'])-int(area['additional_visible_records'])),
                  row['aggregate_KDE_advantage_recovered_pct'])
    for unit, n, expected in [('RECORD', 10852, 258), ('LD', 7940, 196)]:
        selected = [x for x in yearly if x['unit'] == unit]
        assert len(selected) == 56
        assert sum(int(x['events']) for x in selected) == n
        assert sum(int(x['difference_units']) for x in selected) == expected
        for row in selected:
            assert int(row['left_added']) - int(row['right_added']) == int(row['difference_units'])
            close(row['difference_pp'], 100*int(row['difference_units'])/int(row['events']))
            close(row['left_loss_vs_AREA_pct'], 100*(float(row['right_extra_ha'])-float(row['left_extra_ha']))/float(row['right_extra_ha']))
        close(statistics.median(float(x['left_loss_vs_AREA_pct']) for x in selected), 15.333994719555821)
    quality = table('solver_quality.csv')
    assert len(quality) == 714
    above = [x for x in quality if x['within_requested_gap'].lower() == 'false']
    assert len(above) == 26 and all(x['method'].startswith('EPS') for x in above)
    for row in quality:
        close(row['relative_gap_pct'], 100 * float(row['relative_gap']))
    return {'forest_period_cases_checked': checked, 'K10_pairs_checked':len(yearly),
            'layout_quality_rows_checked':len(quality), 'remaining_above_gap_target':len(above),
            'raw_GIS_checked':False, 'physical_detection_validated':False}


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=2))
