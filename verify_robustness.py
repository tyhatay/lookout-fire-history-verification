"""Recalculate descriptive sensitivity checks from disclosed aggregate outputs.

This is a separate arithmetic implementation, not an independent dataset or
reconstruction of source-coordinate flags, selected sites or viewsheds.
"""
from collections import defaultdict
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
COUNT_FIELDS = ('test_units', 'baseline_visible', 'baseline_unknown',
                'AREA_network_visible', 'AREA_network_unknown',
                'KDE_network_visible', 'KDE_network_unknown',
                'AREA_additional', 'KDE_additional', 'KDE_only', 'AREA_only',
                'both_visible', 'neither_visible', 'difference_units')
STRATA = {'ALL', 'PRIOR_EXACT_COORDINATE', 'NO_PRIOR_EXACT_COORDINATE'}


def table(root, name):
    with (Path(root) / 'data' / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def close(actual, expected):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError(f'Numeric disagreement: {actual!r} != {expected!r}')


def index(rows, fields):
    result = {}
    for row in rows:
        key = tuple(str(row[f]) for f in fields)
        if key in result:
            raise ValueError(f'Duplicate key: {key}')
        result[key] = row
    return result


def flag(value):
    if str(value).lower() not in {'true', 'false'}:
        raise ValueError(f'Invalid boolean: {value}')
    return str(value).lower() == 'true'


def validate_partitions(rows):
    groups = defaultdict(dict)
    index(rows, ('unit', 'region_id', 'test_year', 'stratum'))
    for row in rows:
        key = (row['unit'], row['region_id'], row['test_year'])
        groups[key][row['stratum']] = row
        counts = {name: int(row[name]) for name in COUNT_FIELDS}
        if any(v < 0 for name, v in counts.items() if name != 'difference_units'):
            raise ValueError(f'Negative count: {key}')
        n, a, k = counts['test_units'], counts['AREA_network_visible'], counts['KDE_network_visible']
        b, both = counts['baseline_visible'], counts['both_visible']
        identities = [
            a == both + counts['AREA_only'], k == both + counts['KDE_only'],
            n == both + counts['AREA_only'] + counts['KDE_only'] + counts['neither_visible'],
            0 <= b <= both, counts['AREA_additional'] == a - b,
            counts['KDE_additional'] == k - b,
            counts['difference_units'] == k - a == counts['KDE_only'] - counts['AREA_only'],
            counts['baseline_unknown'] <= n - b,
            counts['AREA_network_unknown'] <= n - a,
            counts['KDE_network_unknown'] <= n - k,
        ]
        if not all(identities):
            raise ValueError(f'Inconsistent coverage partition: {key}, {row["stratum"]}')
        if n:
            close(row['difference_pp'], 100 * Fraction(k - a, n))
        elif row['difference_pp'] not in ('', None):
            close(row['difference_pp'], 0)
    for key, strata in groups.items():
        if set(strata) != STRATA:
            raise ValueError(f'Missing or unexpected stratum: {key}')
        for name in COUNT_FIELDS:
            if int(strata['ALL'][name]) != sum(int(strata[s][name]) for s in STRATA - {'ALL'}):
                raise ValueError(f'Strata do not sum to all units: {key}, {name}')
    return groups


def omit_one(yearly):
    """Sum the retained rows directly; no refitting or regional holdout."""
    index(yearly, ('unit', 'region_id', 'test_year'))
    result = []
    for unit in sorted({r['unit'] for r in yearly}):
        unit_rows = [r for r in yearly if r['unit'] == unit]
        for region in sorted({r['region_id'] for r in unit_rows}):
            kept = [r for r in unit_rows if r['region_id'] != region]
            removed = [r for r in unit_rows if r['region_id'] == region]
            n = sum(int(r['events']) for r in kept)
            a = sum(int(r['right_added']) for r in kept)
            k = sum(int(r['left_added']) for r in kept)
            result.append(dict(unit=unit, omitted_directorate=region,
                omitted_net_difference=sum(int(r['difference_units']) for r in removed),
                test_units=n, baseline_visible=sum(int(r['baseline']) for r in kept),
                AREA_additional=a, KDE_additional=k, difference_units=k-a,
                difference_pp=100*(k-a)/n if n else None,
                increase_relative_to_AREA_additional_pct=100*(k-a)/a if a else None))
    return result


def paired_advantage(cases):
    """Pair by keys, preserving reversals, zeros and exact rational signs."""
    endpoints = [r for r in cases if r['method'] in {'AREA', 'KDE'}]
    index(endpoints, ('unit', 'region_id', 'test_year', 'K', 'method'))
    groups = defaultdict(dict)
    for row in endpoints:
        key = (row['unit'], row['region_id'], row['test_year'], int(row['K']))
        groups[key][row['method']] = row
    values = defaultdict(list)
    for key, methods in groups.items():
        if set(methods) != {'AREA', 'KDE'}:
            raise ValueError(f'Unpaired methods: {key}')
        a, k = methods['AREA'], methods['KDE']
        for name in ('train_N', 'test_N'):
            if int(a[name]) != int(k[name]) or int(a[name]) <= 0:
                raise ValueError(f'Incompatible denominators: {key}')
        train = 100 * Fraction(int(k['train_added']) - int(a['train_added']), int(a['train_N']))
        test = 100 * Fraction(int(k['test_added']) - int(a['test_added']), int(a['test_N']))
        values[key[0], key[3]].append((train, test, test-train, a, k))
    result = []
    for (unit, K), rows in sorted(values.items()):
        trains, tests, changes = ([r[i] for r in rows] for i in range(3))
        summary = dict(unit=unit, K=K, cases=len(rows),
            mean_train_advantage_pp=float(statistics.mean(trains)),
            mean_test_advantage_pp=float(statistics.mean(tests)), mean_change_pp=float(statistics.mean(changes)),
            median_train_advantage_pp=float(statistics.median(trains)),
            median_test_advantage_pp=float(statistics.median(tests)),
            median_paired_change_pp=float(statistics.median(changes)),
            cases_lower=sum(x<0 for x in changes), cases_equal=sum(x==0 for x in changes),
            cases_higher=sum(x>0 for x in changes), train_advantage_positive=sum(x>0 for x in trains),
            train_advantage_zero=sum(x==0 for x in trains), train_advantage_negative=sum(x<0 for x in trains),
            positive_train_to_negative_test=sum(t>0 and s<0 for t,s,*_ in rows))
        for position, method in ((3, 'AREA'), (4, 'KDE')):
            retention = [float(r[position]['retention_pct']) for r in rows if flag(r[position]['eligible'])]
            summary[method+'_median_existing_retention_pct'] = statistics.median(retention) if retention else None
        result.append(summary)
    return result


def compare_rows(actual, expected, keys):
    left, right = index(actual, keys), index(expected, keys)
    if set(left) != set(right):
        raise ValueError(f'Unmatched row keys: {keys}')
    for key, row in right.items():
        for name, value in row.items():
            if name not in keys:
                close(left[key][name], value)


def verify(root=ROOT):
    yearly = table(root, 'k10_regional_comparisons.csv')
    main = index(yearly, ('unit', 'region_id', 'test_year'))
    assert len(main) == 112
    strata = table(root, 'coordinate_recurrence_cases.csv')
    groups = validate_partitions(strata)
    assert len(strata) == 336 and set(groups) == set(main)
    for key, parts in groups.items():
        row, closed = parts['ALL'], main[key]
        for target, source in [('test_units','events'), ('baseline_visible','baseline'),
                               ('AREA_additional','right_added'), ('KDE_additional','left_added'),
                               ('difference_units','difference_units')]:
            close(row[target], closed[source])
    totals = []
    for unit in ('RECORD', 'LD'):
        for stratum in sorted(STRATA):
            selected = [r for r in strata if r['unit']==unit and r['stratum']==stratum]
            counts = {n:sum(int(r[n]) for r in selected) for n in COUNT_FIELDS}
            counts.update(unit=unit, stratum=stratum,
                difference_pp=100*counts['difference_units']/counts['test_units'],
                increase_relative_to_AREA_additional_pct=100*counts['difference_units']/counts['AREA_additional'])
            totals.append(counts)
    compare_rows(totals, table(root,'coordinate_recurrence_summary.csv'), ('unit','stratum'))
    total_index = index(totals, ('unit','stratum'))
    subset_result = {}
    for unit, net in [('RECORD',254), ('LD',193)]:
        row, full = total_index[unit,'NO_PRIOR_EXACT_COORDINATE'], total_index[unit,'ALL']
        assert row['difference_units'] == net
        subset_result[unit] = {'units':row['test_units'], 'net_difference':net,
                              'difference_pp':row['difference_pp'],
                              'share_of_full_net_difference_pct':100*net/full['difference_units']}
    omitted = omit_one(yearly)
    compare_rows(omitted, table(root,'omit_one_directorate.csv'), ('unit','omitted_directorate'))
    assert len(omitted)==28
    omission_ranges = {}
    for unit in ('RECORD','LD'):
        selected = [r for r in omitted if r['unit']==unit]
        assert min(r['difference_units'] for r in selected)>0
        omission_ranges[unit] = {name:[min(r[name] for r in selected),max(r[name] for r in selected)]
                                  for name in ('difference_units','difference_pp')}
    paired = paired_advantage(table(root,'train_test_forest_cases.csv'))
    compare_rows(paired, table(root,'paired_advantage_summary.csv'), ('unit','K'))
    assert len(paired)==6 and sum(r['cases'] for r in paired)==336
    bandwidth = table(root,'bandwidth_cases.csv')
    bands = index(bandwidth, ('unit','region_id','test_year'))
    assert set(bands)==set(main)
    for key, row in bands.items():
        assert float(row['selected_bandwidth_km']) in {2.5,5,10,20}
        close(row['KDE_extra_forest_ha'],main[key]['left_extra_ha'])
        close(row['AREA_extra_forest_ha'],main[key]['right_extra_ha'])
        close(row['extra_forest_area_loss_pct'],main[key]['left_loss_vs_AREA_pct'])
    transitions = table(root,'site_transitions.csv')
    index(transitions, ('unit','region_id','first_test_year','next_test_year'))
    expected = {(u,r,str(y),str(y+1)) for u,r,year in bands for y in [int(year)] if y<2022}
    observed = {(r['unit'],r['region_id'],r['first_test_year'],r['next_test_year']) for r in transitions}
    assert observed==expected and len(transitions)==84
    for row in transitions:
        common = int(row['common_sites'])
        assert 0<=common<=10 and int(row['replaced_sites'])==10-common
        close(row['jaccard'],Fraction(common,20-common))
        assert flag(row['identical_layout'])==(common==10)
        first = bands[row['unit'],row['region_id'],row['first_test_year']]
        later = bands[row['unit'],row['region_id'],row['next_test_year']]
        assert flag(row['bandwidth_changed']) == (float(first['selected_bandwidth_km'])!=float(later['selected_bandwidth_km']))
    stability=[]
    for unit in ('RECORD','LD'):
        b=[r for r in bandwidth if r['unit']==unit]; t=[r for r in transitions if r['unit']==unit]
        replaced=[int(r['replaced_sites']) for r in t]
        stability.append(dict(unit=unit,bandwidth_cases=len(b),fallback_cases=sum(flag(r['fallback_used']) for r in b),
            selected_bandwidth_min_km=min(float(r['selected_bandwidth_km']) for r in b),
            selected_bandwidth_max_km=max(float(r['selected_bandwidth_km']) for r in b),
            transitions=len(t),identical_consecutive_layouts=sum(x==0 for x in replaced),
            changed_consecutive_layouts=sum(x>0 for x in replaced),median_replaced_sites=statistics.median(replaced),
            min_replaced_sites=min(replaced),max_replaced_sites=max(replaced),
            median_extra_forest_area_loss_pct=statistics.median(float(r['extra_forest_area_loss_pct']) for r in b)))
    compare_rows(stability,table(root,'bandwidth_layout_summary.csv'),('unit',))
    return {'status':'passed','coordinate_partition_cases_checked':len(groups),
        'coordinate_stratum_rows_checked':len(strata),'non_recurring_coordinate_subset':subset_result,
        'omit_one_directorate_cases_checked':len(omitted),'omission_ranges':omission_ranges,
        'paired_train_test_cases_checked':sum(r['cases'] for r in paired),'paired_summary':paired,
        'bandwidth_cases_checked':len(bands),'site_transition_summaries_checked':len(transitions),
        'independent_implementation_of_aggregate_arithmetic':True,
        'source_coordinate_flags_reconstructed':False,'selected_site_sets_reconstructed':False,
        'independent_dataset_or_field_validation':False,'new_empirical_optimisation':False}


if __name__ == '__main__':
    report=verify()
    output=ROOT/'local_outputs'
    output.mkdir(exist_ok=True)
    (output/'robustness_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
