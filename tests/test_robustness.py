"""Synthetic edge cases for the added aggregate diagnostic checker."""
import copy
import unittest

from verify_robustness import omit_one, paired_advantage, validate_partitions


def period(region, method, train_added, test_added):
    return dict(unit='SYNTHETIC',region_id=region,test_year='2020',K='5',method=method,
                train_N='10',test_N='10',train_added=str(train_added),test_added=str(test_added),
                eligible='False',retention_pct='')


def coverage(stratum,n,b,a,k,k_only,a_only,both,neither):
    return dict(unit='SYNTHETIC',region_id='R',test_year='2020',stratum=stratum,
        test_units=n,baseline_visible=b,baseline_unknown=0,AREA_network_visible=a,
        AREA_network_unknown=0,KDE_network_visible=k,KDE_network_unknown=0,
        AREA_additional=a-b,KDE_additional=k-b,KDE_only=k_only,AREA_only=a_only,
        both_visible=both,neither_visible=neither,difference_units=k-a,
        difference_pp=100*(k-a)/n if n else '')


def partition():
    return [coverage('ALL',10,2,5,7,3,1,4,2),
            coverage('PRIOR_EXACT_COORDINATE',3,1,2,2,1,1,1,0),
            coverage('NO_PRIOR_EXACT_COORDINATE',7,1,3,5,2,0,3,2)]


class RobustnessChecks(unittest.TestCase):
    def test_keyed_pairing_keeps_reversals_and_exact_ties(self):
        # Deliberately shuffled. Changes are -20 and 0 pp, not two benefits.
        rows=[period('B','KDE',4,4),period('A','AREA',2,2),
              period('B','AREA',2,2),period('A','KDE',3,1)]
        s=paired_advantage(rows)[0]
        self.assertEqual((s['mean_train_advantage_pp'],s['mean_test_advantage_pp'],s['mean_change_pp']),(15,5,-10))
        self.assertEqual((s['cases_lower'],s['cases_equal'],s['cases_higher']),(1,1,0))
        self.assertEqual(s['positive_train_to_negative_test'],1)

    def test_duplicate_or_unpaired_methods_are_rejected(self):
        rows=[period('A','AREA',2,2),period('A','KDE',3,1)]
        with self.assertRaises(ValueError):paired_advantage(rows+[rows[0]])
        with self.assertRaises(ValueError):paired_advantage(rows[:1])
        invalid=copy.deepcopy(rows);invalid[1]['test_N']='11'
        with self.assertRaises(ValueError):paired_advantage(invalid)

    def test_coverage_and_discordant_counts_form_consistent_partition(self):
        self.assertEqual(len(validate_partitions(partition())),1)

    def test_inconsistent_strata_and_negative_counts_are_rejected(self):
        rows=partition();rows[2]['difference_units']=3
        with self.assertRaises(ValueError):validate_partitions(rows)
        rows=partition();rows[0]['baseline_unknown']=-1
        with self.assertRaises(ValueError):validate_partitions(rows)
        # Internally valid subgroup counts that no longer partition the total.
        rows=partition();rows[1]=coverage('PRIOR_EXACT_COORDINATE',4,1,2,2,1,1,1,1)
        with self.assertRaises(ValueError):validate_partitions(rows)

    def test_empty_coordinate_subgroup_is_retained(self):
        rows=partition();rows[1]=coverage('PRIOR_EXACT_COORDINATE',0,0,0,0,0,0,0,0)
        rows[2]=dict(rows[0],stratum='NO_PRIOR_EXACT_COORDINATE')
        self.assertEqual(len(validate_partitions(rows)),1)

    def test_omission_preserves_negative_and_positive_outcomes(self):
        rows=[]
        for region,a,k in [('A',0,5),('B',7,0),('C',0,1)]:
            rows.append(dict(unit='SYNTHETIC',region_id=region,test_year='2020',events=10,
                             baseline=0,right_added=a,left_added=k,difference_units=k-a))
        result={r['omitted_directorate']:r for r in omit_one(rows)}
        self.assertEqual({k:v['difference_units'] for k,v in result.items()},{'A':-6,'B':6,'C':-2})
        self.assertEqual(result['A']['difference_pp'],-30)


if __name__ == '__main__':
    unittest.main()
