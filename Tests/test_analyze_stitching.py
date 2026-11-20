"""Statistical unit/weighting checks independent of real repair outcomes."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Scripts'))
import analyze_stitching as analysis


class AnalysisTests(unittest.TestCase):
    def test_percentile_linear_interpolation(self):
        self.assertAlmostEqual(analysis.percentile([0,10],.025),.25)
        self.assertAlmostEqual(analysis.percentile([0,10],.975),9.75)

    def test_seed_and_question_order(self):
        first=analysis.resamples(['a','b','c'],draws=10)
        self.assertEqual(first,analysis.resamples(['a','b','c'],draws=10))
        self.assertNotEqual(first,analysis.resamples(['a','b','c'],draws=10,seed=43))
        self.assertTrue(all(len(row)==3 and set(row)<=set(range(3)) for row in first))
        with self.assertRaises(RuntimeError):
            analysis.resamples(['b','a'])

    def test_question_balancing_before_layer_average(self):
        records=[]
        for question,items in [('a',3),('b',1)]:
            for item in range(items):
                baseline=dict(top_token=2,targets={'primary':dict(hit=False,winner='w',margin=-1,correct_token_id=1)})
                conditions={}
                for condition in analysis.REPAIR_CONDITIONS:
                    trials=[]
                    for layer in (1,2):
                        hit=question=='a' and layer==1 and condition=='gemma_right'
                        trials.append(dict(layer=layer,top_token=1 if hit else 2,
                                           replacement_norm=1,injected_norm=1,
                                           targets={'primary':dict(hit=hit,winner='c' if hit else 'w',
                                                                   margin=1 if hit else -1,correct_token_id=1)}))
                    conditions[condition]=trials
                records.append(dict(task=dict(kind='repair',wrong_token_id=2,correct_tokens={'primary':1},question_id=question),
                                    descriptor={'id':'matcha'},baseline=baseline,conditions=conditions))
        cells=analysis.question_cells(records)
        weights=[list(Counter(row).items()) for row in [[0,0],[0,1],[1,0],[1,1]]]
        layers,averages,contrasts,questions=analysis.summarize(cells,[{'id':'matcha','target_layers':[1,2]}],
                                                             {'primary':['a','b']},{'primary':weights})
        layer1=next(r for r in layers if r['condition']=='gemma_right' and r['layer']==1)
        self.assertEqual(layer1['estimate'],.5)  # Prompt-weighted would incorrectly be .75.
        avg=next(r for r in averages if r['condition']=='gemma_right')
        self.assertEqual(avg['estimate'],.25)
        for row in contrasts:
            if row['confirmatory']:
                self.assertEqual(row['estimate'],.25)
        self.assertEqual(cells[('primary','matcha','gemma_right',1,'a')]['n_items'],3)
        self.assertAlmostEqual(sum(layer1[k] for k in ('estimate','winner_w','winner_other')),1)
        self.assertEqual(len(questions),20)

    def test_paired_identical_conditions_have_zero_interval(self):
        samples=[list(Counter(row).items()) for row in analysis.resamples(['a','b','c'],100)]
        left=[1,.25,0]; right=[1,.25,0]
        result=analysis.estimate([a-b for a,b in zip(left,right)],samples)
        self.assertEqual(result,dict(estimate=0,ci_low=0,ci_high=0))

    def test_undefined_diagnostics_propagate(self):
        self.assertIsNone(analysis.mean([1,None,3]))
        with self.assertRaises(RuntimeError):
            analysis.estimate([float('nan')],[[(0,1)]])


if __name__=='__main__':
    unittest.main()
