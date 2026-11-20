"""Check that exploratory example ranking follows actual token flips."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Scripts'))
from plots import page_groups, rank_prompts, write_gallery


def record(item, outcomes, baseline=-2, question='same_question'):
    conditions={}
    for name in ('gemma_right','gemma_wrong','shuffled','random','self'):
        conditions[name]=[dict(layer=i+1,targets={'primary':dict(hit=hit if name=='gemma_right' else False,
                                                                  margin=margin if name=='gemma_right' else baseline)})
                          for i,(hit,margin) in enumerate(outcomes)]
    return dict(task=dict(item_id=item,question_id=question),conditions=conditions,
                baseline=dict(targets={'primary':dict(hit=False,winner='w',margin=baseline)}))


class RankingTests(unittest.TestCase):
    def test_flip_count_precedes_margin_gain(self):
        rows=rank_prompts([record('one',[(True,30),(False,-1)]),record('two',[(True,.1),(True,.2)])])
        self.assertEqual([r['item_id'] for r in rows],['two','one'])
        self.assertEqual(rows[0]['successful_layers'],[1,2])

    def test_positive_margin_is_not_a_flip_if_another_token_won(self):
        row=rank_prompts([record('other_token',[(False,100),(False,50)])])[0]
        self.assertEqual(row['flip_count'],0)
        self.assertIsNone(row['max_success_margin_gain'])
        self.assertIsNone(row['best_success_layer'])

    def test_margin_tiebreak_uses_only_successful_layers(self):
        a=record('a',[(True,1),(False,100)])
        b=record('b',[(True,2),(False,-2)])
        rows=rank_prompts([a,b])
        self.assertEqual([r['item_id'] for r in rows],['b','a'])
        self.assertEqual(rows[0]['max_success_margin_gain'],4)

    def test_deterministic_ties_and_prompt_wordings_retained(self):
        rows=rank_prompts([record('b',[(True,1),(True,1)]),record('a',[(True,1),(True,1)])])
        self.assertEqual([r['item_id'] for r in rows],['a','b'])
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['best_success_layer'],1)

    def test_controls_distinguished_from_correct_donor(self):
        data=record('a',[(True,1),(True,2),(True,3)])
        data['conditions']['gemma_wrong'][0]['targets']['primary']['hit']=True
        data['conditions']['shuffled'][1]['targets']['primary']['hit']=True
        original=copy.deepcopy(data)
        row=rank_prompts([data])[0]
        self.assertEqual(row['control_exclusive_flip_layers'],[3])
        self.assertEqual(row['wrong_donor_flip_count'],1)
        self.assertEqual(row['shuffled_flip_count'],1)
        self.assertEqual(data,original)

    def test_correct_baseline_rejected(self):
        data=record('a',[(True,1)])
        data['baseline']['targets']['primary']['hit']=True
        with self.assertRaises(RuntimeError):
            rank_prompts([data])

    def test_pagination_keeps_every_prompt_and_global_order(self):
        rows=[{'rank':i+1,'item_id':str(i)} for i in range(71)]
        pages=page_groups(rows,10)
        self.assertEqual([len(p) for p in pages],[10,10,10,10,10,10,10,1])
        self.assertEqual([r for page in pages for r in page],rows)
        self.assertEqual(pages[-1][0]['rank'],71)
        self.assertEqual(len({r['item_id'] for page in pages for r in page}),71)

    def test_invalid_page_sizes_rejected(self):
        for size in (0,-1,11):
            with self.assertRaises(RuntimeError):
                page_groups([{'rank':1}],size)

    def test_gallery_escapes_prompt_text_and_links_last_page(self):
        rows=[dict(rank=i+1,item_id=f'item_{i}',question='<script>bad</script>',
                   gemma_correct_answer='a & b',ministral_wrong_answer='wrong',flip_count=1) for i in range(71)]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            write_gallery(out,rows,page_groups(rows,10))
            document=(out/'index.html').read_text(encoding='utf-8')
        self.assertIn('pages/page_08/matcha_successful_layers.png',document)
        self.assertIn('71–71',document)
        self.assertIn('&lt;script&gt;bad&lt;/script&gt;',document)
        self.assertNotIn('<script>bad</script>',document)
        self.assertIn('a &amp; b',document)


if __name__=='__main__':
    unittest.main()
