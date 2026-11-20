"""Mode A mechanics on a tiny model; no production patching on the laptop."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'Scripts'))
sys.path.insert(0,str(ROOT/'Tests'))
import stitch
from test_collect_states import TinyCausalModel,Tokenizer,frozen_api


class StitchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        model=TinyCausalModel().to(torch.bfloat16).eval()
        self.lm=SimpleNamespace(name='ministral',device='cpu',model=model,layers=model.layers,
            final_norm=model.norm,lm_head=model.head,tokenizer=Tokenizer(),n_layers=26,hidden_size=8)
        self.api=frozen_api()
        ids=[3,7,5]
        with torch.inference_mode():
            states,logits,_=self.api.last_token_states(self.lm,ids)
        self.saved=states.float().numpy().astype(np.float16)
        self.w=int(logits.float().argmax())
        self.baseline={'question':'synthetic question','prompt_token_ids':ids,'generated_token_ids':[self.w,2]}
        self.task={'task_id':'repair__q__original','kind':'repair','item_id':'q__original','question_id':'q',
            'wrong_token_id':self.w,'correct_tokens':{'primary':(self.w+1)%16,'secondary':(self.w+2)%16},
            'donors':{'gemma_right':'right','gemma_wrong':'wrong','shuffled':'shuffled'}}
        self.spec={'id':'matcha','kind':'matcha','source_layer':None,'target_layers':[1,25]}

    def context(self):
        return stitch.build_context(self.lm,self.task,self.baseline,self.saved,self.api)

    def test_native_self_and_endpoint_hook_are_exact(self):
        context=self.context()
        for layer in (1,12,25,26):
            native=context['states'][layer-1][None,None]
            result=stitch.patched_step(self.lm,context,layer,native,self.api)
            self.assertTrue(torch.equal(result,context['logits']))
        vector=torch.randn(1,1,8).to(torch.bfloat16)
        endpoint=stitch.patched_step(self.lm,context,26,vector,self.api)
        self.assertTrue(torch.equal(endpoint,self.api.readout(self.lm,vector)[0,-1]))
        self.assertTrue(stitch.cache_equal(context['cache'],context['snapshot']))
        self.assertTrue(all(not layer._forward_hooks for layer in self.lm.layers))
        bad=SimpleNamespace(**vars(self.api))
        def fail(*args,**kwargs):raise RuntimeError('simulated forward failure')
        bad.step=fail
        with self.assertRaisesRegex(RuntimeError,'simulated forward failure'):
            stitch.patched_step(self.lm,context,1,context['states'][0][None,None],bad)
        self.assertTrue(all(not layer._forward_hooks for layer in self.lm.layers))

    def test_random_norm_matches_correct_map_and_direction_is_shared(self):
        reference=torch.arange(1,9,dtype=torch.float32)
        first=stitch.random_vector(reference,'q__original',12)
        torch.manual_seed(999)
        repeated=stitch.random_vector(reference,'q__original',12)
        othermap=stitch.random_vector(reference*7,'q__original',12)
        self.assertTrue(torch.equal(first,repeated))
        torch.testing.assert_close(first.norm(),reference.norm())
        torch.testing.assert_close(first/first.norm(),othermap/othermap.norm())
        self.assertEqual(float(stitch.random_vector(torch.zeros(8),'q__original',12).norm()),0)

    def test_synthetic_repair_has_positive_correct_minus_wrong_margin(self):
        context=self.context()
        for _ in range(32):
            candidate=torch.randn(1,1,8).to(torch.bfloat16)
            with torch.inference_mode():c=int(self.api.readout(self.lm,candidate)[0,-1].float().argmax())
            if c!=self.w:break
        self.assertNotEqual(c,self.w)
        # Endpoint is used only for this unit test, never the registered production grid.
        spec={'id':'synthetic','kind':'matcha','source_layer':None,'target_layers':[26]}
        task={**self.task,'correct_tokens':{'primary':c}}
        native=context['states'][-1].float().numpy()
        mapped=np.stack([candidate[0].float().numpy(),native[None],native[None]]).astype(np.float32)
        result=stitch.run_descriptor(self.lm,context,task,spec,mapped,{'right':0,'wrong':1,'shuffled':2},self.api)
        correct=result['conditions']['gemma_right'][0]['targets']['primary']
        self.assertTrue(correct['hit'])
        self.assertEqual(correct['winner'],'c')
        self.assertGreater(correct['margin'],0)
        self.assertEqual(result['conditions']['gemma_wrong'][0]['targets']['primary']['winner'],'w')
        self.assertFalse(result['conditions']['self'][0]['targets']['primary']['hit'])

    def test_all_conditions_score_both_populations_and_exact_checks(self):
        context=self.context()
        native=torch.stack([context['states'][layer-1] for layer in self.spec['target_layers']]).float().numpy()
        mapped=np.stack([native,-native,native*2]).astype(np.float32)
        result=stitch.run_descriptor(self.lm,context,self.task,self.spec,mapped,{'right':0,'wrong':1,'shuffled':2},self.api)
        self.assertEqual(set(result['conditions']),set(stitch.REPAIR_CONDITIONS))
        self.assertTrue(all(result['checks'].values()))
        for condition in ('gemma_right','self'):
            for trial in result['conditions'][condition]:
                self.assertEqual(trial['top_token'],self.w)
                self.assertEqual(set(trial['targets']),{'primary','secondary'})
                self.assertEqual(trial['targets']['primary']['winner'],'w')
                self.assertFalse(trial['targets']['primary']['hit'])
        for trial in result['conditions']['random']:
            expected=np.linalg.norm(native[self.spec['target_layers'].index(trial['layer'])])
            self.assertAlmostEqual(trial['replacement_norm'],float(expected),places=5)

    def test_cache_mutation_is_detected_independently_of_logits(self):
        context=self.context()
        context['cache']['sum']+=1
        # Cache mismatch is caught even if a caller restores baseline logits with a constant head.
        self.assertFalse(stitch.cache_equal(context['cache'],context['snapshot']))
        a={'keys':torch.ones(2,dtype=torch.float32)}
        b={'keys':torch.ones(2,dtype=torch.float16)}
        self.assertFalse(stitch.cache_equal(a,b))
        class LayerCache:
            def __init__(self):
                self.layers=[SimpleNamespace(keys=torch.ones(1,2,3),values=torch.zeros(1,2,3))]
                self.length=2
            def get_seq_length(self):return self.length
        left=LayerCache();right=copy.deepcopy(left)
        self.assertTrue(stitch.cache_equal(left,right))
        right.layers[0].values[0,0,0]=1
        self.assertFalse(stitch.cache_equal(left,right))
        right=copy.deepcopy(left);right.length=3
        self.assertFalse(stitch.cache_equal(left,right))

    def test_wrong_baseline_stops_and_noop_uses_survival_metric(self):
        bad=copy.deepcopy(self.baseline)
        bad['generated_token_ids'][0]=(self.w+1)%16
        with self.assertRaisesRegex(RuntimeError,'stop, do not drop'):
            stitch.build_context(self.lm,self.task,bad,self.saved,self.api)
        task={**self.task,'kind':'noop','correct_tokens':{'map_noop':self.w},'wrong_token_id':None,
              'donors':{'gemma_right':'right'}}
        context=stitch.build_context(self.lm,task,self.baseline,self.saved,self.api)
        mapped=torch.stack([context['states'][layer-1] for layer in self.spec['target_layers']]).float().numpy()[None]
        result=stitch.run_descriptor(self.lm,context,task,self.spec,mapped,{'right':0},self.api)
        self.assertEqual(set(result['conditions']),{'map_noop'})
        for trial in result['conditions']['map_noop']:
            self.assertTrue(trial['targets']['map_noop']['hit'])
            self.assertIsNone(trial['targets']['map_noop']['margin'])

    def test_registered_task_counts_layers_and_optional_secondary(self):
        selection=stitch.read_json(ROOT/'Numerical/eval_items.json')
        baseline={stitch.key(r):r for r in stitch.read_jsonl(ROOT/'Inputs/ministral/greedy_responses.jsonl')}
        tasks=stitch.task_plan(selection,baseline)
        self.assertEqual(sum(t['kind']=='repair' for t in tasks),133)
        self.assertEqual(sum(t['kind']=='noop' for t in tasks),500)
        self.assertTrue(all('secondary' not in t['correct_tokens'] for t in tasks))
        exploratory=stitch.task_plan(selection,baseline,include_secondary=True)
        self.assertEqual(sum('secondary' in t['correct_tokens'] for t in exploratory),234)
        self.assertEqual(sum('primary' in t['correct_tokens'] for t in exploratory),133)
        self.assertEqual(len(stitch.task_plan(selection,baseline,limit=2)),4)
        specs=stitch.descriptors(stitch.read_json(ROOT/'Numerical/design.json'))
        self.assertEqual(len(specs),8)
        self.assertEqual(specs[0]['target_layers'],list(range(1,26)))
        self.assertEqual([s['source_layer'] for s in specs[2:]],[8,12,15,16,18,22])

    def test_atomic_record_scoring_and_corruption_checks(self):
        context=self.context()
        native=torch.stack([context['states'][l-1] for l in self.spec['target_layers']]).float().numpy()
        mapped=np.stack([native,-native,native*2]).astype(np.float32)
        result=stitch.run_descriptor(self.lm,context,self.task,self.spec,mapped,{'right':0,'wrong':1,'shuffled':2},self.api)
        value={'manifest_sha256':'binding','task':self.task,'descriptor':self.spec,'baseline':stitch.score(context['logits'],self.task),
               'baseline_logits_sha256':context['baseline_logits_sha256'],**result}
        value['record_sha256']=hashlib.sha256(stitch.json_bytes(value)).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'record.json'
            stitch.atomic_json(path,value)
            self.assertEqual(stitch.read_record(path,self.task,self.spec,'binding'),value)
            changed=copy.deepcopy(value)
            changed['conditions']['self'][0]['top_token']=99
            stitch.atomic_json(path,changed)
            with self.assertRaisesRegex(RuntimeError,'Corrupt stitching record'):
                stitch.read_record(path,self.task,self.spec,'binding')

    def test_mapped_cache_uses_raw_interface_and_is_checksum_bound(self):
        from map_models import LayerMap,load_aligned_map
        from train_maps import atomic_torch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);maps=root/'maps';out=root/'out'
            folder=maps/'learned'/'synthetic';folder.mkdir(parents=True);out.mkdir()
            arch={'source_layers':26,'target_layers':26,'source_hidden':4,'target_hidden':3072,
                  'ff_width':6,'same_layer':False,'temperature':1.0,'key_hidden':4}
            model=LayerMap(**arch)
            for parameter in model.parameters():parameter.data.zero_()
            norm={'source':{'mean':torch.full((26,),3.,dtype=torch.float64),'std':torch.full((26,),2.,dtype=torch.float64)},
                  'target':{'mean':torch.arange(7,33,dtype=torch.float64),'std':torch.arange(2,28,dtype=torch.float64)}}
            path=folder/'best.pt'
            atomic_torch(path,{'schema_version':1,'kind':'matcha','architecture':arch,
                               'state_dict':model.state_dict(),'normalization':norm})
            stitch.atomic_json(maps/'selected.json',{'learned':{'matcha':{'config_id':'synthetic'}}})
            source=np.arange(2*26*4,dtype=np.float16).reshape(2,26,4)/100
            spec={'id':'matcha','kind':'matcha','source_layer':None,'target_layers':[1,25]}
            stitch.map_cache(out,maps,source,[{'item_id':'a'},{'item_id':'b'}],spec,'binding','cpu')
            mapped=np.load(out/'mapped/matcha.npy',allow_pickle=False)
            with torch.inference_mode():expected=load_aligned_map(path)(torch.from_numpy(source.astype(np.float32)))[:,[0,24]].numpy()
            np.testing.assert_array_equal(mapped,expected)
            np.testing.assert_array_equal(mapped,np.broadcast_to(np.array([7,31],dtype=np.float32)[None,:,None],(2,2,3072)))
            before=(out/'mapped/matcha.npy').stat().st_mtime_ns
            stitch.map_cache(out,maps,source,[{'item_id':'a'},{'item_id':'b'}],spec,'binding','cpu')
            self.assertEqual(before,(out/'mapped/matcha.npy').stat().st_mtime_ns)
            with (out/'mapped/matcha.npy').open('ab') as f:f.write(b'corruption')
            with self.assertRaisesRegex(RuntimeError,'Mapped cache is corrupt'):
                stitch.map_cache(out,maps,source,[{'item_id':'a'},{'item_id':'b'}],spec,'binding','cpu')


if __name__=='__main__':
    unittest.main(verbosity=2)
