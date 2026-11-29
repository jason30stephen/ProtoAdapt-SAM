"""CPU release contracts; uses synthetic images and does not download weights."""
import ast
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config import Config
from datasets import build_fewshot_dataset
from models.fewshot_sam import validate_checkpoint_model
from fixtures import make_data, data_config, offline_model
import torch


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        make_data(cls.root)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_confirmed_training_defaults(self):
        cfg=Config()
        self.assertEqual((cfg.batch_size,cfg.accumulation_steps,cfg.max_epochs), (4,1,50))
        self.assertEqual((cfg.warmup_epochs,cfg.moe_entropy_warmup_epochs),(10,30))
        self.assertNotIn('lora_rank',cfg.__dict__)

    def test_balanced_eval(self):
        for split in ("val", "test"):
            ds = build_fewshot_dataset(data_config(self.root), split, 15, 42)
            self.assertEqual(len(ds), 15)
            self.assertEqual(sorted(Counter(c for _, c in ds.eval_episode_specs).values()), [3]*5)

    def test_support_identity(self):
        ds = build_fewshot_dataset(data_config(self.root, shot=5), 'test', 5, 42)
        episode = ds[0]
        self.assertEqual(len(set(episode['support_names'])), 5)
        self.assertNotIn(episode['query_name'], episode['support_names'])

    def test_checkpoint_rejects_non_full_models(self):
        for saved in ({'use_lora_adaptation':False},{'moe_routing_mode':'uniform'},
                      {'gr_lora_gate_mode':'global_mean'},{'lora_rank':8},
                      {'use_multiscale_refine':False},{'fewshot_backbone':'vgg16'}):
            with self.assertRaises(ValueError): validate_checkpoint_model(saved)
        validate_checkpoint_model({'use_gr_lora_gate':True,'moe_routing_mode':'prototype'})
        # Explicit mode takes precedence over a legacy alias.
        validate_checkpoint_model({'gr_lora_gate_mode':'spatial','use_gr_lora_gate':False})

    def test_checkpoint_metadata_does_not_restore_old_paths_or_protocol(self):
        spec=importlib.util.spec_from_file_location('release_eval',ROOT/'test.py')
        mod=importlib.util.module_from_spec(spec)
        with patch.object(sys,'argv',['test.py']): spec.loader.exec_module(mod)
        cfg=Config(dataset='isaid')
        before=vars(cfg).copy()
        saved={'dataset':'isaid','fold':0,'k_shot':1,'data_root':'old_machine',
               'fss_list_root':'old_lists'}
        self.assertTrue(mod._apply_checkpoint_cfg(cfg,{'cfg':saved},{}))
        self.assertEqual(vars(cfg),before)
        with self.assertRaises(ValueError): mod._apply_checkpoint_cfg(cfg,{'cfg':{'fold':1}}, {})

    def test_cli_defaults_follow_selected_config(self):
        import train
        with patch.object(train,'Config',lambda:Config(init_loss_weight=0.7,grad_clip_norm=2,moe_entropy_warmup_epochs=12)), \
             patch.object(sys,'argv',['train.py']):
            args=train.parse_args()
        self.assertEqual((args.init_loss_weight,args.grad_clip_norm,args.moe_entropy_warmup_epochs),(0.7,2,12))

    def test_small_full_model_forward_backward(self):
        with contextlib.redirect_stdout(io.StringIO()):
            torch.manual_seed(42)
            model=offline_model(Config(image_size=64,sam_checkpoint='unused'))
            model.train()
            masks=torch.zeros(1,1,1,64,64);masks[:,:,:,8:56,8:56]=1
            out=model(torch.rand(1,1,3,64,64),masks,torch.rand(1,3,64,64))
            out['M_ref'].mean().backward()
        self.assertEqual(tuple(out['M_ref'].shape),(1,1,64,64))
        self.assertTrue(torch.isfinite(out['M_ref']).all())
        self.assertIsNotNone(model.multi_refine.mask_delta.weight.grad)
        self.assertIsNotNone(model.sam.image_encoder.blocks[23].attn.qkv.lora_q_B[0].weight.grad)
        self.assertFalse(any(p.requires_grad for p in model.sam.mask_decoder.parameters()))

    def test_synthetic_train_save_and_strict_eval(self):
        import train
        spec=importlib.util.spec_from_file_location('release_eval_smoke',ROOT/'test.py')
        evaluation=importlib.util.module_from_spec(spec)
        with patch.object(sys,'argv',['test.py']): spec.loader.exec_module(evaluation)
        import models.resnet_encoder as encoder
        import segment_anything
        from fixtures import small_sam
        original=encoder.resnet50
        args=['train.py','--dataset','isaid','--data-root',str(self.root/'isaid'),
              '--fss-list-root',str(self.root/'isaid_lists'),'--image-size','64',
              '--epochs','1','--episodes-per-epoch','4','--val-episodes','4',
              '--batch-size','2','--num-workers','0','--device','cpu',
              '--save-dir',str(self.root/'outputs'),'--exp-tag','smoke']
        with patch.dict(segment_anything.sam_model_registry,{'vit_h':small_sam}), \
             patch.object(encoder,'resnet50',side_effect=lambda weights:original(weights=None)), \
             patch.object(sys,'argv',args), contextlib.redirect_stdout(io.StringIO()):
            train.main()
            checkpoint=self.root/'outputs/isaid/fold0/shot1/smoke_best.pth'
            self.assertTrue(checkpoint.exists())
            cfg=data_config(self.root,'isaid')
            cfg.batch_size=2
            cfg.test_episodes_per_fold=5
            result=evaluation.test_one_fold(cfg,str(checkpoint),export_identities=True)
        self.assertEqual(result['episode_count'],result['protocol']['dataset_length'])
        self.assertEqual(len(result['episode_identities']),result['episode_count'])
        self.assertEqual(result['protocol']['query_sampling'],'class_balanced')


if __name__=='__main__': unittest.main()
