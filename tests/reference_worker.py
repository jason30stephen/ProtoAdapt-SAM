"""Emit comparable CPU results from an isolated checkout; no downloads or training runs."""
import argparse
import contextlib
import io
import sys
from pathlib import Path

import torch


def run(root, fixture):
    sys.path.insert(0, str(root))
    from fixtures import data_config, make_data, offline_model
    from datasets import build_fewshot_dataset, get_fold_splits
    from utils.losses import bce_dice_loss, boundary_loss, build_boundary_target
    from config import Config
    torch.set_num_threads(1)
    payload = {'datasets': {}, 'models': {}}
    dataset = "isaid"
    for fold in get_fold_splits(dataset):
        for shot in (1, 5):
            cfg = data_config(fixture, dataset, fold, shot)
            for split in ('train', 'val', 'test'):
                ds = build_fewshot_dataset(cfg, split=split, episodes=15, seed=42)
                if split == 'train': ds.set_epoch(2)
                episodes = [ds[i] for i in range(min(3, len(ds)))]
                payload['datasets'][f'{dataset}/{fold}/{shot}/{split}'] = {
                    'length': len(ds), 'episodes': episodes,
                    'query_indices': ds.epoch_query_indices,
                    'specs': ds.eval_episode_specs,
                }
    for shot in (1, 5):
        torch.manual_seed(735)
        cfg = Config(k_shot=shot, image_size=64, sam_checkpoint='unused', num_workers=0)
        model = offline_model(cfg)
        payload['models'][f'{shot}/state'] = {k: tuple(v.shape) for k,v in model.state_dict().items()}
        payload['models'][f'{shot}/trainable'] = [k for k,p in model.named_parameters() if p.requires_grad]
        torch.manual_seed(813)
        inputs = dict(I_s=torch.rand(1,shot,3,64,64), M_s=torch.zeros(1,shot,1,64,64), I_q=torch.rand(1,3,64,64))
        inputs['M_s'][:,:,:,8:56,8:56] = 1
        for training in (False, True):
            model.train(training)
            model.set_moe_epoch(4)
            torch.manual_seed(917)
            out = model(**inputs)
            wanted = ('M_init', 'M_ref', 'G_r', 'M_ref_logits', 'score_proto', 'score_prior', 'score_gr', 'L_moe_entropy')
            payload['models'][f'{shot}/{training}/output'] = {k:out[k].detach() for k in wanted}
            target = torch.zeros_like(out['M_ref']); target[:,:,8:56,8:56] = 1
            valid = torch.ones_like(target); valid[:,:,:2,:2]=0
            losses = [bce_dice_loss(out['M_ref'], target, valid_mask=valid),
                      bce_dice_loss(out['M_init'], target, valid_mask=valid)]
            for pred,logits in zip(out['B_lora'],out['B_lora_logits']):
                bd = torch.nn.functional.interpolate(build_boundary_target(target),size=pred.shape[-2:],mode='bilinear',align_corners=False)
                losses.append(boundary_loss(pred,bd,logits=logits,pos_weight=torch.tensor(2.),valid_mask=valid))
            payload['models'][f'{shot}/{training}/losses'] = torch.stack([v.detach() for v in losses])
            if training:
                (losses[0]+0.2*losses[1]+0.01*sum(losses[2:])+0.001*out['L_moe_entropy']).backward()
                payload['models'][f'{shot}/gradients'] = {k:p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None}
        del model
    return payload


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkout',type=Path,required=True)
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        result=run(args.checkout,args.fixture)
    torch.save(result,args.output)
    print(f'CPU reference results written: {args.output.name}')
