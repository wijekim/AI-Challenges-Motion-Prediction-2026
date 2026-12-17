"""
롤아웃 개수(k)와 mode0 디코딩 방식별 추론 FLOPs(공식 measure_flops.py 와 같은 torch.profiler 방식)를 잰다.
  python tools/flops_variants.py --ckpt black_well/epoch=29.ckpt --beam 100 --scenes 5 --ks 6 12 24
k 개 replica를 한 배치로 돌린다(generate_submission.infer_batch 와 동일, 맵 인코딩은 replica 간 공유).
출력은 k=6 대비 배율 — 공식 컷오프는 baseline(821.6 GFLOPs, k=6)의 3.0배.
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, 'evaluation'))
sys.path.insert(0, _ROOT)
from generate_submission import build_dataset, build_model, infer_batch, make_batch, prepare_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', default=os.path.join(_ROOT, '..', 'data/processed/val_quick'))
    ap.add_argument('--config', default=os.path.join(_ROOT, 'configs/validation/val_make_q.yaml'))
    ap.add_argument('--beam', type=int, default=100)
    ap.add_argument('--scenes', type=int, default=5)
    ap.add_argument('--ks', type=int, nargs='+', default=[6, 12, 24])
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    model = build_model(args.config, args.ckpt, args.device)
    dec = model.encoder.agent_encoder
    dec.beam_size = args.beam
    ds = build_dataset(os.path.abspath(args.data_dir))
    ds.token_processor.noise = False
    configs = [(k, 'top1') for k in args.ks] + [(6, 'mbr')]
    res = {c: [] for c in configs}
    done, idx = 0, 0
    while done < args.scenes and idx < len(ds):
        scene, ids, d0, num_agents = prepare_scene(ds, idx)
        idx += 1
        if len(ids) == 0:
            continue
        tmp = {}
        try:
            for (k, mode0) in configs:
                dec.mode0_decode = mode0
                batch = make_batch(d0, k, args.device)
                infer_batch(model, batch, num_agents, k, 0)
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_flops=True) as prof:
                    infer_batch(model, batch, num_agents, k, 0)
                tmp[(k, mode0)] = sum(e.flops for e in prof.key_averages() if e.flops) / 1e9
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f'  scene {scene[:40]} OOM -> 건너뜀', flush=True)
            continue
        for c in configs:
            res[c].append(tmp[c])
        done += 1
        print(f'  scene {scene[:44]} agents={num_agents}: ' + ' '.join(f'{c[0]}{"m" if c[1]=="mbr" else ""}:{tmp[c]:.0f}G' for c in configs), flush=True)
    base = np.mean(res[(6, 'top1')])
    print(f'\nbeam={args.beam}, {done}개 씬 평균 (k=6 기본 = {base:.1f} GFLOPs → 컷오프는 이 값의 3.0배 기준)')
    print(f'{"설정":12s} {"GFLOPs":>9s} {"k=6 대비":>9s}')
    for c in configs:
        m = np.mean(res[c])
        print(f'k={c[0]:<3d}{"MBR" if c[1] == "mbr" else "   "}     {m:9.1f} {m / base:8.2f}x')


if __name__ == '__main__':
    main()
