"""
체크포인트 가중치 평균(uniform). 같은 학습 궤적의 여러 에폭 체크포인트를 평균해 하나로 저장한다.

  python tools/average_ckpts.py --ckpts a.ckpt b.ckpt c.ckpt --out avg.ckpt

부동소수점 텐서만 평균하고, 그 외(정수 버퍼 등)는 첫 체크포인트 값을 그대로 쓴다.
출력은 {'state_dict': ...} 형식이라 val.py / generate_submission.py 의 --pretrain_ckpt/--ckpt 로 바로 쓸 수 있다.
"""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sds = [torch.load(p, map_location='cpu', weights_only=False)['state_dict'] for p in args.ckpts]
    keys = sds[0].keys()
    for p, sd in zip(args.ckpts, sds):
        assert sd.keys() == keys, f'키 불일치: {p}'
    out = {}
    for k in keys:
        if sds[0][k].is_floating_point():
            out[k] = sum(sd[k].double() for sd in sds).div(len(sds)).to(sds[0][k].dtype)
        else:
            out[k] = sds[0][k]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    torch.save({'state_dict': out}, args.out)
    print(f'{len(sds)}개 평균 -> {args.out}')


if __name__ == '__main__':
    main()
