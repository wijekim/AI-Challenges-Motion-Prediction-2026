"""
LoRA로 학습한 체크포인트(lora_A/lora_B 포함)를, val.py/generate_submission.py가
그대로 읽을 수 있는 평범한 state_dict로 병합해서 새 파일로 저장.

주의: 이 스크립트 없이 LoRA 체크포인트를 val.py에 바로 넣으면, val.py가 만드는
평범한 SMART 모델엔 lora_A/lora_B 파라미터 자체가 없어서 "Ignore key in disk
(not found in model)"로 조용히 무시되고, 사실상 원본(pretrain) 가중치 그대로
검증하게 됨(LoRA 학습 효과가 하나도 반영 안 됨) — 반드시 이 스크립트를 먼저 거칠 것.

사용법:
  python tools/merge_lora_ckpt.py \
      --config configs/train/train_make.yaml \
      --lora_ckpt lora_run/epoch=05.ckpt \
      --lora_rank 8 \
      --out lora_run/epoch=05_merged.ckpt
"""
import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from smart.utils.config import load_config_act  # noqa: E402
from smart.model import SMART  # noqa: E402
from smart.layers.lora import apply_lora, merge_lora  # noqa: E402
from smart.utils.log import Logging  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--lora_ckpt', required=True)
    ap.add_argument('--lora_rank', type=int, default=None,
                    help='생략하면 체크포인트의 lora_A 크기에서 자동 검출. 주면 체크포인트 rank와 '
                         '같은지 검증(다르면 중단 — load_params_from_file이 shape 불일치 키를 '
                         '조용히 무시해서, 틀린 rank로 진행하면 LoRA가 빠진 채 merge됨)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    sd = torch.load(args.lora_ckpt, map_location='cpu', weights_only=False)['state_dict']
    ranks = {v.shape[0] for k, v in sd.items() if k.endswith('lora_A')}
    if not ranks:
        raise SystemExit('체크포인트에 lora_A/lora_B 키가 없습니다 — LoRA로 학습한 체크포인트가 아니거나 '
                         '이미 merge된 파일입니다.')
    if len(ranks) != 1:
        raise SystemExit(f'체크포인트 안에 rank가 여러 개 섞여 있습니다: {sorted(ranks)}')
    ckpt_rank = ranks.pop()
    if args.lora_rank is not None and args.lora_rank != ckpt_rank:
        raise SystemExit(f'--lora_rank {args.lora_rank} 는 체크포인트의 rank {ckpt_rank} 와 다릅니다. '
                         f'이대로 진행하면 LoRA 가중치가 전부 무시된 채 merge됩니다. '
                         f'--lora_rank {ckpt_rank} 로 실행하거나 옵션을 생략하세요.')
    args.lora_rank = ckpt_rank
    print(f'[merge] 체크포인트 rank={ckpt_rank}')

    config = load_config_act(args.config)
    model = SMART(config.Model)
    # lora_A/lora_B 파라미터가 모델에 실제로 존재해야 체크포인트의 값이 로드됨 —
    # apply_lora를 먼저 호출해서 구조부터 만들어야 함(순서 중요).
    apply_lora(model, rank=args.lora_rank)
    model.load_params_from_file(filename=args.lora_ckpt, logger=Logging().log(level='DEBUG'))

    merge_lora(model)  # lora_A/B의 변화량을 base 가중치에 더하고 평범한 nn.Linear로 복원

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save({'state_dict': model.state_dict()}, args.out)
    print(f'병합 완료 -> {args.out}  (val.py/generate_submission.py에서 그대로 --pretrain_ckpt로 사용 가능)')


if __name__ == '__main__':
    main()
