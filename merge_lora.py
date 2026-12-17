"""
LoRA로 학습한 체크포인트를, LoRA를 모르는 원본 스크립트(val.py, val_make.py,
generate_submission.py 등)에서 바로 쓸 수 있는 평범한 체크포인트로 변환한다.

동작: LoRA 구조로 모델을 만들고 체크포인트를 로드한 뒤, 학습된 A/B를 원본 가중치에
합쳐서(merge) 다시 순수 nn.Linear로 되돌리고, 그 state_dict를 저장한다.
merge 이후엔 --lora_rank 같은 추가 옵션 없이, 그냥 일반 체크포인트처럼 쓰면 된다.

사용법:
  python merge_lora.py \
      --config configs/train/train_make.yaml \
      --lora_ckpt lora_run/epoch=05.ckpt \
      --lora_rank 32 \
      --out lora_run/epoch=05_merged.ckpt

  # train_lora_all.py로 학습한 거면:
  python merge_lora.py --config ... --lora_ckpt ... --lora_rank 8 --lora_all --out ...

  # train_lora_ffn.py(FFN까지 포함)로 학습한 거면:
  python merge_lora.py --config ... --lora_ckpt ... --lora_rank 8 --lora_ffn --out ...

병합 후 확인:
  python val_make.py --config configs/validation/val_make_q.yaml --pretrain_ckpt lora_run/epoch=05_merged.ckpt
  python evaluation/generate_submission.py --data_dir data/test_public --ckpt lora_run/epoch=05_merged.ckpt --out submission.npz
"""
from argparse import ArgumentParser
import torch
from smart.utils.config import load_config_act
from smart.model import SMART
from smart.utils.log import Logging
from smart.layers.lora import apply_lora, merge_lora

LORA_TARGETS_BASIC = ('to_q', 'to_k', 'to_v', 'to_out')
LORA_TARGETS_ALL = ('to_q', 'to_k', 'to_v', 'to_out', 'to_k_r', 'to_v_r', 'to_s', 'to_g')
LORA_TARGETS_FFN = LORA_TARGETS_ALL + ('ff_mlp',)

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--lora_ckpt', type=str, required=True,
                        help='LoRA로 학습된 체크포인트 (lora_A/lora_B 키 포함)')
    parser.add_argument('--lora_rank', type=int, required=True,
                        help='체크포인트를 만들 때 썼던 것과 반드시 동일한 rank')
    parser.add_argument('--lora_all', action='store_true',
                        help='train_lora_all.py로 학습한 체크포인트면 켤 것')
    parser.add_argument('--lora_ffn', action='store_true',
                        help='train_lora_ffn.py(FFN까지 포함)로 학습한 체크포인트면 켤 것')
    parser.add_argument('--out', type=str, required=True, help='병합된 체크포인트 저장 경로')
    parser.add_argument('--cpu', action='store_true',
                        help='GPU 대신 CPU에서 병합(느리지만 학습이 GPU를 쓰는 중에도 안전하게 '
                             '같이 돌릴 수 있음). merge는 단순 행렬 덧셈이라 CPU로도 충분히 빠름.')
    args = parser.parse_args()

    config = load_config_act(args.config)
    model = SMART(config.Model)

    if args.lora_ffn:
        targets = LORA_TARGETS_FFN
    elif args.lora_all:
        targets = LORA_TARGETS_ALL
    else:
        targets = LORA_TARGETS_BASIC
    apply_lora(model, rank=args.lora_rank, target_modules=targets)

    logger = Logging().log(level='DEBUG')
    model.load_params_from_file(filename=args.lora_ckpt, logger=logger, to_cpu=args.cpu)

    merge_lora(model)

    torch.save({'state_dict': model.state_dict()}, args.out)
    print(f'병합된 체크포인트 저장 완료: {args.out}')

    # 검산: 병합된 state_dict를 val.py 등이 기대하는 "순수 Linear" 구조로 다시
    # 로드해봐서, lora_A/lora_B 키가 하나도 안 남았는지 확인.
    fresh_model = SMART(config.Model)
    fresh_model.load_params_from_file(filename=args.out, logger=logger)
    remaining_lora_keys = [k for k in fresh_model.state_dict() if 'lora_' in k]
    print(f'검산: 순수 모델로 재로드 시 남은 lora_ 키 개수 = {len(remaining_lora_keys)} (0이어야 정상)')
