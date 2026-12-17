"""
LoRA로 학습한 체크포인트를 검증하는 전용 스크립트. val_make.py는 LoRA 구조를 몰라서,
LoRA 체크포인트를 그냥 로드하면 lora_A/lora_B/base.weight 키를 다 무시하고 원본
attention 가중치도 못 채운 채로(사실상 랜덤 초기화 상태로) 검증하게 되는 문제가 있었음.

핵심: apply_lora()를 "로드 전"에 호출해서 모델 구조를 체크포인트와 미리 맞춰놔야 함
(train_lora.py는 반대로 baseline처럼 LoRA가 없는 체크포인트를 "로드 후"에 LoRA를
씌우는 거라 순서가 다름 — 헷갈리지 말 것).

사용법:
  python val_lora.py \
      --config configs/validation/val_make_q.yaml \
      --pretrain_ckpt lora_run/epoch=00.ckpt \
      --lora_rank 32
  (train_lora_all.py로 학습한 체크포인트면 --lora_all, train_lora_ffn.py로 학습한
   체크포인트면 --lora_ffn을 같이 줄 것)
"""
from argparse import ArgumentParser
import torch
import pytorch_lightning as pl
from torch_geometric.loader import DataLoader
from smart.datasets.scalable_dataset import MultiDataset
from smart.model import SMART
from smart.transforms import WaymoTargetBuilder
from smart.utils.config import load_config_act
from smart.utils.log import Logging
from smart.layers.lora import apply_lora

LORA_TARGETS_BASIC = ('to_q', 'to_k', 'to_v', 'to_out')
LORA_TARGETS_ALL = ('to_q', 'to_k', 'to_v', 'to_out', 'to_k_r', 'to_v_r', 'to_s', 'to_g')
LORA_TARGETS_FFN = LORA_TARGETS_ALL + ('ff_mlp',)

if __name__ == '__main__':
    pl.seed_everything(2, workers=True)
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, default="configs/validation/validation_baseline_official_val.yaml")
    parser.add_argument('--pretrain_ckpt', type=str, required=True,
                        help='LoRA로 학습된 체크포인트 경로 (lora_A/lora_B 키를 포함한 것)')
    parser.add_argument('--lora_rank', type=int, required=True,
                        help='체크포인트를 만들 때 썼던 것과 반드시 동일한 rank')
    parser.add_argument('--lora_all', action='store_true',
                        help='train_lora_all.py(to_k_r/to_v_r/to_s/to_g까지 포함)로 학습한 '
                             '체크포인트면 이 플래그를 켤 것. 안 켜면 train_lora.py(Q/K/V/Out만) 기준.')
    parser.add_argument('--lora_ffn', action='store_true',
                        help='train_lora_ffn.py(FFN까지 포함)로 학습한 체크포인트면 이 플래그를 켤 것.')
    args = parser.parse_args()
    # load_params_from_file은 shape 불일치 키를 조용히 무시하므로, rank를 틀리면 LoRA가 빠진 채로
    # 평가됨 — 체크포인트의 실제 rank와 일치하는지 먼저 확인.
    _sd = torch.load(args.pretrain_ckpt, map_location='cpu', weights_only=False)['state_dict']
    _ranks = {v.shape[0] for k, v in _sd.items() if k.endswith('lora_A')}
    if _ranks != {args.lora_rank}:
        raise SystemExit(f'--lora_rank {args.lora_rank} 가 체크포인트의 rank {sorted(_ranks) or "없음(lora_A 키 없음)"} 와 다릅니다.')
    del _sd
    config = load_config_act(args.config)

    data_config = config.Dataset
    val_dataset = {
        "scalable": MultiDataset,
    }[data_config.dataset](root=data_config.root, split='val',
                           raw_dir=data_config.val_raw_dir,
                           processed_dir=data_config.val_processed_dir,
                           transform=WaymoTargetBuilder(config.Model.num_historical_steps, config.Model.decoder.num_future_steps))
    dataloader = DataLoader(val_dataset, batch_size=data_config.batch_size, shuffle=False, num_workers=data_config.num_workers,
                            pin_memory=data_config.pin_memory, persistent_workers=True if data_config.num_workers > 0 else False)

    model = SMART(config.Model)
    # 반드시 로드 "전"에 LoRA 구조를 먼저 만들어서, 체크포인트의 lora_A/lora_B/base.weight
    # 키가 모델 구조와 정확히 맞물리게 함.
    if args.lora_ffn:
        targets = LORA_TARGETS_FFN
    elif args.lora_all:
        targets = LORA_TARGETS_ALL
    else:
        targets = LORA_TARGETS_BASIC
    apply_lora(model, rank=args.lora_rank, target_modules=targets)

    logger = Logging().log(level='DEBUG')
    model.load_params_from_file(filename=args.pretrain_ckpt, logger=logger)

    trainer_config = config.Trainer
    model.inference_token = True
    model.noise = False

    trainer = pl.Trainer(accelerator=trainer_config.accelerator,
                         devices=trainer_config.devices,
                         num_sanity_val_steps=0)
    trainer.validate(model, dataloader)
