"""
map_encoder만 동결하고 agent_encoder 전체를 학습하는 전용 스크립트.
train_freez.py는 freeze_map/train_head_only/freeze_map_partial/LoRA를 전부
옵션으로 몰아넣어서 헷갈릴 수 있어서, "map_encoder만 동결"만 깔끔하게 쓰는 용도로 분리.

동결: map_encoder 전체(pt2pt_layers 3개 + token_predict_head) — ~1.15M 파라미터
학습: agent_encoder 전체(t_attn/pt2a_attn/a2a_attn 각 6개 + token_predict_head) — ~6.0M 파라미터

사용법:
  python train_freeze_map.py \
      --config configs/train/train_make.yaml \
      --pretrain_ckpt checkpoints/baseline.ckpt \
      --save_ckpt_path freeze_map_run

  # 이미 이 방식으로 학습하던 걸 이어가려면
  python train_freeze_map.py \
      --config configs/train/train_make.yaml \
      --ckpt_path freeze_map_run/epoch=05.ckpt \
      --save_ckpt_path freeze_map_run
"""
from argparse import ArgumentParser
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from smart.utils.config import load_config_act
from smart.datamodules import MultiDataModule
from smart.model import SMART
from smart.utils.log import Logging

torch.set_float32_matmul_precision("high")


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train/train_make.yaml')
    parser.add_argument('--pretrain_ckpt', type=str, default="",
                        help='가중치만 로드(옵티마이저는 새로 시작). baseline.ckpt에서 새로 시작할 때.')
    parser.add_argument('--ckpt_path', type=str, default="",
                        help='이전 학습을 옵티마이저 상태까지 이어서 재개.')
    parser.add_argument('--save_ckpt_path', type=str, required=True)
    args = parser.parse_args()

    config = load_config_act(args.config)
    Data_config = config.Dataset
    datamodule = MultiDataModule(**vars(Data_config))

    if args.pretrain_ckpt == "":
        model = SMART(config.Model)
    else:
        logger = Logging().log(level='DEBUG')
        model = SMART(config.Model)
        model.load_params_from_file(filename=args.pretrain_ckpt, logger=logger)

    # map_encoder만 동결 — agent_encoder는 손 안 대서 기본값(전부 학습 가능) 그대로.
    model.encoder.map_encoder.requires_grad_(False)
    model.encoder.map_encoder.eval()
    # PL이 매 epoch 시작 시 model.train()을 호출하며 map_encoder까지 전부 train 모드로
    # 되돌리므로, map_encoder만 계속 eval로 유지되도록 train()을 감싼다.
    _orig_train = model.train
    def _train_keep_map_frozen(mode=True):
        _orig_train(mode)
        model.encoder.map_encoder.eval()
        return model
    model.train = _train_keep_map_frozen

    frozen_n = sum(p.numel() for p in model.encoder.map_encoder.parameters())
    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())
    print(f'[train_freeze_map] map_encoder 동결: {frozen_n:,} params / '
         f'agent_encoder 학습 대상: {trainable_n:,} params / 전체 {total_n:,} '
         f'({100*trainable_n/total_n:.1f}% 학습)')

    trainer_config = config.Trainer
    ckpt_every_n = getattr(trainer_config, 'ckpt_every_n_epochs', 1) or 1
    val_every_n = getattr(trainer_config, 'check_val_every_n_epoch', 1) or 1
    model_checkpoint = ModelCheckpoint(dirpath=args.save_ckpt_path,
                                       filename="{epoch:02d}",
                                       every_n_epochs=ckpt_every_n,
                                       save_on_train_epoch_end=True,
                                       save_top_k=-1,
                                       mode='max')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    # devices=1(단일 GPU)이라 DDPStrategy는 불필요한 오버헤드 — strategy 인자 안 줌.
    trainer = pl.Trainer(accelerator=trainer_config.accelerator, devices=trainer_config.devices,
                         accumulate_grad_batches=trainer_config.accumulate_grad_batches,
                         num_nodes=trainer_config.num_nodes,
                         precision=getattr(trainer_config, 'precision', 32) or 32,
                         callbacks=[model_checkpoint, lr_monitor],
                         max_epochs=trainer_config.max_epochs,
                         num_sanity_val_steps=0,
                         gradient_clip_val=0.5,
                         check_val_every_n_epoch=val_every_n)

    if args.ckpt_path == "":
        trainer.fit(model, datamodule)
    else:
        trainer.fit(model, datamodule, ckpt_path=args.ckpt_path)
