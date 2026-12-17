"""
에이전트 드롭아웃(ADAPT, arxiv 2307.14187)만 적용하는 전용 학습 스크립트.
train_freez.py는 freeze_map/LoRA 등 여러 옵션이 섞여있어서 헷갈릴 수 있어서,
"풀 파인튜닝 + 에이전트 드롭아웃"만 깔끔하게 쓰는 용도로 분리.

동작: 아무것도 얼리지 않음(map_encoder + agent_encoder 전체 학습) — 다른 실험들과
비교할 "베이스라인" 조합. 학습 때만(self.training) 확률 --agent_dropout_p로
에이전트를 통째로 a2a_attn(에이전트간 상호작용) 그래프에서 랜덤 제외해서
occlusion(가려짐/미탐지) 강건성을 학습시킴. t_attn(자기 과거)/pt2a_attn(맵)은 안 건드림.

검증/추론 시(model.eval())에는 self.training이 False가 되어 자동으로 완전히 비활성화됨
— 별도 처리 필요 없음, 기존 val.py/val_make.py/generate_submission.py 그대로 사용 가능.

ADAPT 논문 기준: Argoverse에서 minADE6 0.675 -> 0.668로 개선된 것으로 검증된 방법
(scale/multi-agent 학습과 번들이긴 하지만, 오늘 확인한 SMART 관련 방안들 중 유일하게
minADE 기준 외부 검증 근거가 있는 방법).

사용법:
  python train_agent_dropout.py \
      --config configs/train/train_make.yaml \
      --pretrain_ckpt checkpoints/baseline.ckpt \
      --save_ckpt_path agent_dropout_run \
      --agent_dropout_p 0.1

  # 이어서 재개 (그때와 동일한 --agent_dropout_p를 반드시 같이 줄 것 — 재현성 목적,
  # 값 자체가 체크포인트에 저장되는 건 아니라 스크립트 인자로 맞춰줘야 함)
  python train_agent_dropout.py \
      --config configs/train/train_make.yaml \
      --ckpt_path agent_dropout_run/epoch=05.ckpt \
      --save_ckpt_path agent_dropout_run \
      --agent_dropout_p 0.1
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
    parser.add_argument('--agent_dropout_p', type=float, default=0.1,
                        help='에이전트를 a2a_attn 그래프에서 제외할 확률. ADAPT 논문 기본값 0.1.')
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

    # 아무것도 안 얼림 — 풀 파인튜닝. 에이전트 드롭아웃만 켬.
    model.encoder.agent_encoder.agent_dropout_p = args.agent_dropout_p

    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())
    print(f'[train_agent_dropout] agent_dropout_p={args.agent_dropout_p} / '
         f'풀 파인튜닝: {trainable_n:,} / 전체 {total_n:,} ({100*trainable_n/total_n:.1f}% 학습)')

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
