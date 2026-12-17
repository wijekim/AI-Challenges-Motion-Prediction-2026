"""
train_freeze_map.py의 변형 — map_encoder를 통째로 얼리는 대신, x_pt(에이전트 쪽으로
넘어가는 실제 맵 특징)를 만드는 pt2pt_layers만 열고 나머지(embedding들, token_predict_head)는
계속 얼려둔다. --pt2pt_layers로 3개(인덱스 0,1,2) 중 몇 개/어느 인덱스를 열지 고를 수 있다
(기본값: 마지막 1개, 출력에 가까운 레이어부터 여는 게 관례).

이유: map_decoder.py의 forward를 보면 token_predict_head는 map_cls_loss(보조 손실) 계산에만
쓰이고 x_pt 자체를 바꾸는 데는 관여하지 않는다 — agent_encoder로 넘어가는 건 오직
pt2pt_layers를 거친 x_pt뿐이다. 그래서 "RoadNet이 agent 예측에 실제로 영향을 주는 방식"을
바꾸고 싶다면 pt2pt_layers만 여는 게 맞고, token_predict_head까지 열어봤자 map_cls_loss
숫자만 좋아질 뿐 agent 쪽엔 영향이 없다.

agent_encoder는 손 안 대서 기본값(전부 학습 가능) 그대로 — train_freeze_map.py와 동일하게
MotionNet 전체를 학습한다.

동결: map_encoder의 embedding들(type_pt_emb 등) + token_predict_head + pt2pt_layers 중 지정 안 한 나머지
학습: map_encoder의 pt2pt_layers 중 --pt2pt_layers로 지정한 인덱스 + agent_encoder 전체

사용법:
  # 기본값: pt2pt_layers[2](마지막 1개)만 열기
  python train_map_pt2pt.py \
      --config configs/train/train_make.yaml \
      --pretrain_ckpt checkpoints/baseline.ckpt \
      --save_ckpt_path map_pt2pt_run

  # 3개 다 열기(원래 버전과 동일)
  python train_map_pt2pt.py ... --pt2pt_layers 0,1,2

  # 이어서 재개 (그때와 동일한 --pt2pt_layers를 반드시 같이 줄 것)
  python train_map_pt2pt.py \
      --config configs/train/train_make.yaml \
      --ckpt_path map_pt2pt_run/epoch=05.ckpt \
      --save_ckpt_path map_pt2pt_run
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
    parser.add_argument('--pt2pt_layers', type=str, default='2',
                        help='열어둘 pt2pt_layers 인덱스(0,1,2 중), 쉼표로 구분. 기본값 "2"(마지막 1개만).')
    args = parser.parse_args()
    open_layer_idx = [int(x) for x in args.pt2pt_layers.split(',')]

    config = load_config_act(args.config)
    Data_config = config.Dataset
    datamodule = MultiDataModule(**vars(Data_config))

    if args.pretrain_ckpt == "":
        model = SMART(config.Model)
    else:
        logger = Logging().log(level='DEBUG')
        model = SMART(config.Model)
        model.load_params_from_file(filename=args.pretrain_ckpt, logger=logger)

    # map_encoder 전체를 일단 얼린 뒤, x_pt를 만드는 pt2pt_layers 중 지정한 인덱스만 다시 풀어줌.
    # token_predict_head/embedding들은 agent_encoder로 안 넘어가는 막다른 가지라 계속 동결.
    model.encoder.map_encoder.requires_grad_(False)
    model.encoder.map_encoder.eval()
    pt2pt_open = [model.encoder.map_encoder.pt2pt_layers[i] for i in open_layer_idx]
    for layer in pt2pt_open:
        layer.requires_grad_(True)
    # agent_encoder는 손 안 댐 — 기본값(전부 학습 가능) 그대로.

    # PL이 매 epoch 시작 시 model.train()을 호출하며 map_encoder까지 전부 train 모드로
    # 되돌리므로, map_encoder는 eval 유지하되 지정한 pt2pt_layers만 다시 train으로 되돌린다.
    _orig_train = model.train
    def _train_keep_map_mostly_frozen(mode=True):
        _orig_train(mode)
        model.encoder.map_encoder.eval()
        if mode:
            for layer in pt2pt_open:
                layer.train()
        return model
    model.train = _train_keep_map_mostly_frozen

    pt2pt_n = sum(p.numel() for layer in pt2pt_open for p in layer.parameters())
    map_frozen_n = sum(p.numel() for p in model.encoder.map_encoder.parameters()) - pt2pt_n
    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())
    print(f'[train_map_pt2pt] pt2pt_layers 중 연 인덱스: {open_layer_idx} / '
         f'map_encoder 내 동결(embedding+head+나머지 pt2pt): {map_frozen_n:,} params / '
         f'연 pt2pt_layers 학습: {pt2pt_n:,} params / '
         f'전체 학습 대상(agent_encoder 포함): {trainable_n:,} / 전체 {total_n:,} '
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
