
from argparse import ArgumentParser
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from smart.utils.config import load_config_act
from smart.datamodules import MultiDataModule
from smart.model import SMART
from smart.utils.log import Logging
from smart.utils.callbacks import EmptyCacheCallback

torch.set_float32_matmul_precision("high")


if __name__ == '__main__':
    parser = ArgumentParser()
    Predictor_hash = {"smart": SMART, }
    parser.add_argument('--config', type=str, default='configs/train/train_scalable.yaml')
    parser.add_argument('--pretrain_ckpt', type=str, default="")
    parser.add_argument('--ckpt_path', type=str, default="")
    parser.add_argument('--save_ckpt_path', type=str, default="")
    parser.add_argument('--seed', type=int, default=None, help='주면 seed_everything(seed, workers=True) — 실험 간 데이터 순서를 맞출 때')
    args = parser.parse_args()
    if args.seed is not None:
        pl.seed_everything(args.seed, workers=True)
    config = load_config_act(args.config)
    Predictor = Predictor_hash[config.Model.predictor]
    # devices=1(단일 GPU)이라 DDPStrategy(find_unused_parameters=True)는 불필요한 오버헤드였음 —
    # 매 스텝 autograd 그래프 전체를 훑는 find_unused_parameters 비용 + NCCL 통신 계층 셋업이
    # 단일 GPU엔 아무 이득 없이 부하만 줌. strategy 인자를 안 주면 PL이 devices=1에 맞는
    # SingleDeviceStrategy를 자동으로 씀 (train_freez.py와 동일하게 정리).
    Data_config = config.Dataset
    datamodule = MultiDataModule(**vars(Data_config))

    if args.pretrain_ckpt == "":
        model = Predictor(config.Model)
    else:
        logger = Logging().log(level='DEBUG')
        model = Predictor(config.Model)
        model.load_params_from_file(filename=args.pretrain_ckpt,
                                    logger=logger)
    trainer_config = config.Trainer
    # getattr(...)는 yaml 키는 있는데 값이 비어있으면(None) 기본값 대신 None을 그대로
    # 반환하는 함정이 있어서, `or 기본값`으로 한 번 더 방어(train_freez.py와 동일).
    ckpt_every_n = getattr(trainer_config, 'ckpt_every_n_epochs', 1) or 1
    val_every_n = getattr(trainer_config, 'check_val_every_n_epoch', 1) or 1
    ckpt_every_steps = getattr(trainer_config, 'ckpt_every_n_steps', 0) or 0
    if ckpt_every_steps:
        # 짧은 실험용: 에폭 대신 N 스텝마다 저장(예: 2000스텝, 4000스텝 시점 비교)
        model_checkpoint = ModelCheckpoint(dirpath=args.save_ckpt_path,
                                           filename="{step:06d}",
                                           every_n_train_steps=ckpt_every_steps,
                                           save_on_train_epoch_end=False,
                                           save_top_k=-1)
    else:
        model_checkpoint = ModelCheckpoint(dirpath=args.save_ckpt_path,
                                           filename="{epoch:02d}",
                                        #    monitor='val_cls_acc',
                                           every_n_epochs=ckpt_every_n,
                                           save_on_train_epoch_end=True,  # val과 무관하게 train epoch 끝마다 저장(val 주기가 길어도 ckpt 보장)
                                           save_top_k=-1,
                                           mode='max')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    callbacks = [model_checkpoint, lr_monitor]
    empty_cache_n = getattr(trainer_config, 'empty_cache_every_n_steps', 1)
    empty_cache_n = 1 if empty_cache_n is None else empty_cache_n
    if empty_cache_n:  # 0이면 끔(기본 1=매 스텝). 배경은 smart/utils/callbacks.py 참고
        callbacks.append(EmptyCacheCallback(empty_cache_n))
    trainer = pl.Trainer(accelerator=trainer_config.accelerator, devices=trainer_config.devices,
                         accumulate_grad_batches=trainer_config.accumulate_grad_batches,
                         num_nodes=trainer_config.num_nodes,
                         precision=getattr(trainer_config, 'precision', 32) or 32,
                         # 에폭당 학습/검증 데이터 비율(1.0=전체). CAT-K처럼 스텝이 느린 실험을
                         # 짧게 A/B 비교할 때 사용 — train_raw_dir가 shuffle=True라 에폭마다 다른 부분집합이 뽑힘.
                         limit_train_batches=getattr(trainer_config, 'limit_train_batches', 1.0) or 1.0,
                         limit_val_batches=getattr(trainer_config, 'limit_val_batches', 1.0) or 1.0,
                         callbacks=callbacks,
                         max_epochs=trainer_config.max_epochs,
                         num_sanity_val_steps=0,
                         gradient_clip_val=0.5,
                         check_val_every_n_epoch=val_every_n)

    if args.ckpt_path == "":
        trainer.fit(model,
                    datamodule)
    else:
        trainer.fit(model,
                    datamodule,
                    ckpt_path=args.ckpt_path)
