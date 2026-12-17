
from argparse import ArgumentParser
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from smart.utils.config import load_config_act
from smart.datamodules import MultiDataModule
from smart.model import SMART
from smart.utils.log import Logging
from smart.layers.lora import apply_lora

torch.set_float32_matmul_precision("high")


if __name__ == '__main__':
    parser = ArgumentParser()
    Predictor_hash = {"smart": SMART, }
    parser.add_argument('--config', type=str, default='configs/train/train_scalable.yaml')
    parser.add_argument('--pretrain_ckpt', type=str, default="")
    parser.add_argument('--ckpt_path', type=str, default="")
    parser.add_argument('--save_ckpt_path', type=str, default="")
    parser.add_argument('--freeze_map', action='store_true',
                        help='roadnet(map_encoder) 동결, agent_encoder(motion)만 학습. --pretrain_ckpt와 함께 사용')
    parser.add_argument('--train_head_only', action='store_true',
                        help='map_encoder + agent_encoder 표현부(임베딩/attention) 전부 동결, '
                             'token_predict_head(최종 분류 레이어)만 학습. --freeze_map보다 훨씬 가벼움')
    parser.add_argument('--freeze_map_partial', action='store_true',
                        help='map_encoder 대부분 동결하되, 마지막 pt2pt_layer + map 쪽 '
                             'token_predict_head만 학습 가능하게 풀어둠 (map_cls_loss가 실제로 '
                             '학습 신호를 줄 수 있게). agent_encoder는 freeze_map처럼 전부 학습.')
    parser.add_argument('--use_lora', action='store_true',
                        help='전체를 동결하고, 모든 attention 레이어(to_q/to_k/to_v/to_out)에 '
                             'LoRA(저랭크 A/B 행렬)만 학습 가능하게 삽입. 두 token_predict_head는 '
                             '별도로 전부 학습 가능하게 둠. 풀파인튜닝보다 훨씬 적은 파라미터로 '
                             '표현을 조금씩 조정할 수 있음.')
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='--use_lora 사용 시 LoRA 저랭크 차원(A/B 행렬의 rank)')
    parser.add_argument('--agent_dropout', type=float, default=0.0,
                        help='ADAPT(arxiv 2307.14187) 방식 에이전트 드롭아웃 — 학습 때만 이 확률로 '
                             '에이전트를 통째로 a2a_attn 상호작용 그래프에서 제외(서로 안 보이게). '
                             'occlusion(가려짐/미탐지) 강건성용. 위 freeze/lora 옵션과 자유롭게 병행 가능. '
                             '기본 0.0(끔), ADAPT는 0.1을 씀.')
    args = parser.parse_args()
    config = load_config_act(args.config)
    Predictor = Predictor_hash[config.Model.predictor]
    # devices=1(단일 GPU)이라 DDPStrategy(find_unused_parameters=True)는 불필요한 오버헤드였음 —
    # 매 스텝 autograd 그래프 전체를 훑는 find_unused_parameters 비용 + NCCL 통신 계층 셋업이
    # 단일 GPU엔 아무 이득 없이 부하만 줌. strategy 인자를 안 주면 PL이 devices=1에 맞는
    # SingleDeviceStrategy를 자동으로 씀.
    Data_config = config.Dataset
    datamodule = MultiDataModule(**vars(Data_config))

    if args.pretrain_ckpt == "":
        model = Predictor(config.Model)
    else:
        logger = Logging().log(level='DEBUG')
        model = Predictor(config.Model)
        model.load_params_from_file(filename=args.pretrain_ckpt,
                                    logger=logger)

    if args.agent_dropout > 0:
        model.encoder.agent_encoder.agent_dropout_p = args.agent_dropout
        print(f'[agent_dropout] p={args.agent_dropout} — 학습 때만 a2a_attn 그래프에서 '
             f'에이전트를 이 확률로 랜덤 제외함')

    if args.train_head_only:
        # 전체 동결 후 head만 다시 켬 — freeze_map보다 범위가 넓은 동결.
        model.requires_grad_(False)
        model.eval()
        head = model.encoder.agent_encoder.token_predict_head
        head.requires_grad_(True)
        head.train()
        # PL이 매 epoch 시작 시 model.train()을 호출해 전체를 train 모드로 되돌리므로,
        # head만 train 모드로 켜지고 나머지는 계속 eval로 유지되도록 train()을 감싼다.
        _orig_train = model.train
        def _train_keep_head_only(mode=True):
            _orig_train(False)
            head.train(mode)
            return model
        model.train = _train_keep_head_only

        trainable_n = sum(p.numel() for p in head.parameters())
        frozen_n = sum(p.numel() for p in model.parameters()) - trainable_n
        print(f'[train_head_only] token_predict_head만 학습: {trainable_n:,} params / '
             f'나머지 동결: {frozen_n:,} params')
    elif args.freeze_map:
        model.encoder.map_encoder.requires_grad_(False)
        model.encoder.map_encoder.eval()
        # PL이 매 epoch 시작 시 model.train()을 호출하며 하위 모듈을 전부 train 모드로
        # 되돌리므로, map_encoder만 계속 eval 모드로 유지되도록 train()을 감싼다.
        _orig_train = model.train
        def _train_keep_map_frozen(mode=True):
            _orig_train(mode)
            model.encoder.map_encoder.eval()
            return model
        model.train = _train_keep_map_frozen

        frozen_n = sum(p.numel() for p in model.encoder.map_encoder.parameters())
        trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'[freeze_map] map_encoder 동결: {frozen_n:,} params / 학습 대상: {trainable_n:,} params')
    elif args.freeze_map_partial:
        model.encoder.map_encoder.requires_grad_(False)
        model.encoder.map_encoder.eval()
        last_map_layer = model.encoder.map_encoder.pt2pt_layers[-1]
        map_head = model.encoder.map_encoder.token_predict_head
        last_map_layer.requires_grad_(True)
        map_head.requires_grad_(True)
        last_map_layer.train()
        map_head.train()
        # PL이 매 epoch 시작 시 model.train()을 호출하며 map_encoder 전체를 train 모드로
        # 되돌리므로, map_encoder는 계속 eval로 유지하되 마지막 레이어+head만 다시 train으로 켠다.
        _orig_train = model.train
        def _train_keep_map_partial_frozen(mode=True):
            _orig_train(mode)
            model.encoder.map_encoder.eval()
            last_map_layer.train(mode)
            map_head.train(mode)
            return model
        model.train = _train_keep_map_partial_frozen

        map_trainable_n = (sum(p.numel() for p in last_map_layer.parameters())
                           + sum(p.numel() for p in map_head.parameters()))
        total_trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_frozen_n = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        print(f'[freeze_map_partial] map_encoder 중 마지막 pt2pt_layer+token_predict_head만 학습: '
             f'{map_trainable_n:,} params / 전체 학습 대상: {total_trainable_n:,} params / '
             f'동결: {total_frozen_n:,} params')
    elif args.use_lora:
        model.requires_grad_(False)
        # 모든 attention 레이어(t_attn/pt2a_attn/a2a_attn/pt2pt)의 to_q/to_k/to_v/to_out을
        # LoRALinear로 교체 — 원본은 얼리고 저랭크 A/B만 학습.
        lora_params = apply_lora(model, rank=args.lora_rank)
        for p in lora_params:
            p.requires_grad_(True)
        # 두 token_predict_head(agent/map)는 원래 크기가 작으니 LoRA 없이 그냥 통째로 학습 가능하게 둠.
        model.encoder.agent_encoder.token_predict_head.requires_grad_(True)
        model.encoder.map_encoder.token_predict_head.requires_grad_(True)
        # LoRA는 freeze_map류와 달리 특정 서브모듈을 eval 고정할 필요가 없음(원본 Linear에
        # dropout이 붙어있지 않아서, 모델 전체가 평소처럼 train() 모드로 있어도 무방).

        lora_n = sum(p.numel() for p in lora_params)
        head_n = (sum(p.numel() for p in model.encoder.agent_encoder.token_predict_head.parameters())
                 + sum(p.numel() for p in model.encoder.map_encoder.token_predict_head.parameters()))
        total_trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_n = sum(p.numel() for p in model.parameters())
        print(f'[use_lora] rank={args.lora_rank}: LoRA {lora_n:,} + head {head_n:,} '
             f'= 학습 대상 {total_trainable_n:,} / 전체 {total_n:,} params')

    trainer_config = config.Trainer
    # getattr(...)는 yaml 키는 있는데 값이 비어있으면(None) 기본값 대신 None을 그대로
    # 반환하는 함정이 있어서, `or 기본값`으로 한 번 더 방어.
    ckpt_every_n = getattr(trainer_config, 'ckpt_every_n_epochs', 1) or 1
    val_every_n = getattr(trainer_config, 'check_val_every_n_epoch', 1) or 1
    model_checkpoint = ModelCheckpoint(dirpath=args.save_ckpt_path,
                                       filename="{epoch:02d}",
                                    #    monitor='val_cls_acc',
                                       every_n_epochs=ckpt_every_n,
                                       save_on_train_epoch_end=True,  # val과 무관하게 train epoch 끝마다 저장(val 주기가 길어도 ckpt 보장)
                                       save_top_k=-1,
                                       mode='max')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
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
        trainer.fit(model,
                    datamodule)
    else:
        trainer.fit(model,
                    datamodule,
                    ckpt_path=args.ckpt_path)
