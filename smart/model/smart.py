import contextlib
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.data import HeteroData
from smart.metrics import minADE
from smart.metrics import minFDE
from smart.metrics import TokenCls
from smart.modules import SMARTDecoder
from smart.layers import MLPLayer
from smart.utils import weight_init
from torch.optim.lr_scheduler import LambdaLR
import math
import numpy as np
import pickle
from collections import defaultdict
import os
try:  # 선택적 의존성 — Waymo sim-agents 제출 포맷 내보내기에만 필요 (본 챌린지 미사용)
    from waymo_open_dataset.protos import sim_agents_submission_pb2
except ImportError:
    sim_agents_submission_pb2 = None


def cal_polygon_contour(x, y, theta, width, length):
    left_front_x = x + 0.5 * length * math.cos(theta) - 0.5 * width * math.sin(theta)
    left_front_y = y + 0.5 * length * math.sin(theta) + 0.5 * width * math.cos(theta)
    left_front = (left_front_x, left_front_y)

    right_front_x = x + 0.5 * length * math.cos(theta) + 0.5 * width * math.sin(theta)
    right_front_y = y + 0.5 * length * math.sin(theta) - 0.5 * width * math.cos(theta)
    right_front = (right_front_x, right_front_y)

    right_back_x = x - 0.5 * length * math.cos(theta) + 0.5 * width * math.sin(theta)
    right_back_y = y - 0.5 * length * math.sin(theta) - 0.5 * width * math.cos(theta)
    right_back = (right_back_x, right_back_y)

    left_back_x = x - 0.5 * length * math.cos(theta) - 0.5 * width * math.sin(theta)
    left_back_y = y - 0.5 * length * math.sin(theta) + 0.5 * width * math.cos(theta)
    left_back = (left_back_x, left_back_y)
    polygon_contour = [left_front, right_front, right_back, left_back]

    return polygon_contour


def joint_scene_from_states(states, object_ids) -> 'sim_agents_submission_pb2.JointScene':
    if sim_agents_submission_pb2 is None:
        raise ImportError('waymo_open_dataset 미설치 — Waymo 제출 포맷 전용 기능입니다')
    states = states.numpy()
    simulated_trajectories = []
    for i_object in range(len(object_ids)):
        simulated_trajectories.append(sim_agents_submission_pb2.SimulatedTrajectory(
            center_x=states[i_object, :, 0], center_y=states[i_object, :, 1],
            center_z=states[i_object, :, 2], heading=states[i_object, :, 3],
            object_id=object_ids[i_object].item()
        ))
    return sim_agents_submission_pb2.JointScene(simulated_trajectories=simulated_trajectories)


class SMART(pl.LightningModule):

    def __init__(self, model_config) -> None:
        super(SMART, self).__init__()
        self.save_hyperparameters()
        self.model_config = model_config
        self.warmup_steps = model_config.warmup_steps
        self.lr = model_config.lr
        self.total_steps = model_config.total_steps
        self.dataset = model_config.dataset
        self.input_dim = model_config.input_dim
        self.hidden_dim = model_config.hidden_dim
        self.output_dim = model_config.output_dim
        self.output_head = model_config.output_head
        self.num_historical_steps = model_config.num_historical_steps
        self.num_future_steps = model_config.decoder.num_future_steps
        self.num_freq_bands = model_config.num_freq_bands
        self.vis_map = False
        self.noise = True
        module_dir = os.path.dirname(os.path.dirname(__file__))
        self.map_token_traj_path = os.path.join(module_dir, 'tokens/map_traj_token5.pkl')
        self.init_map_token()
        self.token_path = os.path.join(module_dir, 'tokens/cluster_frame_5_2048.pkl')
        token_data = self.get_trajectory_token()
        self.encoder = SMARTDecoder(
            dataset=model_config.dataset,
            input_dim=model_config.input_dim,
            hidden_dim=model_config.hidden_dim,
            num_historical_steps=model_config.num_historical_steps,
            num_freq_bands=model_config.num_freq_bands,
            num_heads=model_config.num_heads,
            head_dim=model_config.head_dim,
            dropout=model_config.dropout,
            num_map_layers=model_config.decoder.num_map_layers,
            num_agent_layers=model_config.decoder.num_agent_layers,
            pl2pl_radius=model_config.decoder.pl2pl_radius,
            pl2a_radius=model_config.decoder.pl2a_radius,
            a2a_radius=model_config.decoder.a2a_radius,
            time_span=model_config.decoder.time_span,
            map_token={'traj_src': self.map_token['traj_src']},
            token_data=token_data,
            token_size=model_config.decoder.token_size
        )
        self.minADE = minADE(max_guesses=1)
        self.minFDE = minFDE(max_guesses=1)
        self.TokenCls = TokenCls(max_guesses=1)

        self.test_predictions = dict()
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.map_cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        # cls_loss와 map_cls_loss를 합칠 때의 가중치. 두 loss 스케일이 다를 수 있어
        # config(Model.map_loss_weight)로 조절 가능하게 함 — 기본 1.0(동일 비율)에서 시작해
        # 로그(cls_loss/map_cls_loss)를 보고 한쪽이 압도하면 조정할 것.
        self.map_loss_weight = getattr(model_config, 'map_loss_weight', 0.1)
        self.inference_token = False
        self.rollout_num = 1
        # getattr(...)는 yaml에 키는 있는데 값이 비어있으면(None) 기본값 대신 None을 그대로
        # 반환하는 함정이 있어서, `or 0`으로 한 번 더 방어 (None이면 0으로 대체).
        self.inference_val_every_n_epochs = getattr(model_config, 'inference_val_every_n_epochs', 0) or 0
        # CAT-K(Closest-Among-Top-K, arxiv 2412.05334) closed-loop 파인튜닝 스위치.
        # num_k<=0 이면 기존 teacher-forcing 그대로(off). num_k>0 이면 agent_encoder를
        # inference()처럼 순차 롤아웃시키되, 매 스텝 top-K 후보 중 GT에 제일 가까운
        # 걸 선택해서 다음 스텝 조건으로 씀 — teacher-forcing과 실제 추론(롤아웃)의
        # 괴리(exposure bias)를 줄이기 위한 것.
        self.cat_k_num_k = int(getattr(model_config, 'cat_k_num_k', 0) or 0)
        # float(...)로 명시 캐스팅 — YAML 1.1이 소수점 없는 지수표기(1e-5)를 문자열로
        # 파싱하는 함정이 있어서, config에 실수로 "1e-5"(문자열)로 들어와도 안전하게 방어.
        self.cat_k_temp = float(getattr(model_config, 'cat_k_temp', 1e-5) or 1e-5)
        # 추론 샘플링 설정(제출/평가 config에서 지정): mode 1~5는 매 스텝 top-`inference_beam_size` 후보에서
        # 확률(온도 `inference_temp`)로 샘플링. 기본 5 / 1.0 = 기존 동작. generate_submission/measure_*가
        # 모두 build_model(config)를 쓰므로 config 한 곳만 바꾸면 추론·FLOPs·시간 측정이 같은 설정으로 돈다.
        self.encoder.agent_encoder.beam_size = int(getattr(model_config, 'inference_beam_size', 5) or 5)
        self.encoder.agent_encoder.inference_temp = float(getattr(model_config, 'inference_temp', 1.0) or 1.0)
        # 0(기본)=끔. N>6이면 generate_submission.infer_batch가 실제로는 N개 replica를 롤아웃한 뒤
        # k-medoids로 6개(challenge_rules.K_MODES)로 줄여서 제출(연산량은 N/6배로 늘어남 — FLOPs 컷오프 확인 필수).
        self.encoder.agent_encoder.rollout_n_internal = int(getattr(model_config, 'rollout_n_internal', 0) or 0)
        # 마지막 관측 시점 타깃 드롭아웃(학습 전용, 등속외삽 지름길 방지). p=0(기본)=끔.
        self.encoder.agent_encoder.last_step_dropout_p = float(getattr(model_config, 'last_step_dropout_p', 0) or 0)
        self.encoder.agent_encoder.last_step_dropout_n = int(getattr(model_config, 'last_step_dropout_n', 2) or 2)
        # DONUT(arxiv 2506.06854)식 overprediction: 같은 특징 x_a로 "두 스텝 앞" 토큰도 맞히는 보조 헤드.
        # 학습 때만 쓰고 추론엔 안 씀(헤드 키는 추론 모델에 없어서 로드 시 무시됨). weight<=0 이면 헤드 자체를 안 만듦.
        self.overpredict_weight = float(getattr(model_config, 'overpredict_weight', 0) or 0)
        if self.overpredict_weight > 0:
            self.op_head = MLPLayer(input_dim=model_config.hidden_dim, hidden_dim=model_config.hidden_dim,
                                    output_dim=model_config.decoder.token_size)
            self.op_head.apply(weight_init)

    def on_validation_epoch_start(self):
        if self.inference_val_every_n_epochs > 0:
            self.inference_token = ((self.current_epoch + 1) % self.inference_val_every_n_epochs == 0)
        # else: leave whatever was set externally (e.g. val.py)

    def get_trajectory_token(self):
        token_data = pickle.load(open(self.token_path, 'rb'))
        self.trajectory_token = token_data['token']
        self.trajectory_token_traj = token_data['traj']
        self.trajectory_token_all = token_data['token_all']
        return token_data

    def init_map_token(self):
        self.argmin_sample_len = 3
        map_token_traj = pickle.load(open(self.map_token_traj_path, 'rb'))
        self.map_token = {'traj_src': map_token_traj['traj_src'], }
        traj_end_theta = np.arctan2(self.map_token['traj_src'][:, -1, 1]-self.map_token['traj_src'][:, -2, 1],
                                    self.map_token['traj_src'][:, -1, 0]-self.map_token['traj_src'][:, -2, 0])
        indices = torch.linspace(0, self.map_token['traj_src'].shape[1]-1, steps=self.argmin_sample_len).long()
        self.map_token['sample_pt'] = torch.from_numpy(self.map_token['traj_src'][:, indices]).to(torch.float)
        self.map_token['traj_end_theta'] = torch.from_numpy(traj_end_theta).to(torch.float)
        self.map_token['traj_src'] = torch.from_numpy(self.map_token['traj_src']).to(torch.float)

    def forward(self, data: HeteroData):
        res = self.encoder(data)
        return res

    def inference(self, data: HeteroData):
        res = self.encoder.inference(data)
        return res

    def maybe_autocast(self, dtype=torch.float16):
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    def training_step(self, data, batch_idx):
        data = self.match_token_map(data)
        data = self.sample_pt_pred(data)
        if isinstance(data, Batch):
            data['agent']['av_index'] += data['agent']['ptr'][:-1]

        if self.cat_k_num_k > 0:
            # CAT-K closed-loop: agent 쪽은 순차 롤아웃(자기 예측 기반)으로 학습.
            rollout = self.encoder.training_rollout(data, num_k=self.cat_k_num_k, temp=self.cat_k_temp)
            probs, gts = [], []
            for prob, gt, m in zip(rollout['step_probs'], rollout['step_gts'], rollout['step_eval_masks']):
                if m.any():
                    probs.append(prob[m])
                    gts.append(gt[m])
            # 일반 경로(cls_loss)와 같은 reduction: 전체 유효 (agent, step) 쌍에 대한 평균.
            cls_loss = self.cls_loss(torch.cat(probs), torch.cat(gts)) if probs \
                else rollout['step_probs'][0].sum() * 0.0
            # 맵 loss는 롤아웃에 쓴 바로 그 map_enc 출력을 그대로 씀(맵 인코더 이중 실행 방지).
            map_next_token_prob = rollout['map_next_token_prob']
            map_next_token_idx_gt = rollout['map_next_token_idx_gt']
            map_next_token_eval_mask = rollout['map_next_token_eval_mask']
            map_cls_loss = self.map_cls_loss(map_next_token_prob[map_next_token_eval_mask],
                                             map_next_token_idx_gt[map_next_token_eval_mask])
            loss = cls_loss + self.map_loss_weight * map_cls_loss
            if not torch.isnan(loss):
                # 일반 경로(cls_loss/map_cls_loss/train_loss)와 같은 이름으로도 찍어서
                # 두 경로를 같은 대시보드/조건에서 비교할 수 있게 함. cat_k_cls_loss는
                # "이건 closed-loop로 계산된 값"이라는 걸 구분하기 위한 별칭으로 같이 남김.
                self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
                self.log('cls_loss', cls_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
                self.log('cat_k_cls_loss', cls_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
                self.log('map_cls_loss', map_cls_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
            return loss

        pred = self(data)
        next_token_prob = pred['next_token_prob']
        next_token_idx_gt = pred['next_token_idx_gt']
        next_token_eval_mask = pred['next_token_eval_mask']
        cls_loss = self.cls_loss(next_token_prob[next_token_eval_mask], next_token_idx_gt[next_token_eval_mask])

        map_next_token_prob = pred['map_next_token_prob']
        map_next_token_idx_gt = pred['map_next_token_idx_gt']
        map_next_token_eval_mask = pred['map_next_token_eval_mask']
        map_cls_loss = self.map_cls_loss(map_next_token_prob[map_next_token_eval_mask],
                                         map_next_token_idx_gt[map_next_token_eval_mask])

        loss = cls_loss + self.map_loss_weight * map_cls_loss

        op_loss = None
        if self.overpredict_weight > 0:
            # t 시점 특징으로 t+2 토큰 예측: 정답 = next_token_idx_gt(t+1)를 한 칸 더 당긴 것,
            # 마스크는 t+1 스텝까지 유효(=t+2 토큰이 존재)한 (agent, step)만.
            m1 = pred['next_token_eval_mask']
            m2 = m1 & m1.roll(shifts=-1, dims=1)
            m2[:, -1] = False
            if m2.any():
                gt2 = next_token_idx_gt.roll(shifts=-1, dims=1)
                op_loss = self.cls_loss(self.op_head(pred['x_a'])[m2], gt2[m2])
                loss = loss + self.overpredict_weight * op_loss

        if not torch.isnan(loss):
            self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
            self.log('cls_loss', cls_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
            self.log('map_cls_loss', map_cls_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
            if op_loss is not None:
                self.log('op_loss', op_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
        else:
            loss = loss * 0  # graph 유지하면서 gradient 0

        return loss

    def on_validation_start(self):
        self.gt = []
        self.pred = []
        self.scenario_rollouts = []
        self.batch_metric = defaultdict(list)

    def configure_optimizers(self):
        # requires_grad=True인 파라미터만 옵티마이저에 넘김. self.parameters() 전체를 넘기면
        # freeze_map/train_head_only/freeze_map_partial/LoRA처럼 대부분 동결된 상황에서도
        # AdamW가 동결된 파라미터에까지 momentum/variance 버퍼(파라미터당 2배 메모리)를
        # 할당해서 VRAM을 불필요하게 낭비함 — 특히 LoRA처럼 학습 대상이 극소수일 때 비효율이 큼.
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=self.lr)

        def lr_lambda(current_step):
            if current_step + 1 < self.warmup_steps:
                return float(current_step + 1) / float(max(1, self.warmup_steps))
            return max(
                0.0, 0.5 * (1.0 + math.cos(math.pi * (current_step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))))
            )

        lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return [optimizer], [lr_scheduler]

    def load_params_from_file(self, filename, logger, to_cpu=False):
        if not os.path.isfile(filename):
            raise FileNotFoundError

        logger.info('==> Loading parameters from checkpoint %s to %s' % (filename, 'CPU' if to_cpu else 'GPU'))
        loc_type = torch.device('cpu') if to_cpu else None
        # PyTorch 2.6부터 torch.load의 weights_only 기본값이 False→True로 바뀌어서,
        # 체크포인트에 든 일반 파이썬 객체(easydict.EasyDict 등, 학습 config 저장용)가
        # 있으면 로드가 거부됨. 우리 자신이 만든 신뢰 가능한 체크포인트이므로 명시적으로
        # weights_only=False로 지정 — PyTorch 버전과 무관하게 항상 같게 동작하도록 함.
        try:
            checkpoint = torch.load(filename, map_location=loc_type, weights_only=False)
        except TypeError:
            # weights_only 인자 자체가 없는 구버전 PyTorch(1.x대) — 이 경우 기본 동작이
            # 이미 weights_only=False와 동일하므로 인자 없이 그냥 로드.
            checkpoint = torch.load(filename, map_location=loc_type)
        model_state_disk = checkpoint['state_dict']

        version = checkpoint.get("version", None)
        if version is not None:
            logger.info('==> Checkpoint trained from version: %s' % version)

        logger.info(f'The number of disk ckpt keys: {len(model_state_disk)}')
        model_state = self.state_dict()
        model_state_disk_filter = {}
        for key, val in model_state_disk.items():
            if key in model_state and model_state_disk[key].shape == model_state[key].shape:
                model_state_disk_filter[key] = val
            else:
                if key not in model_state:
                    print(f'Ignore key in disk (not found in model): {key}, shape={val.shape}')
                else:
                    print(f'Ignore key in disk (shape does not match): {key}, load_shape={val.shape}, model_shape={model_state[key].shape}')

        model_state_disk = model_state_disk_filter

        missing_keys, unexpected_keys = self.load_state_dict(model_state_disk, strict=False)

        logger.info(f'Missing keys: {missing_keys}')
        logger.info(f'The number of missing keys: {len(missing_keys)}')
        logger.info(f'The number of unexpected keys: {len(unexpected_keys)}')
        logger.info('==> Done (total keys %d)' % (len(model_state)))

        epoch = checkpoint.get('epoch', -1)
        it = checkpoint.get('it', 0.0)

        return it, epoch

    def match_token_map(self, data):
        traj_pos = data['map_save']['traj_pos'].to(torch.float)
        traj_theta = data['map_save']['traj_theta'].to(torch.float)
        pl_idx_list = data['map_save']['pl_idx_list']
        token_sample_pt = self.map_token['sample_pt'].to(traj_pos.device)
        token_src = self.map_token['traj_src'].to(traj_pos.device)
        max_traj_len = self.map_token['traj_src'].shape[1]
        pl_num = traj_pos.shape[0]

        pt_token_pos = traj_pos[:, 0, :].clone()
        pt_token_orientation = traj_theta.clone()
        cos, sin = traj_theta.cos(), traj_theta.sin()
        rot_mat = traj_theta.new_zeros(pl_num, 2, 2)
        rot_mat[..., 0, 0] = cos
        rot_mat[..., 0, 1] = -sin
        rot_mat[..., 1, 0] = sin
        rot_mat[..., 1, 1] = cos
        traj_pos_local = torch.bmm((traj_pos - traj_pos[:, 0:1]), rot_mat.view(-1, 2, 2))
        distance = torch.sum((token_sample_pt[None] - traj_pos_local.unsqueeze(1))**2, dim=(-2, -1))
        pt_token_id = torch.argmin(distance, dim=1)

        if self.noise:
            topk_indices = torch.argsort(torch.sum((token_sample_pt[None] - traj_pos_local.unsqueeze(1))**2, dim=(-2, -1)), dim=1)[:, :8]
            sample_topk = torch.randint(0, topk_indices.shape[-1], size=(topk_indices.shape[0], 1), device=topk_indices.device)
            pt_token_id = torch.gather(topk_indices, 1, sample_topk).squeeze(-1)

        cos, sin = traj_theta.cos(), traj_theta.sin()
        rot_mat = traj_theta.new_zeros(pl_num, 2, 2)
        rot_mat[..., 0, 0] = cos
        rot_mat[..., 0, 1] = sin
        rot_mat[..., 1, 0] = -sin
        rot_mat[..., 1, 1] = cos
        token_src_world = torch.bmm(token_src[None, ...].repeat(pl_num, 1, 1, 1).reshape(pl_num, -1, 2),
                                    rot_mat.view(-1, 2, 2)).reshape(pl_num, token_src.shape[0], max_traj_len, 2) + traj_pos[:, None, [0], :]
        token_src_world_select = token_src_world.view(-1, 1024, 11, 2)[torch.arange(pt_token_id.view(-1).shape[0]), pt_token_id.view(-1)].view(pl_num, max_traj_len, 2)

        pl_idx_full = pl_idx_list.clone()
        token2pl = torch.stack([torch.arange(len(pl_idx_list), device=traj_pos.device), pl_idx_full.long()])
        count_nums = []
        for pl in pl_idx_full.unique():
            pt = token2pl[0, token2pl[1, :] == pl]
            left_side = (data['pt_token']['side'][pt] == 0).sum()
            right_side = (data['pt_token']['side'][pt] == 1).sum()
            center_side = (data['pt_token']['side'][pt] == 2).sum()
            count_nums.append(torch.Tensor([left_side, right_side, center_side]))
        count_nums = torch.stack(count_nums, dim=0)
        num_polyline = int(count_nums.max().item())
        traj_mask = torch.zeros((int(len(pl_idx_full.unique())), 3, num_polyline), dtype=bool)
        idx_matrix = torch.arange(traj_mask.size(2)).unsqueeze(0).unsqueeze(0)
        idx_matrix = idx_matrix.expand(traj_mask.size(0), traj_mask.size(1), -1)  #
        counts_num_expanded = count_nums.unsqueeze(-1)
        mask_update = idx_matrix < counts_num_expanded
        traj_mask[mask_update] = True

        data['pt_token']['traj_mask'] = traj_mask
        data['pt_token']['position'] = torch.cat([pt_token_pos, torch.zeros((data['pt_token']['num_nodes'], 1),
                                                                            device=traj_pos.device, dtype=torch.float)], dim=-1)
        data['pt_token']['orientation'] = pt_token_orientation
        data['pt_token']['height'] = data['pt_token']['position'][:, -1]
        data[('pt_token', 'to', 'map_polygon')] = {}
        data[('pt_token', 'to', 'map_polygon')]['edge_index'] = token2pl
        data['pt_token']['token_idx'] = pt_token_id
        return data

    def sample_pt_pred(self, data):
        traj_mask = data['pt_token']['traj_mask']
        raw_pt_index = torch.arange(1, traj_mask.shape[2]).repeat(traj_mask.shape[0], traj_mask.shape[1], 1)
        masked_pt_index = raw_pt_index.view(-1)[torch.randperm(raw_pt_index.numel())[:traj_mask.shape[0]*traj_mask.shape[1]*((traj_mask.shape[2]-1)//3)].reshape(traj_mask.shape[0], traj_mask.shape[1], (traj_mask.shape[2]-1)//3)]
        masked_pt_index = torch.sort(masked_pt_index, -1)[0]
        pt_valid_mask = traj_mask.clone()
        pt_valid_mask.scatter_(2, masked_pt_index, False)
        pt_pred_mask = traj_mask.clone()
        pt_pred_mask.scatter_(2, masked_pt_index, False)
        tmp_mask = pt_pred_mask.clone()
        tmp_mask[:, :, :] = True
        tmp_mask.scatter_(2, masked_pt_index-1, False)
        pt_pred_mask.masked_fill_(tmp_mask, False)
        pt_pred_mask = pt_pred_mask * torch.roll(traj_mask, shifts=-1, dims=2)
        pt_target_mask = torch.roll(pt_pred_mask, shifts=1, dims=2)

        data['pt_token']['pt_valid_mask'] = pt_valid_mask[traj_mask]
        data['pt_token']['pt_pred_mask'] = pt_pred_mask[traj_mask]
        data['pt_token']['pt_target_mask'] = pt_target_mask[traj_mask]

        return data
        
        
        
        
    # NaN 방지
    def on_after_backward(self):
            for p in self.parameters():
                if p.grad is not None and torch.isnan(p.grad).any():
                    p.grad.nan_to_num_(nan=0.0)
                    
                    
                    
    def validation_step(self, data, batch_idx):
        data = self.match_token_map(data)
        data = self.sample_pt_pred(data)
        if isinstance(data, Batch):
            data['agent']['av_index'] += data['agent']['ptr'][:-1]
        pred = self(data)
        next_token_idx = pred['next_token_idx']
        next_token_idx_gt = pred['next_token_idx_gt']
        next_token_eval_mask = pred['next_token_eval_mask']
        next_token_prob = pred['next_token_prob']
        cls_loss = self.cls_loss(next_token_prob[next_token_eval_mask], next_token_idx_gt[next_token_eval_mask])
        loss = cls_loss

        if not torch.isnan(loss):
            self.TokenCls.update(pred=next_token_idx[next_token_eval_mask],
                                 target=next_token_idx_gt[next_token_eval_mask],
                                 valid_mask=next_token_eval_mask[next_token_eval_mask])
            
            self.log('val_cls_acc', self.TokenCls, prog_bar=True, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)
            self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)


        # ── inference_token은 NaN 가드 밖에서 독립 실행 ──
        if self.inference_token:
            pred = self.inference(data)
            gt = pred['gt']
            valid_mask = data['agent']['valid_mask'][:, self.num_historical_steps:]
            pred_traj = pred['pred_traj']

            eval_mask = data['agent']['valid_mask'][:, self.num_historical_steps-1] & (data['agent']['category'] == 3)

            self.minADE.update(pred=pred_traj[eval_mask], target=gt[eval_mask], valid_mask=valid_mask[eval_mask])
            self.minFDE.update(pred=pred_traj[eval_mask], target=gt[eval_mask], valid_mask=valid_mask[eval_mask])

            self.log('val_minADE', self.minADE, prog_bar=True, on_step=False, on_epoch=True, batch_size=1)
            self.log('val_minFDE', self.minFDE, prog_bar=True, on_step=False, on_epoch=True, batch_size=1)

    def on_validation_epoch_end(self):
        # rollout(가변 텐서 모양) 검증 직후 CUDA 캐시를 비워서, 단편화된 allocator 상태가
        # 다음 학습 에폭까지 이어져 속도가 떨어지는 걸 방지.
        torch.cuda.empty_cache()