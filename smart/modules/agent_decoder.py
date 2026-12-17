import pickle
from typing import Dict, Mapping, Optional
import torch
import torch.nn as nn
from torch.distributions import Categorical
from smart.layers import MLPLayer
from smart.layers.attention_layer import AttentionLayer
from smart.layers.fourier_embedding import FourierEmbedding, MLPEmbedding
from torch_cluster import radius, radius_graph
from torch_geometric.data import Batch, HeteroData
from torch_geometric.utils import dense_to_sparse, subgraph
from smart.utils import angle_between_2d_vectors, weight_init, wrap_angle
import math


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


class SMARTAgentDecoder(nn.Module):

    def __init__(self,
                 dataset: str,
                 input_dim: int,
                 hidden_dim: int,
                 num_historical_steps: int,
                 time_span: Optional[int],
                 pl2a_radius: float,
                 a2a_radius: float,
                 num_freq_bands: int,
                 num_layers: int,
                 num_heads: int,
                 head_dim: int,
                 dropout: float,
                 token_data: Dict,
                 token_size=512) -> None:
        super(SMARTAgentDecoder, self).__init__()
        self.dataset = dataset
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_historical_steps = num_historical_steps
        self.time_span = time_span if time_span is not None else num_historical_steps
        self.pl2a_radius = pl2a_radius
        self.a2a_radius = a2a_radius
        self.num_freq_bands = num_freq_bands
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout

        input_dim_x_a = 2
        input_dim_r_t = 4
        input_dim_r_pt2a = 3
        input_dim_r_a2a = 3
        input_dim_token = 8

        self.type_a_emb = nn.Embedding(4, hidden_dim)
        self.shape_emb = MLPLayer(3, hidden_dim, hidden_dim)

        self.x_a_emb = FourierEmbedding(input_dim=input_dim_x_a, hidden_dim=hidden_dim, num_freq_bands=num_freq_bands)
        self.r_t_emb = FourierEmbedding(input_dim=input_dim_r_t, hidden_dim=hidden_dim, num_freq_bands=num_freq_bands)
        self.r_pt2a_emb = FourierEmbedding(input_dim=input_dim_r_pt2a, hidden_dim=hidden_dim,
                                           num_freq_bands=num_freq_bands)
        self.r_a2a_emb = FourierEmbedding(input_dim=input_dim_r_a2a, hidden_dim=hidden_dim,
                                          num_freq_bands=num_freq_bands)
        self.token_emb_veh = MLPEmbedding(input_dim=input_dim_token, hidden_dim=hidden_dim)
        self.token_emb_ped = MLPEmbedding(input_dim=input_dim_token, hidden_dim=hidden_dim)
        self.token_emb_cyc = MLPEmbedding(input_dim=input_dim_token, hidden_dim=hidden_dim)
        self.fusion_emb = MLPEmbedding(input_dim=self.hidden_dim * 2, hidden_dim=self.hidden_dim)

        self.t_attn_layers = nn.ModuleList(
            [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
                            bipartite=False, has_pos_emb=True) for _ in range(num_layers)]
        )
        self.pt2a_attn_layers = nn.ModuleList(
            [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
                            bipartite=True, has_pos_emb=True) for _ in range(num_layers)]
        )
        self.a2a_attn_layers = nn.ModuleList(
            [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
                            bipartite=False, has_pos_emb=True) for _ in range(num_layers)]
        )
        self.token_size = token_size
        self.token_predict_head = MLPLayer(input_dim=hidden_dim, hidden_dim=hidden_dim,
                                           output_dim=self.token_size)
        self.trajectory_token = token_data['token']
        self.trajectory_token_traj = token_data['traj']
        self.trajectory_token_all = token_data['token_all']
        self.apply(weight_init)
        self.shift = 5
        self.beam_size = 5
        # 추론 샘플링 온도: top-k 후보 확률을 softmax(logits/T)로 다시 계산해서 다항 샘플링(T>1이면 더 다양). 1.0=기존 동작.
        self.inference_temp = 1.0
        # mode 0(greedy 모드) 행의 토큰 선택 방식: 'top1'=확률 1등(기존) / 'mbr'=후보 위치들의 확률 가중 평균거리가
        # 가장 작은 후보(분포의 중앙값에 해당, minimum Bayes risk). 샘플링 모드(inference_sampling='sample')에서만 적용.
        self.mode0_decode = 'top1'
        self.hist_mask = True
        # 마지막 관측 시점(현재 위치·헤딩) 타깃 드롭아웃 — hist_mask(전체 시퀀스 무작위 산발)와 달리
        # "최근 n개 토큰"을 확률 p로 확실히 가려서, 등속 외삽(최근 상태만 보고 관성으로 이어 그리는 것)에
        # 의존하지 못하게 함. n>=2 여야 속도/곡률 같은 "최근 움직임" 정보가 실제로 사라짐(1개만 가리면
        # 그 앞 토큰으로 거의 복원 가능). p=0(기본)이면 완전히 꺼짐(기존 동작과 동일).
        self.last_step_dropout_p = 0.0
        self.last_step_dropout_n = 2
        # 에이전트 드롭아웃(ADAPT, arxiv 2307.14187) — 학습 때만 확률 p로 에이전트를 통째로
        # a2a_attn 상호작용 그래프에서 제외(서로 안 보이게). occlusion(가려짐/미탐지) 강건성용.
        # t_attn(자기 자신의 과거)/pt2a_attn(맵)은 안 건드림 — a2a(에이전트간 상호작용)에만 적용.
        self.agent_dropout_p = 0.0
        # ── 챌린지 k-모드 rollout 샘플링 설정 ─────────────────────────────
        #  'top1'  : 결정적 top-1 (기본; 단일 대표 예측)
        #  'sample': beam(top-5) 확률 다항 샘플링 (k>1 모드 생성용)
        #  inference_top1_row_mask: 'sample' 모드에서도 top-1을 강제할 agent 행
        #  (동일 장면 multi-replica 배치에서 replica 0 = greedy 모드로 쓰기 위함)
        self.inference_sampling = 'top1'
        self.inference_top1_row_mask = None

    def transform_rel(self, token_traj, prev_pos, prev_heading=None):
        if prev_heading is None:
            diff_xy = prev_pos[:, :, -1, :] - prev_pos[:, :, -2, :]
            prev_heading = torch.arctan2(diff_xy[:, :, 1], diff_xy[:, :, 0])

        num_agent, num_step, traj_num, traj_dim = token_traj.shape
        cos, sin = prev_heading.cos(), prev_heading.sin()
        rot_mat = torch.zeros((num_agent, num_step, 2, 2), device=prev_heading.device)
        rot_mat[:, :, 0, 0] = cos
        rot_mat[:, :, 0, 1] = -sin
        rot_mat[:, :, 1, 0] = sin
        rot_mat[:, :, 1, 1] = cos
        agent_diff_rel = torch.bmm(token_traj.view(-1, traj_num, 2), rot_mat.view(-1, 2, 2)).view(num_agent, num_step, traj_num, traj_dim)
        agent_pred_rel = agent_diff_rel + prev_pos[:, :, -1:, :]
        return agent_pred_rel

    def agent_token_embedding(self, data, agent_category, agent_token_index, pos_a, head_vector_a, inference=False):
        num_agent, num_step, traj_dim = pos_a.shape
        motion_vector_a = torch.cat([pos_a.new_zeros(data['agent']['num_nodes'], 1, self.input_dim),
                                     pos_a[:, 1:] - pos_a[:, :-1]], dim=1)

        agent_type = data['agent']['type']
        veh_mask = (agent_type == 0)
        cyc_mask = (agent_type == 2)
        ped_mask = (agent_type == 1)
        trajectory_token_veh = torch.from_numpy(self.trajectory_token['veh']).clone().to(pos_a.device).to(torch.float)
        self.agent_token_emb_veh = self.token_emb_veh(trajectory_token_veh.view(trajectory_token_veh.shape[0], -1))
        trajectory_token_ped = torch.from_numpy(self.trajectory_token['ped']).clone().to(pos_a.device).to(torch.float)
        self.agent_token_emb_ped = self.token_emb_ped(trajectory_token_ped.view(trajectory_token_ped.shape[0], -1))
        trajectory_token_cyc = torch.from_numpy(self.trajectory_token['cyc']).clone().to(pos_a.device).to(torch.float)
        self.agent_token_emb_cyc = self.token_emb_cyc(trajectory_token_cyc.view(trajectory_token_cyc.shape[0], -1))

        if inference:
            agent_token_traj_all = torch.zeros((num_agent, self.token_size, self.shift + 1, 4, 2), device=pos_a.device)
            trajectory_token_all_veh = torch.from_numpy(self.trajectory_token_all['veh']).clone().to(pos_a.device).to(
                torch.float)
            trajectory_token_all_ped = torch.from_numpy(self.trajectory_token_all['ped']).clone().to(pos_a.device).to(
                torch.float)
            trajectory_token_all_cyc = torch.from_numpy(self.trajectory_token_all['cyc']).clone().to(pos_a.device).to(
                torch.float)
            agent_token_traj_all[veh_mask] = torch.cat(
                [trajectory_token_all_veh[:, :self.shift], trajectory_token_veh[:, None, ...]], dim=1)
            agent_token_traj_all[ped_mask] = torch.cat(
                [trajectory_token_all_ped[:, :self.shift], trajectory_token_ped[:, None, ...]], dim=1)
            agent_token_traj_all[cyc_mask] = torch.cat(
                [trajectory_token_all_cyc[:, :self.shift], trajectory_token_cyc[:, None, ...]], dim=1)

        agent_token_emb = torch.zeros((num_agent, num_step, self.hidden_dim), device=pos_a.device,
                                      dtype=self.agent_token_emb_veh.dtype)
        agent_token_emb[veh_mask] = self.agent_token_emb_veh[agent_token_index[veh_mask]]
        agent_token_emb[ped_mask] = self.agent_token_emb_ped[agent_token_index[ped_mask]]
        agent_token_emb[cyc_mask] = self.agent_token_emb_cyc[agent_token_index[cyc_mask]]

        agent_token_traj = torch.zeros((num_agent, num_step, self.token_size, 4, 2), device=pos_a.device)
        agent_token_traj[veh_mask] = trajectory_token_veh
        agent_token_traj[ped_mask] = trajectory_token_ped
        agent_token_traj[cyc_mask] = trajectory_token_cyc

        vel = data['agent']['token_velocity']

        categorical_embs = [
            self.type_a_emb(data['agent']['type'].long()).repeat_interleave(repeats=num_step,
                                                                            dim=0),

            self.shape_emb(data['agent']['shape'][:, self.num_historical_steps - 1, :]).repeat_interleave(
                repeats=num_step,
                dim=0)
        ]
        feature_a = torch.stack(
            [torch.norm(motion_vector_a[:, :, :2], p=2, dim=-1),
             angle_between_2d_vectors(ctr_vector=head_vector_a, nbr_vector=motion_vector_a[:, :, :2]),
             ], dim=-1)

        x_a = self.x_a_emb(continuous_inputs=feature_a.view(-1, feature_a.size(-1)),
                           categorical_embs=categorical_embs)
        x_a = x_a.view(-1, num_step, self.hidden_dim)

        feat_a = torch.cat((agent_token_emb, x_a), dim=-1)
        feat_a = self.fusion_emb(feat_a)

        if inference:
            return feat_a, agent_token_traj, agent_token_traj_all, agent_token_emb, categorical_embs
        else:
            return feat_a, agent_token_traj

    def agent_predict_next(self, data, agent_category, feat_a):
        num_agent, num_step, traj_dim = data['agent']['token_pos'].shape
        agent_type = data['agent']['type']
        veh_mask = (agent_type == 0)  # * agent_category==3
        cyc_mask = (agent_type == 2)  # * agent_category==3
        ped_mask = (agent_type == 1)  # * agent_category==3
        token_res = torch.zeros((num_agent, num_step, self.token_size), device=agent_category.device)
        token_res[veh_mask] = self.token_predict_head(feat_a[veh_mask])
        token_res[cyc_mask] = self.token_predict_cyc_head(feat_a[cyc_mask])
        token_res[ped_mask] = self.token_predict_walker_head(feat_a[ped_mask])
        return token_res

    def agent_predict_next_inf(self, data, agent_category, feat_a):
        num_agent, traj_dim = feat_a.shape
        agent_type = data['agent']['type']

        veh_mask = (agent_type == 0)  # * agent_category==3
        cyc_mask = (agent_type == 2)  # * agent_category==3
        ped_mask = (agent_type == 1)  # * agent_category==3

        token_res = torch.zeros((num_agent, self.token_size), device=agent_category.device)
        token_res[veh_mask] = self.token_predict_head(feat_a[veh_mask])
        token_res[cyc_mask] = self.token_predict_cyc_head(feat_a[cyc_mask])
        token_res[ped_mask] = self.token_predict_walker_head(feat_a[ped_mask])

        return token_res

    def build_temporal_edge(self, pos_a, head_a, head_vector_a, num_agent, mask, inference_mask=None):
        pos_t = pos_a.reshape(-1, self.input_dim)
        head_t = head_a.reshape(-1)
        head_vector_t = head_vector_a.reshape(-1, 2)
        hist_mask = mask.clone()

        if self.hist_mask and self.training:
            hist_mask[
                torch.arange(mask.shape[0]).unsqueeze(1), torch.randint(0, mask.shape[1], (num_agent, 10))] = False
            if self.last_step_dropout_p > 0 and self.last_step_dropout_n > 0:
                # 마지막으로 알려진 토큰 인덱스(그 다음부터가 예측 대상) — inference()의 cur 계산과 동일한 공식.
                last_idx = (self.num_historical_steps - 1) // self.shift - 1
                lo = max(0, last_idx - self.last_step_dropout_n + 1)
                drop_last = torch.rand(num_agent, device=mask.device) < self.last_step_dropout_p
                hist_mask[drop_last, lo:last_idx + 1] = False
            mask_t = hist_mask.unsqueeze(2) & hist_mask.unsqueeze(1)
        elif inference_mask is not None:
            mask_t = hist_mask.unsqueeze(2) & inference_mask.unsqueeze(1)
        else:
            mask_t = hist_mask.unsqueeze(2) & hist_mask.unsqueeze(1)

        edge_index_t = dense_to_sparse(mask_t)[0]
        edge_index_t = edge_index_t[:, edge_index_t[1] > edge_index_t[0]]
        edge_index_t = edge_index_t[:, edge_index_t[1] - edge_index_t[0] <= self.time_span / self.shift]
        rel_pos_t = pos_t[edge_index_t[0]] - pos_t[edge_index_t[1]]
        rel_head_t = wrap_angle(head_t[edge_index_t[0]] - head_t[edge_index_t[1]])
        r_t = torch.stack(
            [torch.norm(rel_pos_t[:, :2], p=2, dim=-1),
             angle_between_2d_vectors(ctr_vector=head_vector_t[edge_index_t[1]], nbr_vector=rel_pos_t[:, :2]),
             rel_head_t,
             edge_index_t[0] - edge_index_t[1]], dim=-1)
        r_t = self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)
        return edge_index_t, r_t

    def build_interaction_edge(self, pos_a, head_a, head_vector_a, batch_s, mask_s):
        pos_s = pos_a.transpose(0, 1).reshape(-1, self.input_dim)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)
        edge_index_a2a = radius_graph(x=pos_s[:, :2], r=self.a2a_radius, batch=batch_s, loop=False,
                                      max_num_neighbors=300)
        edge_index_a2a = subgraph(subset=mask_s, edge_index=edge_index_a2a)[0]
        rel_pos_a2a = pos_s[edge_index_a2a[0]] - pos_s[edge_index_a2a[1]]
        rel_head_a2a = wrap_angle(head_s[edge_index_a2a[0]] - head_s[edge_index_a2a[1]])
        r_a2a = torch.stack(
            [torch.norm(rel_pos_a2a[:, :2], p=2, dim=-1),
             angle_between_2d_vectors(ctr_vector=head_vector_s[edge_index_a2a[1]], nbr_vector=rel_pos_a2a[:, :2]),
             rel_head_a2a], dim=-1)
        r_a2a = self.r_a2a_emb(continuous_inputs=r_a2a, categorical_embs=None)
        return edge_index_a2a, r_a2a

    def build_map2agent_edge(self, data, num_step, agent_category, pos_a, head_a, head_vector_a, mask,
                             batch_s, batch_pl):
        mask_pl2a = mask.clone()
        mask_pl2a = mask_pl2a.transpose(0, 1).reshape(-1)
        pos_s = pos_a.transpose(0, 1).reshape(-1, self.input_dim)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)
        pos_pl = data['pt_token']['position'][:, :self.input_dim].contiguous()
        orient_pl = data['pt_token']['orientation'].contiguous()
        pos_pl = pos_pl.repeat(num_step, 1)
        orient_pl = orient_pl.repeat(num_step)
        edge_index_pl2a = radius(x=pos_s[:, :2], y=pos_pl[:, :2], r=self.pl2a_radius,
                                 batch_x=batch_s, batch_y=batch_pl, max_num_neighbors=300)
        edge_index_pl2a = edge_index_pl2a[:, mask_pl2a[edge_index_pl2a[1]]]
        rel_pos_pl2a = pos_pl[edge_index_pl2a[0]] - pos_s[edge_index_pl2a[1]]
        rel_orient_pl2a = wrap_angle(orient_pl[edge_index_pl2a[0]] - head_s[edge_index_pl2a[1]])
        r_pl2a = torch.stack(
            [torch.norm(rel_pos_pl2a[:, :2], p=2, dim=-1),
             angle_between_2d_vectors(ctr_vector=head_vector_s[edge_index_pl2a[1]], nbr_vector=rel_pos_pl2a[:, :2]),
             rel_orient_pl2a], dim=-1)
        r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
        return edge_index_pl2a, r_pl2a

    def forward(self,
                data: HeteroData,
                map_enc: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pos_a = data['agent']['token_pos']
        head_a = data['agent']['token_heading']
        head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)
        num_agent, num_step, traj_dim = pos_a.shape
        agent_category = data['agent']['category']
        agent_token_index = data['agent']['token_idx']
        feat_a, agent_token_traj = self.agent_token_embedding(data, agent_category, agent_token_index,
                                                              pos_a, head_vector_a)

        agent_valid_mask = data['agent']['agent_valid_mask'].clone()
        # eval_mask = data['agent']['valid_mask'][:, self.num_historical_steps - 1]
        # agent_valid_mask[~eval_mask] = False
        mask = agent_valid_mask
        edge_index_t, r_t = self.build_temporal_edge(pos_a, head_a, head_vector_a, num_agent, mask)

        if isinstance(data, Batch):
            batch_s = torch.cat([data['agent']['batch'] + data.num_graphs * t
                                 for t in range(num_step)], dim=0)
            batch_pl = torch.cat([data['pt_token']['batch'] + data.num_graphs * t
                                  for t in range(num_step)], dim=0)
        else:
            batch_s = torch.arange(num_step,
                                   device=pos_a.device).repeat_interleave(data['agent']['num_nodes'])
            batch_pl = torch.arange(num_step,
                                    device=pos_a.device).repeat_interleave(data['pt_token']['num_nodes'])

        # 에이전트 드롭아웃: a2a_attn 그래프에만 적용(t_attn/pt2a_attn용 mask는 안 건드림) —
        # 학습 때만 확률 p로 에이전트를 통째로 서로 안 보이게 해서 occlusion 강건성을 학습시킴.
        mask_a2a = mask
        if self.agent_dropout_p > 0 and self.training:
            keep = torch.rand(num_agent, device=pos_a.device) >= self.agent_dropout_p
            keep[data['agent']['av_index']] = True  # ego는 자기 자신을 놓칠 수 없으므로 드롭 대상에서 제외
            mask_a2a = mask_a2a & keep.unsqueeze(1)
        mask_s = mask_a2a.transpose(0, 1).reshape(-1)
        edge_index_a2a, r_a2a = self.build_interaction_edge(pos_a, head_a, head_vector_a, batch_s, mask_s)
        mask[agent_category != 3] = False
        edge_index_pl2a, r_pl2a = self.build_map2agent_edge(data, num_step, agent_category, pos_a, head_a,
                                                            head_vector_a, mask, batch_s, batch_pl)

        for i in range(self.num_layers):
            feat_a = feat_a.reshape(-1, self.hidden_dim)
            feat_a = self.t_attn_layers[i](feat_a, r_t, edge_index_t)
            feat_a = feat_a.reshape(-1, num_step,
                                    self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)
            feat_a = self.pt2a_attn_layers[i]((map_enc['x_pt'].repeat_interleave(
                repeats=num_step, dim=0).reshape(-1, num_step, self.hidden_dim).transpose(0, 1).reshape(
                    -1, self.hidden_dim), feat_a), r_pl2a, edge_index_pl2a)
            feat_a = self.a2a_attn_layers[i](feat_a, r_a2a, edge_index_a2a)
            feat_a = feat_a.reshape(num_step, -1, self.hidden_dim).transpose(0, 1)

        num_agent, num_step, hidden_dim, traj_num, traj_dim = agent_token_traj.shape
        next_token_prob = self.token_predict_head(feat_a)
        next_token_prob_softmax = torch.softmax(next_token_prob, dim=-1)
        _, next_token_idx = torch.topk(next_token_prob_softmax, k=10, dim=-1)

        next_token_index_gt = agent_token_index.roll(shifts=-1, dims=1)
        next_token_eval_mask = mask.clone()
        next_token_eval_mask = next_token_eval_mask * next_token_eval_mask.roll(shifts=-1, dims=1) * next_token_eval_mask.roll(shifts=1, dims=1)
        next_token_eval_mask[:, -1] = False

        return {'x_a': feat_a,
                'next_token_idx': next_token_idx,
                'next_token_prob': next_token_prob,
                'next_token_idx_gt': next_token_index_gt,
                'next_token_eval_mask': next_token_eval_mask,
                }

    def inference(self,
                  data: HeteroData,
                  map_enc: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        eval_mask = data['agent']['valid_mask'][:, self.num_historical_steps - 1]
        pos_a = data['agent']['token_pos'].clone()
        head_a = data['agent']['token_heading'].clone()
        num_agent, num_step, traj_dim = pos_a.shape
        pos_a[:, (self.num_historical_steps - 1) // self.shift:] = 0
        head_a[:, (self.num_historical_steps - 1) // self.shift:] = 0
        head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)

        agent_valid_mask = data['agent']['agent_valid_mask'].clone()
        agent_valid_mask[:, (self.num_historical_steps - 1) // self.shift:] = True
        agent_valid_mask[~eval_mask] = False
        agent_token_index = data['agent']['token_idx']
        agent_category = data['agent']['category']
        feat_a, agent_token_traj, agent_token_traj_all, agent_token_emb, categorical_embs = self.agent_token_embedding(
            data,
            agent_category,
            agent_token_index,
            pos_a,
            head_vector_a,
            inference=True)

        agent_type = data["agent"]["type"]
        veh_mask = (agent_type == 0)  # * agent_category==3
        cyc_mask = (agent_type == 2)  # * agent_category==3
        ped_mask = (agent_type == 1)  # * agent_category==3
        av_mask = data["agent"]["av_index"]

        self.num_recurrent_steps_val = data["agent"]['position'].shape[1]-self.num_historical_steps
        pred_traj = torch.zeros(data["agent"].num_nodes, self.num_recurrent_steps_val, 2, device=feat_a.device)
        pred_head = torch.zeros(data["agent"].num_nodes, self.num_recurrent_steps_val, device=feat_a.device)
        pred_prob = torch.zeros(data["agent"].num_nodes, self.num_recurrent_steps_val // self.shift, device=feat_a.device)
        next_token_idx_list = []
        mask = agent_valid_mask.clone()
        feat_a_t_dict = {}
        for t in range(self.num_recurrent_steps_val // self.shift):
            if t == 0:
                # 최초 스텝: 과거 이력 전체를 원본 경로로 인코딩 (feat_a_t_dict 초기화)
                inference_mask = mask.clone()
                inference_mask[:, (self.num_historical_steps - 1) // self.shift + t:] = False
                edge_index_t, r_t = self.build_temporal_edge(pos_a, head_a, head_vector_a, num_agent, mask, inference_mask)
                if isinstance(data, Batch):
                    batch_s = torch.cat([data['agent']['batch'] + data.num_graphs * t
                                         for t in range(num_step)], dim=0)
                    batch_pl = torch.cat([data['pt_token']['batch'] + data.num_graphs * t
                                          for t in range(num_step)], dim=0)
                else:
                    batch_s = torch.arange(num_step,
                                           device=pos_a.device).repeat_interleave(data['agent']['num_nodes'])
                    batch_pl = torch.arange(num_step,
                                            device=pos_a.device).repeat_interleave(data['pt_token']['num_nodes'])
                edge_index_pl2a, r_pl2a = self.build_map2agent_edge(data, num_step, agent_category, pos_a, head_a,
                                                                    head_vector_a,
                                                                    inference_mask, batch_s,
                                                                    batch_pl)
                mask_s = inference_mask.transpose(0, 1).reshape(-1)
                edge_index_a2a, r_a2a = self.build_interaction_edge(pos_a, head_a, head_vector_a,
                                                                    batch_s, mask_s)

                for i in range(self.num_layers):
                    if i in feat_a_t_dict:
                        feat_a = feat_a_t_dict[i]
                    feat_a = feat_a.reshape(-1, self.hidden_dim)
                    feat_a = self.t_attn_layers[i](feat_a, r_t, edge_index_t)
                    feat_a = feat_a.reshape(-1, num_step,
                                            self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)
                    feat_a = self.pt2a_attn_layers[i]((map_enc['x_pt'].repeat_interleave(
                        repeats=num_step, dim=0).reshape(-1, num_step, self.hidden_dim).transpose(0, 1).reshape(
                            -1, self.hidden_dim), feat_a), r_pl2a, edge_index_pl2a)
                    feat_a = self.a2a_attn_layers[i](feat_a, r_a2a, edge_index_a2a)
                    feat_a = feat_a.reshape(num_step, -1, self.hidden_dim).transpose(0, 1)

                    if i+1 not in feat_a_t_dict:
                        feat_a_t_dict[i+1] = feat_a
                    else:
                        feat_a_t_dict[i+1][:, (self.num_historical_steps - 1) // self.shift - 1 + t] = feat_a[:, (self.num_historical_steps - 1) // self.shift - 1 + t]
            else:
                # ── 증분 디코드 (수치 동일 최적화) ──────────────────────────────
                # 원본은 매 스텝 전체 (num_agent × num_step) 노드에 엣지·attention 을
                # 재계산하지만, feat_a_t_dict 캐시가 결과를 덮어써 실제로 소비되는 것은
                # 현재 컬럼(cur) 하나뿐 → dst=cur 로 한정해 동일 수치를 1/num_step
                # 비용으로 계산한다. (src 는 캐시된 과거 컬럼, 동일 엣지·동일 수식)
                cur = (self.num_historical_steps - 1) // self.shift - 1 + t
                span = int(self.time_span // self.shift)
                j0 = max(0, cur - span)
                S = torch.arange(j0, cur, device=pos_a.device)
                nS = S.numel()
                # temporal: (a, j∈S) → (a, cur), src 유효성은 원본과 동일하게 mask 로 게이트
                a_idx, s_idx = mask[:, S].nonzero(as_tuple=True)
                edge_index_t = torch.stack([a_idx * nS + s_idx, a_idx], dim=0)
                rel_pos_t = pos_a[a_idx, S[s_idx]] - pos_a[a_idx, cur]
                r_t = torch.stack(
                    [torch.norm(rel_pos_t[:, :2], p=2, dim=-1),
                     angle_between_2d_vectors(ctr_vector=head_vector_a[a_idx, cur],
                                              nbr_vector=rel_pos_t[:, :2]),
                     wrap_angle(head_a[a_idx, S[s_idx]] - head_a[a_idx, cur]),
                     (S[s_idx] - cur).to(rel_pos_t.dtype)], dim=-1)
                r_t = self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)
                # map→agent: 맵 단일 타일 → cur 컬럼 agents
                pos_cur = pos_a[:, cur, :2]
                pos_pl1 = data['pt_token']['position'][:, :2].contiguous()
                orient_pl1 = data['pt_token']['orientation'].contiguous()
                if isinstance(data, Batch):
                    batch_a1 = data['agent']['batch']
                    batch_pl1 = data['pt_token']['batch']
                else:
                    batch_a1 = torch.zeros(num_agent, dtype=torch.long, device=pos_a.device)
                    batch_pl1 = torch.zeros(pos_pl1.size(0), dtype=torch.long, device=pos_a.device)
                edge_index_pl2a = radius(x=pos_cur, y=pos_pl1, r=self.pl2a_radius,
                                         batch_x=batch_a1, batch_y=batch_pl1, max_num_neighbors=300)
                rel_pos_pl2a = pos_pl1[edge_index_pl2a[0]] - pos_cur[edge_index_pl2a[1]]
                r_pl2a = torch.stack(
                    [torch.norm(rel_pos_pl2a[:, :2], p=2, dim=-1),
                     angle_between_2d_vectors(ctr_vector=head_vector_a[edge_index_pl2a[1], cur],
                                              nbr_vector=rel_pos_pl2a[:, :2]),
                     wrap_angle(orient_pl1[edge_index_pl2a[0]] - head_a[edge_index_pl2a[1], cur])], dim=-1)
                r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
                # agent↔agent: cur 컬럼 내 상호작용
                edge_index_a2a = radius_graph(x=pos_cur, r=self.a2a_radius, batch=batch_a1,
                                              loop=False, max_num_neighbors=300)
                rel_pos_a2a = pos_cur[edge_index_a2a[0]] - pos_cur[edge_index_a2a[1]]
                r_a2a = torch.stack(
                    [torch.norm(rel_pos_a2a[:, :2], p=2, dim=-1),
                     angle_between_2d_vectors(ctr_vector=head_vector_a[edge_index_a2a[1], cur],
                                              nbr_vector=rel_pos_a2a[:, :2]),
                     wrap_angle(head_a[edge_index_a2a[0], cur] - head_a[edge_index_a2a[1], cur])], dim=-1)
                r_a2a = self.r_a2a_emb(continuous_inputs=r_a2a, categorical_embs=None)
                # 레이어 체인: dst=cur 컬럼(A행)만, 출력은 기존 캐시 규약대로 기록
                y = feat_a[:, cur]
                for i in range(self.num_layers):
                    src_full = feat_a if i == 0 else feat_a_t_dict[i]
                    x_src_t = src_full[:, S].reshape(-1, self.hidden_dim)
                    y = self.t_attn_layers[i]((x_src_t, y), r_t, edge_index_t)
                    y = self.pt2a_attn_layers[i]((map_enc['x_pt'], y), r_pl2a, edge_index_pl2a)
                    y = self.a2a_attn_layers[i](y, r_a2a, edge_index_a2a)
                    feat_a_t_dict[i + 1][:, cur] = y
                feat_a[:, cur] = y

            next_token_prob = self.token_predict_head(feat_a[:, (self.num_historical_steps - 1) // self.shift - 1 + t])

            next_token_prob_softmax = torch.softmax(next_token_prob / self.inference_temp, dim=-1)

            topk_prob, next_token_idx = torch.topk(next_token_prob_softmax, k=self.beam_size, dim=-1)

            expanded_index = next_token_idx[..., None, None, None].expand(-1, -1, 6, 4, 2)
            next_token_traj = torch.gather(agent_token_traj_all, 1, expanded_index)

            theta = head_a[:, (self.num_historical_steps - 1) // self.shift - 1 + t]
            cos, sin = theta.cos(), theta.sin()
            rot_mat = torch.zeros((num_agent, 2, 2), device=theta.device)
            rot_mat[:, 0, 0] = cos
            rot_mat[:, 0, 1] = sin
            rot_mat[:, 1, 0] = -sin
            rot_mat[:, 1, 1] = cos
            agent_diff_rel = torch.bmm(next_token_traj.view(-1, 4, 2),
                                       rot_mat[:, None, None, ...].repeat(1, self.beam_size, self.shift + 1, 1, 1).view(
                                           -1, 2, 2)).view(num_agent, self.beam_size, self.shift + 1, 4, 2)
            agent_pred_rel = agent_diff_rel + pos_a[:, (self.num_historical_steps - 1) // self.shift - 1 + t, :][:, None, None, None, ...]


            # NaN/Inf 방어
            topk_prob = topk_prob.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            topk_prob = topk_prob.clamp(min=1e-8)
            topk_prob = topk_prob / topk_prob.sum(dim=-1, keepdim=True)

            # 토큰 선택: 챌린지 k-모드 지원 (topk_prob 는 위에서 NaN/Inf 정화 완료)
            if self.inference_sampling == 'sample':
                # beam(top-5) 확률에서 다항 샘플링 → 모드 다양성 확보
                sample_index = torch.multinomial(topk_prob, 1).to(agent_pred_rel.device)
                if self.inference_top1_row_mask is not None:
                    # replica 0(greedy 모드) 행은 top-1 강제 (mode0_decode='mbr' 이면 MBR 후보로 대체)
                    if self.mode0_decode == 'mbr':
                        cand = agent_pred_rel[:, :, -1].mean(dim=2)                     # (A, K, 2) 후보가 가리키는 0.5초 뒤 위치
                        exp_dist = (torch.cdist(cand, cand) * topk_prob[:, None, :]).sum(-1)  # (A, K) 확률 가중 평균 거리
                        mbr_index = exp_dist.argmin(dim=-1, keepdim=True)
                        sample_index[self.inference_top1_row_mask] = mbr_index[self.inference_top1_row_mask]
                    else:
                        sample_index[self.inference_top1_row_mask] = 0
            else:
                # 기본: 결정적 top-1 (가장 확률 높은 토큰)
                sample_index = torch.zeros(topk_prob.shape[0], 1, dtype=torch.long, device=topk_prob.device)
            
            agent_pred_rel = agent_pred_rel.gather(dim=1,
                                                   index=sample_index[..., None, None, None].expand(-1, -1, 6, 4,
                                                                                                    2))[:, 0, ...]
            pred_prob[:, t] = topk_prob.gather(dim=-1, index=sample_index)[:, 0]
            pred_traj[:, t * 5:(t + 1) * 5] = agent_pred_rel[:, 1:, ...].clone().mean(dim=2)
            diff_xy = agent_pred_rel[:, 1:, 0, :] - agent_pred_rel[:, 1:, 3, :]
            pred_head[:, t * 5:(t + 1) * 5] = torch.arctan2(diff_xy[:, :, 1], diff_xy[:, :, 0])

            pos_a[:, (self.num_historical_steps - 1) // self.shift + t] = agent_pred_rel[:, -1, ...].clone().mean(dim=1)
            diff_xy = agent_pred_rel[:, -1, 0, :] - agent_pred_rel[:, -1, 3, :]
            theta = torch.arctan2(diff_xy[:, 1], diff_xy[:, 0])
            head_a[:, (self.num_historical_steps - 1) // self.shift + t] = theta
            next_token_idx = next_token_idx.gather(dim=1, index=sample_index)
            next_token_idx = next_token_idx.squeeze(-1)
            next_token_idx_list.append(next_token_idx[:, None])
            agent_token_emb[veh_mask, (self.num_historical_steps - 1) // self.shift + t] = self.agent_token_emb_veh[
                next_token_idx[veh_mask]]
            agent_token_emb[ped_mask, (self.num_historical_steps - 1) // self.shift + t] = self.agent_token_emb_ped[
                next_token_idx[ped_mask]]
            agent_token_emb[cyc_mask, (self.num_historical_steps - 1) // self.shift + t] = self.agent_token_emb_cyc[
                next_token_idx[cyc_mask]]
            motion_vector_a = torch.cat([pos_a.new_zeros(data['agent']['num_nodes'], 1, self.input_dim),
                                         pos_a[:, 1:] - pos_a[:, :-1]], dim=1)

            head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)

            vel = motion_vector_a.clone() / (0.1 * self.shift)
            vel[:, (self.num_historical_steps - 1) // self.shift + 1 + t:] = 0
            motion_vector_a[:, (self.num_historical_steps - 1) // self.shift + 1 + t:] = 0
            x_a = torch.stack(
                [torch.norm(motion_vector_a[:, :, :2], p=2, dim=-1),
                 angle_between_2d_vectors(ctr_vector=head_vector_a, nbr_vector=motion_vector_a[:, :, :2])], dim=-1)

            x_a = self.x_a_emb(continuous_inputs=x_a.view(-1, x_a.size(-1)),
                               categorical_embs=categorical_embs)
            x_a = x_a.view(-1, num_step, self.hidden_dim)

            feat_a = torch.cat((agent_token_emb, x_a), dim=-1)
            feat_a = self.fusion_emb(feat_a)

        agent_valid_mask[agent_category != 3] = False

        return {
            'pos_a': pos_a[:, (self.num_historical_steps - 1) // self.shift:],
            'head_a': head_a[:, (self.num_historical_steps - 1) // self.shift:],
            'gt': data['agent']['position'][:, self.num_historical_steps:, :self.input_dim].contiguous(),
            'valid_mask': agent_valid_mask[:, self.num_historical_steps:],
            'pred_traj': pred_traj,
            'pred_head': pred_head,
            'next_token_idx': torch.cat(next_token_idx_list, dim=-1),
            'next_token_idx_gt': agent_token_index.roll(shifts=-1, dims=1),
            'next_token_eval_mask': data['agent']['agent_valid_mask'],
            'pred_prob': pred_prob,
            'vel': vel
        }

    def training_rollout(self,
                         data: HeteroData,
                         map_enc: Mapping[str, torch.Tensor],
                         num_k: int,
                         temp: float) -> Dict[str, torch.Tensor]:
        """CAT-K(Closest-Among-Top-K, arxiv 2412.05334) closed-loop 파인튜닝용 롤아웃.
        inference()와 거의 동일하되 두 가지가 다름:
          1) GT(pos_a/head_a/valid)를 지우기 전에 따로 보관해뒀다가, 매 스텝 top-K 후보
             중 GT에 제일 가까운 것을 뽑는 데 씀 (inference()는 GT를 아예 안 씀).
          2) 매 스텝 next_token_prob(gradient 살아있는 원본)을 모아서 반환 — 이걸로
             밖에서(smart.py) cls_loss와 같은 형태의 loss를 계산함.
        torch.no_grad() 없이 호출해야 함 — inference()와 달리 이 메서드 자체가
        학습(gradient 필요)용이라 호출부에서 감싸면 안 됨.
        """
        eval_mask = data['agent']['valid_mask'][:, self.num_historical_steps - 1]
        pos_a = data['agent']['token_pos'].clone()
        head_a = data['agent']['token_heading'].clone()
        gt_pos_a = data['agent']['token_pos'].clone()
        gt_head_a = data['agent']['token_heading'].clone()
        gt_token_idx_all = data['agent']['token_idx'].clone()
        # 원본 GT(NAT 노이즈/토큰 양자화가 안 섞인 값) — CAT-K 선택/재라벨 기준. 원본 논문 config도 use_gt_raw=true.
        raw_pos_all = data['agent']['position'][..., :2].clone()          # (A, 91, 2) world
        raw_head_all = data['agent']['heading'].clone()                   # (A, 91)
        _wl = torch.tensor([[2.0, 4.8], [1.0, 1.0], [1.0, 2.0]], device=pos_a.device)  # (width,length) veh/ped/cyc, preprocess.match_token과 동일
        agent_wl = _wl[data['agent']['type'].long().clamp(0, 2)]          # (A, 2)
        num_agent, num_step, traj_dim = pos_a.shape
        pos_a[:, (self.num_historical_steps - 1) // self.shift:] = 0
        head_a[:, (self.num_historical_steps - 1) // self.shift:] = 0
        head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)

        agent_valid_mask = data['agent']['agent_valid_mask'].clone()
        gt_valid_mask = data['agent']['agent_valid_mask'].clone()
        agent_valid_mask[:, (self.num_historical_steps - 1) // self.shift:] = True
        agent_valid_mask[~eval_mask] = False
        agent_token_index = data['agent']['token_idx']
        agent_category = data['agent']['category']
        feat_a, agent_token_traj, agent_token_traj_all, agent_token_emb, categorical_embs = self.agent_token_embedding(
            data, agent_category, agent_token_index, pos_a, head_vector_a, inference=True)

        agent_type = data["agent"]["type"]
        veh_mask = (agent_type == 0)
        cyc_mask = (agent_type == 2)
        ped_mask = (agent_type == 1)

        self.num_recurrent_steps_val = data["agent"]['position'].shape[1] - self.num_historical_steps
        step_probs, step_gts, step_eval_masks, step_gts_teacher = [], [], [], []
        mask = agent_valid_mask.clone()
        feat_a_t_dict = {}
        for t in range(self.num_recurrent_steps_val // self.shift):
            if t == 0:
                inference_mask = mask.clone()
                inference_mask[:, (self.num_historical_steps - 1) // self.shift + t:] = False
                # 학습 모드에선 build_temporal_edge가 hist_mask(랜덤 열 마스킹)를 inference_mask보다 먼저
                # 검사해서 inference_mask를 무시함 → 시작 상태 인코딩이 추론과 달라짐. 이 패스만 끔.
                _hm_prev = self.hist_mask
                self.hist_mask = False
                try:
                    edge_index_t, r_t = self.build_temporal_edge(pos_a, head_a, head_vector_a, num_agent, mask, inference_mask)
                finally:
                    self.hist_mask = _hm_prev
                if isinstance(data, Batch):
                    batch_s = torch.cat([data['agent']['batch'] + data.num_graphs * tt
                                         for tt in range(num_step)], dim=0)
                    batch_pl = torch.cat([data['pt_token']['batch'] + data.num_graphs * tt
                                          for tt in range(num_step)], dim=0)
                else:
                    batch_s = torch.arange(num_step,
                                           device=pos_a.device).repeat_interleave(data['agent']['num_nodes'])
                    batch_pl = torch.arange(num_step,
                                            device=pos_a.device).repeat_interleave(data['pt_token']['num_nodes'])
                edge_index_pl2a, r_pl2a = self.build_map2agent_edge(data, num_step, agent_category, pos_a, head_a,
                                                                    head_vector_a,
                                                                    inference_mask, batch_s,
                                                                    batch_pl)
                mask_s = inference_mask.transpose(0, 1).reshape(-1)
                edge_index_a2a, r_a2a = self.build_interaction_edge(pos_a, head_a, head_vector_a,
                                                                    batch_s, mask_s)

                for i in range(self.num_layers):
                    if i in feat_a_t_dict:
                        feat_a = feat_a_t_dict[i]
                    feat_a = feat_a.reshape(-1, self.hidden_dim)
                    feat_a = self.t_attn_layers[i](feat_a, r_t, edge_index_t)
                    feat_a = feat_a.reshape(-1, num_step,
                                            self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)
                    feat_a = self.pt2a_attn_layers[i]((map_enc['x_pt'].repeat_interleave(
                        repeats=num_step, dim=0).reshape(-1, num_step, self.hidden_dim).transpose(0, 1).reshape(
                            -1, self.hidden_dim), feat_a), r_pl2a, edge_index_pl2a)
                    feat_a = self.a2a_attn_layers[i](feat_a, r_a2a, edge_index_a2a)
                    feat_a = feat_a.reshape(num_step, -1, self.hidden_dim).transpose(0, 1)

                    if i + 1 not in feat_a_t_dict:
                        feat_a_t_dict[i + 1] = feat_a
                    else:
                        feat_a_t_dict[i + 1][:, (self.num_historical_steps - 1) // self.shift - 1 + t] = feat_a[:, (self.num_historical_steps - 1) // self.shift - 1 + t]
            else:
                cur = (self.num_historical_steps - 1) // self.shift - 1 + t
                span = int(self.time_span // self.shift)
                j0 = max(0, cur - span)
                S = torch.arange(j0, cur, device=pos_a.device)
                nS = S.numel()
                a_idx, s_idx = mask[:, S].nonzero(as_tuple=True)
                edge_index_t = torch.stack([a_idx * nS + s_idx, a_idx], dim=0)
                rel_pos_t = pos_a[a_idx, S[s_idx]] - pos_a[a_idx, cur]
                r_t = torch.stack(
                    [torch.norm(rel_pos_t[:, :2], p=2, dim=-1),
                     angle_between_2d_vectors(ctr_vector=head_vector_a[a_idx, cur],
                                              nbr_vector=rel_pos_t[:, :2]),
                     wrap_angle(head_a[a_idx, S[s_idx]] - head_a[a_idx, cur]),
                     (S[s_idx] - cur).to(rel_pos_t.dtype)], dim=-1)
                r_t = self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)
                pos_cur = pos_a[:, cur, :2]
                pos_pl1 = data['pt_token']['position'][:, :2].contiguous()
                orient_pl1 = data['pt_token']['orientation'].contiguous()
                if isinstance(data, Batch):
                    batch_a1 = data['agent']['batch']
                    batch_pl1 = data['pt_token']['batch']
                else:
                    batch_a1 = torch.zeros(num_agent, dtype=torch.long, device=pos_a.device)
                    batch_pl1 = torch.zeros(pos_pl1.size(0), dtype=torch.long, device=pos_a.device)
                edge_index_pl2a = radius(x=pos_cur, y=pos_pl1, r=self.pl2a_radius,
                                         batch_x=batch_a1, batch_y=batch_pl1, max_num_neighbors=300)
                rel_pos_pl2a = pos_pl1[edge_index_pl2a[0]] - pos_cur[edge_index_pl2a[1]]
                r_pl2a = torch.stack(
                    [torch.norm(rel_pos_pl2a[:, :2], p=2, dim=-1),
                     angle_between_2d_vectors(ctr_vector=head_vector_a[edge_index_pl2a[1], cur],
                                              nbr_vector=rel_pos_pl2a[:, :2]),
                     wrap_angle(orient_pl1[edge_index_pl2a[0]] - head_a[edge_index_pl2a[1], cur])], dim=-1)
                r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
                edge_index_a2a = radius_graph(x=pos_cur, r=self.a2a_radius, batch=batch_a1,
                                              loop=False, max_num_neighbors=300)
                rel_pos_a2a = pos_cur[edge_index_a2a[0]] - pos_cur[edge_index_a2a[1]]
                r_a2a = torch.stack(
                    [torch.norm(rel_pos_a2a[:, :2], p=2, dim=-1),
                     angle_between_2d_vectors(ctr_vector=head_vector_a[edge_index_a2a[1], cur],
                                              nbr_vector=rel_pos_a2a[:, :2]),
                     wrap_angle(head_a[edge_index_a2a[0], cur] - head_a[edge_index_a2a[1], cur])], dim=-1)
                r_a2a = self.r_a2a_emb(continuous_inputs=r_a2a, categorical_embs=None)
                y = feat_a[:, cur]
                for i in range(self.num_layers):
                    src_full = feat_a if i == 0 else feat_a_t_dict[i]
                    x_src_t = src_full[:, S].reshape(-1, self.hidden_dim)
                    y = self.t_attn_layers[i]((x_src_t, y), r_t, edge_index_t)
                    y = self.pt2a_attn_layers[i]((map_enc['x_pt'], y), r_pl2a, edge_index_pl2a)
                    y = self.a2a_attn_layers[i](y, r_a2a, edge_index_a2a)
                    # clone 후 in-place 대입 — gradient 필요(no_grad 아님)라 이전 스텝에서
                    # 이미 autograd 그래프에 쓰인 버전을 훼손하면 안 됨(inference()는
                    # no_grad라 원래 이 clone이 없어도 안전했음).
                    feat_a_t_dict[i + 1] = feat_a_t_dict[i + 1].clone()
                    feat_a_t_dict[i + 1][:, cur] = y
                feat_a = feat_a.clone()
                feat_a[:, cur] = y

            step_idx = (self.num_historical_steps - 1) // self.shift - 1 + t
            gt_step_idx = (self.num_historical_steps - 1) // self.shift + t
            next_token_prob = self.token_predict_head(feat_a[:, step_idx])
            next_token_prob_softmax = torch.softmax(next_token_prob, dim=-1)
            topk_prob, next_token_idx = torch.topk(next_token_prob_softmax, k=num_k, dim=-1)

            expanded_index = next_token_idx[..., None, None, None].expand(-1, -1, 6, 4, 2)
            next_token_traj = torch.gather(agent_token_traj_all, 1, expanded_index)

            theta = head_a[:, step_idx]
            cos, sin = theta.cos(), theta.sin()
            rot_mat = torch.zeros((num_agent, 2, 2), device=theta.device)
            rot_mat[:, 0, 0] = cos
            rot_mat[:, 0, 1] = sin
            rot_mat[:, 1, 0] = -sin
            rot_mat[:, 1, 1] = cos
            agent_diff_rel = torch.bmm(next_token_traj.view(-1, 4, 2),
                                       rot_mat[:, None, None, ...].repeat(1, num_k, self.shift + 1, 1, 1).view(
                                           -1, 2, 2)).view(num_agent, num_k, self.shift + 1, 4, 2)
            agent_pred_rel = agent_diff_rel + pos_a[:, step_idx, :][:, None, None, None, ...]

            topk_prob = topk_prob.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            topk_prob = topk_prob.clamp(min=1e-8)
            topk_prob = topk_prob / topk_prob.sum(dim=-1, keepdim=True)

            # ── CAT-K 선택: inference()의 top-1/sample 대신, GT 다음 위치에 제일 가까운
            # top-K 후보를 고름(topk_prob_sampled_with_dist, temp가 작을수록 결정적) ──
            real_t = self.shift * (gt_step_idx + 1)                              # 토큰 j <-> 실제 시점 5*(j+1)
            gt_pos_next = raw_pos_all[:, real_t]                                 # 원본 GT 위치
            gt_valid_next = gt_valid_mask[:, gt_step_idx]
            cand_pos = agent_pred_rel[:, :, -1].mean(dim=2)
            dist = (cand_pos - gt_pos_next[:, None, :]).norm(dim=-1)
            adjusted_logits = torch.where(
                gt_valid_next[:, None], -dist / temp, torch.log(topk_prob))
            sample_index = Categorical(logits=adjusted_logits).sample().unsqueeze(-1)

            agent_pred_rel = agent_pred_rel.gather(dim=1,
                                                   index=sample_index[..., None, None, None].expand(-1, -1, 6, 4,
                                                                                                    2))[:, 0, ...]
            # 아래 pos_a/head_a/agent_token_emb 전부 clone 후 in-place — 이전 스텝들에서
            # 이미 autograd 그래프에 쓰인 버전을 훼손하면 backward 시 버전 충돌이 남.
            pos_a = pos_a.clone()
            pos_a[:, gt_step_idx] = agent_pred_rel[:, -1, ...].clone().mean(dim=1)
            diff_xy = agent_pred_rel[:, -1, 0, :] - agent_pred_rel[:, -1, 3, :]
            head_a = head_a.clone()
            head_a[:, gt_step_idx] = torch.arctan2(diff_xy[:, 1], diff_xy[:, 0])
            selected_idx = next_token_idx.gather(dim=1, index=sample_index).squeeze(-1)

            # ── 재라벨링(DAgger식): 정답 토큰을 "GT 궤적 기준 라벨(gt_token_idx_all)"이 아니라
            # "지금 롤아웃 상태(pos_a/head_a[step_idx])에서 GT 다음 박스로 가려면 어떤 토큰이어야
            # 하는가"로 다시 정한다. 롤아웃이 GT에서 벗어나 있으면 GT 기준 라벨은 교정이
            # 아니라 GT의 상대 동작을 그대로 따라 하라는 잘못된 지시가 되기 때문.
            # (rot_mat/pos는 위 후보 배치와 동일한 롤아웃 현재 pose — 프레임 일치)
            with torch.no_grad():
                all_end = agent_token_traj_all[:, :, -1]                       # (A, V, 4, 2) local
                n_vocab = all_end.shape[1]
                all_world = torch.bmm(all_end.reshape(num_agent, n_vocab * 4, 2), rot_mat
                                      ).view(num_agent, n_vocab, 4, 2) + pos_a[:, step_idx][:, None, None, :]
                _h = raw_head_all[:, real_t]
                _x, _y = raw_pos_all[:, real_t, 0], raw_pos_all[:, real_t, 1]
                _hc, _hs = 0.5 * _h.cos(), 0.5 * _h.sin()
                _w, _l = agent_wl[:, 0], agent_wl[:, 1]
                _lc, _ls, _wc, _ws = _l * _hc, _l * _hs, _w * _hc, _w * _hs
                gt_contour_next = torch.stack([                                  # (A, 4, 2) 좌상전/우전/우후/좌후 (토큰 박스와 같은 순서)
                    torch.stack([_x + _lc - _ws, _y + _ls + _wc], dim=-1),
                    torch.stack([_x + _lc + _ws, _y + _ls - _wc], dim=-1),
                    torch.stack([_x - _lc + _ws, _y - _ls - _wc], dim=-1),
                    torch.stack([_x - _lc - _ws, _y - _ls + _wc], dim=-1)], dim=1)
                relabel_dist = (all_world - gt_contour_next[:, None]).norm(dim=-1).sum(-1)   # (A, V)
                relabel_idx = relabel_dist.argmin(-1)                           # (A,)
            step_probs.append(next_token_prob)
            step_gts.append(relabel_idx)
            step_gts_teacher.append(gt_token_idx_all[:, gt_step_idx])           # 진단용(예전 라벨)
            step_eval_masks.append(gt_valid_next & (agent_category == 3) & eval_mask)

            agent_token_emb = agent_token_emb.clone()
            agent_token_emb[veh_mask, gt_step_idx] = self.agent_token_emb_veh[selected_idx[veh_mask]]
            agent_token_emb[ped_mask, gt_step_idx] = self.agent_token_emb_ped[selected_idx[ped_mask]]
            agent_token_emb[cyc_mask, gt_step_idx] = self.agent_token_emb_cyc[selected_idx[cyc_mask]]
            motion_vector_a = torch.cat([pos_a.new_zeros(data['agent']['num_nodes'], 1, self.input_dim),
                                         pos_a[:, 1:] - pos_a[:, :-1]], dim=1)
            head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)
            x_a = torch.stack(
                [torch.norm(motion_vector_a[:, :, :2], p=2, dim=-1),
                 angle_between_2d_vectors(ctr_vector=head_vector_a, nbr_vector=motion_vector_a[:, :, :2])], dim=-1)
            x_a = self.x_a_emb(continuous_inputs=x_a.view(-1, x_a.size(-1)), categorical_embs=categorical_embs)
            x_a = x_a.view(-1, num_step, self.hidden_dim)
            feat_a = torch.cat((agent_token_emb, x_a), dim=-1)
            feat_a = self.fusion_emb(feat_a)

        return {
            'step_probs': step_probs,           # list of (num_agent, token_size), grad 有
            'step_gts': step_gts,               # list of (num_agent,) 롤아웃 상태 기준으로 재라벨링된 정답
            'step_gts_teacher': step_gts_teacher,  # 진단용: GT 궤적 기준 예전 라벨
            'step_eval_masks': step_eval_masks, # list of (num_agent,) bool
        }
