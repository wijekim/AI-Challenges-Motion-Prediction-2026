from typing import Dict, Optional
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from smart.modules.agent_decoder import SMARTAgentDecoder
from smart.modules.map_decoder import SMARTMapDecoder


class SMARTDecoder(nn.Module):

    def __init__(self,
                 dataset: str,
                 input_dim: int,
                 hidden_dim: int,
                 num_historical_steps: int,
                 pl2pl_radius: float,
                 time_span: Optional[int],
                 pl2a_radius: float,
                 a2a_radius: float,
                 num_freq_bands: int,
                 num_map_layers: int,
                 num_agent_layers: int,
                 num_heads: int,
                 head_dim: int,
                 dropout: float,
                 map_token: Dict,
                 token_data: Dict,
                 use_intention=False,
                 token_size=512) -> None:
        super(SMARTDecoder, self).__init__()
        self.map_encoder = SMARTMapDecoder(
            dataset=dataset,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_historical_steps=num_historical_steps,
            pl2pl_radius=pl2pl_radius,
            num_freq_bands=num_freq_bands,
            num_layers=num_map_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
            map_token=map_token
        )
        self.agent_encoder = SMARTAgentDecoder(
            dataset=dataset,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_historical_steps=num_historical_steps,
            time_span=time_span,
            pl2a_radius=pl2a_radius,
            a2a_radius=a2a_radius,
            num_freq_bands=num_freq_bands,
            num_layers=num_agent_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
            token_size=token_size,
            token_data=token_data
        )
        self.map_enc = None

    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        map_enc = self.map_encoder(data)
        agent_enc = self.agent_encoder(data, map_enc)
        return {**map_enc, **agent_enc}

    def training_rollout(self, data: HeteroData, num_k: int, temp: float) -> Dict[str, torch.Tensor]:
        # CAT-K closed-loop 파인튜닝용 — map_encoder는 forward()와 동일하게 그대로 씀
        # (map 쪽은 롤아웃 대상이 아니라 agent_encoder만 closed-loop로 돌림).
        map_enc = self.map_encoder(data)
        agent_out = self.agent_encoder.training_rollout(data, map_enc, num_k=num_k, temp=temp)
        return {**map_enc, **agent_out}

    def inference(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        # k-replica 제출 배치(동일 scene 복제)는 맵 인코딩이 전 replica 동일 →
        # replica 0 블록만 인코딩 후 타일 (수치 동일, 호출측이 replica_share_map 로 명시).
        # Batch 는 replica 순서대로 노드/엣지를 블록 연접하므로 앞 1/k 슬라이스 = replica 0.
        if getattr(self, 'replica_share_map', False) and getattr(data, 'num_graphs', 1) > 1:
            k = data.num_graphs
            d0 = HeteroData()
            n_pt = data['pt_token']['num_nodes'] // k
            for key in ('pt_valid_mask', 'pt_pred_mask', 'pt_target_mask', 'position',
                        'orientation', 'token_idx', 'type', 'pl_type'):
                d0['pt_token'][key] = data['pt_token'][key][:n_pt]
            d0['pt_token'].num_nodes = n_pt
            n_pl = data['map_polygon']['num_nodes'] // k
            d0['map_polygon']['light_type'] = data['map_polygon']['light_type'][:n_pl]
            d0['map_polygon'].num_nodes = n_pl
            e = data[('pt_token', 'to', 'map_polygon')]['edge_index']
            d0[('pt_token', 'to', 'map_polygon')]['edge_index'] = e[:, :e.size(1) // k]
            map_enc = {'x_pt': self.map_encoder(d0)['x_pt'].repeat(k, 1)}
        else:
            map_enc = self.map_encoder(data)
        agent_enc = self.agent_encoder.inference(data, map_enc)
        return {**map_enc, **agent_enc}

    def inference_no_map(self, data: HeteroData, map_enc) -> Dict[str, torch.Tensor]:
        agent_enc = self.agent_encoder.inference(data, map_enc)
        return {**map_enc, **agent_enc}
