"""
LoRA(Low-Rank Adaptation) — 기존 nn.Linear는 얼리고, 저랭크(A, B) 행렬만 학습해서
그 출력을 원본 출력에 더하는 방식. 풀파인튜닝보다 학습 파라미터가 훨씬 적어서
가볍고, freeze_map처럼 통째로 얼리는 것보다는 표현을 실제로 조금씩 바꿀 수 있음.

SMART의 모든 attention(t_attn/pt2a_attn/a2a_attn/pt2pt)이 smart.layers.AttentionLayer를
공유해서 쓰기 때문에, 이 클래스 안의 nn.Linear(to_q/to_k/to_v/to_out)만 골라
LoRALinear로 갈아끼우면 전체 attention 레이어에 일괄 적용된다.
"""
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """기존 nn.Linear를 감싸서, 원본은 얼리고 저랭크 A/B만 학습 가능하게 만든다.
    B를 0으로 초기화해서, 학습 시작 시점엔 원본 Linear와 완전히 동일하게 동작한다
    (LoRA 학습 전에는 pretrained 모델 동작을 그대로 보존)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = None):
        super().__init__()
        self.base = base_linear
        self.base.requires_grad_(False)

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        self.rank = rank
        self.alpha = alpha if alpha is not None else float(rank)
        self.scale = self.alpha / self.rank

        # base_linear가 이미 GPU/fp16 등으로 옮겨진 뒤에 LoRALinear가 생성될 수 있으므로
        # (실제 학습 흐름: 체크포인트 로드로 모델이 GPU에 올라간 뒤 apply_lora 호출),
        # torch.zeros(...) 기본값(CPU)에 남지 않도록 base_linear.weight와 같은
        # device/dtype으로 명시적으로 생성한다. 안 그러면 "cuda:0 vs cpu" 에러 발생.
        ref = base_linear.weight
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features, device=ref.device, dtype=ref.dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=ref.device, dtype=ref.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B는 0으로 초기화 — 초기 LoRA 출력이 0이 되게 해서 원본 동작 보존

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + lora_out * self.scale


def apply_lora(model: nn.Module, rank: int = 8, alpha: float = None,
               target_modules=('to_q', 'to_k', 'to_v', 'to_out')):
    """model 안의 모든 AttentionLayer를 찾아서, target_modules에 해당하는
    nn.Linear들을 LoRALinear로 교체한다. 원본 가중치는 얼리고, 새로 추가된
    lora_A/lora_B 파라미터 리스트를 반환한다 (옵티마이저에 넘길 학습 대상).

    target_modules에 'ff_mlp'가 있으면, to_q 등처럼 직접 속성이 아니라
    nn.Sequential(ff_mlp[0], ReLU, Dropout, ff_mlp[3])이라 별도로 처리한다 —
    Sequential 안의 두 nn.Linear(ff_mlp[0], ff_mlp[3])를 각각 LoRALinear로 교체."""
    from smart.layers.attention_layer import AttentionLayer

    lora_params = []
    n_replaced = 0
    direct_targets = [name for name in target_modules if name != 'ff_mlp']
    wrap_ffn = 'ff_mlp' in target_modules

    for module in model.modules():
        if isinstance(module, AttentionLayer):
            for name in direct_targets:
                if not hasattr(module, name):
                    continue
                orig = getattr(module, name)
                if isinstance(orig, nn.Linear):
                    wrapped = LoRALinear(orig, rank=rank, alpha=alpha)
                    setattr(module, name, wrapped)
                    lora_params.append(wrapped.lora_A)
                    lora_params.append(wrapped.lora_B)
                    n_replaced += 1
            if wrap_ffn:
                for idx, sub in enumerate(module.ff_mlp):
                    if isinstance(sub, nn.Linear):
                        wrapped = LoRALinear(sub, rank=rank, alpha=alpha)
                        module.ff_mlp[idx] = wrapped
                        lora_params.append(wrapped.lora_A)
                        lora_params.append(wrapped.lora_B)
                        n_replaced += 1

    print(f'[apply_lora] rank={rank}: AttentionLayer {n_replaced}개 Linear를 LoRA로 교체')
    return lora_params


def _merge_one(child: 'LoRALinear') -> nn.Linear:
    """LoRALinear 하나를 병합된 평범한 nn.Linear로 변환한다."""
    merged = nn.Linear(child.base.in_features, child.base.out_features,
                       bias=child.base.bias is not None)
    with torch.no_grad():
        delta = (child.lora_B @ child.lora_A) * child.scale
        merged.weight.copy_(child.base.weight + delta)
        if child.base.bias is not None:
            merged.bias.copy_(child.base.bias)
    return merged.to(device=child.base.weight.device, dtype=child.base.weight.dtype)


def merge_lora(model: nn.Module):
    """학습이 끝난 LoRALinear들을 찾아서, A/B가 학습한 변화량(delta = B@A*scale)을
    원본(base) 가중치에 더해 합친 뒤, 다시 평범한 nn.Linear로 되돌린다.
    합친 뒤의 체크포인트는 val.py/generate_submission.py 등 LoRA를 전혀 모르는 원본
    스크립트에서도 그대로 로드 가능 — LoRA 인식 버전을 스크립트마다 따로 만들 필요가 없어짐.

    ff_mlp(nn.Sequential) 안의 LoRALinear는 named_children()으로는 안 잡혀서
    (ff_mlp 자체가 자식이고 그 안까지는 안 내려감) 별도로 순회한다."""
    from smart.layers.attention_layer import AttentionLayer

    n_merged = 0
    for module in model.modules():
        if isinstance(module, AttentionLayer):
            for name, child in list(module.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(module, name, _merge_one(child))
                    n_merged += 1
            for idx, sub in enumerate(module.ff_mlp):
                if isinstance(sub, LoRALinear):
                    module.ff_mlp[idx] = _merge_one(sub)
                    n_merged += 1

    print(f'[merge_lora] {n_merged}개 LoRALinear를 원본 nn.Linear 구조로 병합 완료')
    return model
