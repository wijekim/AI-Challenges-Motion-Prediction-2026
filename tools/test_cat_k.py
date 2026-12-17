"""
CAT-K(training_rollout) 정합성 검증. 파일 동기화가 수동이라(git 없음) 다른 컴퓨터에서도
그대로 돌려서 "코드가 제대로 옮겨졌는지" 확인하는 용도. 통과 기준은 각 항목에 표시.

  python tools/test_cat_k.py --ckpt checkpoints/baseline.ckpt
"""
import argparse
import os
import sys

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from torch_geometric.data import Batch  # noqa: E402
from smart.utils.config import load_config_act  # noqa: E402
from smart.datasets.scalable_dataset import MultiDataset  # noqa: E402
from smart.transforms import WaymoTargetBuilder  # noqa: E402
from smart.model import SMART  # noqa: E402
from smart.utils.log import Logging  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(_ROOT, 'checkpoints/baseline.ckpt'))
    ap.add_argument('--config', default=os.path.join(_ROOT, 'configs/validation/val_make.yaml'))
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    config = load_config_act(args.config)
    model = SMART(config.Model)
    model.load_params_from_file(filename=args.ckpt, logger=Logging().log(level='DEBUG'))
    model = model.to(args.device)
    ds = MultiDataset(root=None, split='val', raw_dir=config.Dataset.val_raw_dir,
                      processed_dir=config.Dataset.val_processed_dir,
                      transform=WaymoTargetBuilder(11, 80))
    ds.token_processor.noise = False
    model.noise = False

    def prep(idx, force_cat3=False):
        b = Batch.from_data_list([ds[idx]]).to(args.device)
        b['agent']['av_index'] = b['agent']['av_index'] + b['agent']['ptr'][:-1]
        if force_cat3:
            b['agent']['category'][:] = 3
        return model.sample_pt_pred(model.match_token_map(b))

    ok = True

    print('[0] 파일 동기화 지문 — 3개 파일에 수정이 실제로 들어갔는지 (소스/반환키 검사)')
    import inspect
    src = inspect.getsource(model.encoder.agent_encoder.training_rollout)
    fingerprints = {
        'agent_decoder.py 재라벨링(원본 GT 기준)': 'raw_pos_all' in src and 'relabel_idx' in src,
        'agent_decoder.py hist_mask 충돌 수정': '_hm_prev' in src,
        'agent_decoder.py 미관측 에이전트 제외(eval_mask)': '& eval_mask' in src,
    }
    tmp = prep(3)
    with torch.no_grad():
        _keys = set(model.encoder.training_rollout(tmp, num_k=4, temp=1e-5).keys())
    fingerprints['smart_decoder.py map_enc 재사용'] = {'x_pt', 'map_next_token_prob'} <= _keys
    fingerprints['agent_decoder.py 진단 필드(step_gts_teacher)'] = 'step_gts_teacher' in _keys
    for name, flag in fingerprints.items():
        ok &= flag
        print(f'    {"OK  " if flag else "누락"} {name}')
    print('    (누락이 있으면 해당 파일을 다시 복사하세요)')

    print('[1] 롤아웃 t=0 == teacher-forcing forward()의 대응 열 (eval, 전원 category=3 통일) — 기대: <1e-4')
    model.eval()
    for idx in [3, 42, 100]:
        data = prep(idx, force_cat3=True)
        with torch.no_grad():
            tf = model(data)['next_token_prob'][:, 1]
            ro = model.encoder.training_rollout(data, num_k=32, temp=1e-5)
        v = data['agent']['valid_mask'][:, 10]
        d = (tf[v] - ro['step_probs'][0][v]).abs().max().item()
        flag = d < 1e-4
        ok &= flag
        print(f'    idx={idx} max|diff|={d:.2e}  {"PASS" if flag else "FAIL"}')

    print('[2] train 모드에서 t=0 출력이 결정적(hist_mask 랜덤 마스킹 미유입) — 기대: 차이 <1e-3')
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    data = prep(17)
    with torch.no_grad():
        outs = [model.encoder.training_rollout(data, num_k=32, temp=1e-5)['step_probs'][0] for _ in range(3)]
    mx = max((outs[0] - o).abs().max().item() for o in outs[1:])
    flag = mx < 1e-3   # GPU 합산순서 잡음은 ~1e-5, hist_mask 랜덤 마스킹이 새면 0.1 이상
    ok &= flag
    print(f'    반복 간 max|diff|={mx:.2e} (잡음<1e-3, 마스킹 유입시 >0.1)  {"PASS" if flag else "FAIL"}')

    print('[3] 재라벨링: t=0 불일치 — t=5에 이미 유효했던 에이전트는 ~0%(프레임 일치), 이후 등장 에이전트는 교사라벨 자체가 다른 이전상태 기준이라 참고용')
    model.eval()
    tot, diff = {}, {}
    s_tot = s_diff = l_tot = l_diff = 0
    for idx in [3, 17, 42, 100, 200, 300]:
        if idx >= len(ds):
            continue
        data = prep(idx)
        with torch.no_grad():
            ro = model.encoder.training_rollout(data, num_k=32, temp=1e-5)
        seen5 = data['agent']['valid_mask'][:, 5].bool()
        for t, (new, old, msk) in enumerate(zip(ro['step_gts'], ro['step_gts_teacher'], ro['step_eval_masks'])):
            tot[t] = tot.get(t, 0) + int(msk.sum())
            diff[t] = diff.get(t, 0) + int(((new != old) & msk).sum())
            if t == 0:
                s_tot += int((msk & seen5).sum()); s_diff += int(((new != old) & msk & seen5).sum())
                l_tot += int((msk & ~seen5).sum()); l_diff += int(((new != old) & msk & ~seen5).sum())
    rate_seen = 100 * s_diff / max(s_tot, 1)
    flag = rate_seen < 5
    ok &= flag
    print(f'    t=0 불일치: t=5에 유효했던 에이전트 {s_diff}/{s_tot}={rate_seen:.1f}% (기대<5%)  {"PASS" if flag else "FAIL"}'
          f'  |  이후 등장 에이전트 {l_diff}/{l_tot} (참고용)')
    print('    스텝별 전체 불일치율(%):', [f'{100 * diff[t] / max(tot[t], 1):.0f}' for t in sorted(tot)])

    print('[4] 학습 경로 loss/backward, gradient가 trunk까지 도달, NaN 없음')
    model.train()
    model.cat_k_num_k, model.cat_k_temp = 32, 1e-5
    data = prep(42)
    model.zero_grad()
    loss = model.training_step(data, 0)
    loss.backward()
    head = model.encoder.agent_encoder.token_predict_head.mlp[-1].weight.grad
    trunk = next(model.encoder.agent_encoder.t_attn_layers[0].parameters()).grad
    flag = (torch.isfinite(loss).item() and head is not None and trunk is not None
            and not torch.isnan(head).any().item() and not torch.isnan(trunk).any().item())
    ok &= flag
    print(f'    loss={loss.item():.3f} head_grad={head is not None} trunk_grad={trunk is not None}  '
          f'{"PASS" if flag else "FAIL"}')

    print('\n종합:', 'ALL PASS' if ok else '실패 항목 있음 — 파일 동기화(agent_decoder.py/smart_decoder.py/smart.py) 확인')


if __name__ == '__main__':
    main()
