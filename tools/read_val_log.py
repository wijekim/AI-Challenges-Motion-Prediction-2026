"""
lightning_logs/version_N에 저장된 tfevents를 재학습/재검증 없이 터미널에서 바로 조회.

사용법:
  # 전체 버전을 최신순으로 요약 (mtime + 마지막 val 지표)
  python tools/read_val_log.py --list

  # 특정 버전의 지표를 전체 스텝까지 상세히 확인
  python tools/read_val_log.py --version version_40

  # 최근 N개 버전만
  python tools/read_val_log.py --list --recent 10

  # 특정 체크포인트 디렉토리(예: freez_road/)의 각 epoch=NN.ckpt가
  # 어느 lightning_logs 버전에서 저장됐는지 시각 매칭으로 추정
  python tools/read_val_log.py --match-ckpt-dir freez_road
"""
import argparse
import datetime
import glob
import os

from tensorflow.python.summary.summary_iterator import summary_iterator

LOG_TAGS = ['val_minADE', 'val_minFDE', 'val_cls_acc', 'val_loss', 'train_loss_epoch']


def find_logs_root():
    for cand in ['/home/airlab/SMART/lightning_logs', 'lightning_logs', '../lightning_logs']:
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError('lightning_logs 디렉토리를 찾을 수 없습니다')


def read_metrics(event_file):
    metrics = {}
    max_step = 0
    for e in summary_iterator(event_file):
        for val in e.summary.value:
            if val.HasField('simple_value'):
                metrics.setdefault(val.tag, []).append((e.step, val.simple_value))
                max_step = max(max_step, e.step)
    return metrics, max_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--list', action='store_true', help='모든 버전을 최신순으로 요약')
    parser.add_argument('--version', type=str, default=None, help='특정 버전(예: version_40) 상세 조회')
    parser.add_argument('--recent', type=int, default=20, help='--list에서 몇 개까지 보여줄지')
    parser.add_argument('--match-ckpt-dir', type=str, default=None,
                        help='이 디렉토리의 epoch=NN.ckpt 저장 시각과 가장 가까운 lightning_logs 버전을 매칭')
    parser.add_argument('--tolerance-min', type=float, default=15,
                        help='--match-ckpt-dir에서 허용할 시간 오차(분)')
    args = parser.parse_args()

    root = find_logs_root()

    if args.match_ckpt_dir:
        version_times = []
        for d in glob.glob(os.path.join(root, 'version_*')):
            files = glob.glob(os.path.join(d, 'events.out.tfevents.*'))
            if files:
                version_times.append((os.path.getmtime(files[0]), os.path.basename(d)))
        version_times.sort()

        ckpts = sorted(glob.glob(os.path.join(args.match_ckpt_dir, 'epoch=*.ckpt')))
        print(f'{"checkpoint":<16} {"저장시각":<26} {"매칭 버전":<14} 시간차(분)')
        for ck in ckpts:
            ck_mtime = os.path.getmtime(ck)
            best = min(version_times, key=lambda vt: abs(vt[0] - ck_mtime)) if version_times else None
            ck_ts = datetime.datetime.fromtimestamp(ck_mtime)
            if best is None:
                print(f'{os.path.basename(ck):<16} {str(ck_ts):<26} (매칭 실패)')
                continue
            diff_min = abs(best[0] - ck_mtime) / 60
            flag = '' if diff_min <= args.tolerance_min else '  <- 오차 큼, 신뢰 낮음'
            print(f'{os.path.basename(ck):<16} {str(ck_ts):<26} {best[1]:<14} {diff_min:6.1f}{flag}')
        return

    if args.version:
        files = glob.glob(os.path.join(root, args.version, 'events.out.tfevents.*'))
        if not files:
            print(f'{args.version}: 이벤트 파일 없음')
            return
        metrics, max_step = read_metrics(files[0])
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(files[0]))
        print(f'=== {args.version} (수정시각 {mtime}, max_step={max_step}) ===')
        if not metrics:
            print('  (기록된 스칼라 없음 — 학습 중 크래시했거나 sanity check만 돈 경우)')
        for tag, points in metrics.items():
            print(f'  {tag}:')
            for step, v in points:
                print(f'    step={step:>6}  {v}')
        return

    versions = []
    for d in glob.glob(os.path.join(root, 'version_*')):
        files = glob.glob(os.path.join(d, 'events.out.tfevents.*'))
        if not files:
            continue
        versions.append((os.path.getmtime(files[0]), os.path.basename(d), files[0]))
    versions.sort(reverse=True)

    for mtime, name, f in versions[:args.recent]:
        metrics, max_step = read_metrics(f)
        ts = datetime.datetime.fromtimestamp(mtime)
        kind = 'train' if max_step > 0 else 'val-only'
        line = f'{name:<14} {ts}  [{kind}]'
        summary = []
        for tag in LOG_TAGS:
            if tag in metrics:
                summary.append(f'{tag}={metrics[tag][-1][1]:.4f}')
        if summary:
            line += '  ' + ' '.join(summary)
        print(line)


if __name__ == '__main__':
    main()
