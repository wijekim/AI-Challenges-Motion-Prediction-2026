"""
val_quick을 만들 때 썼던 방법: val_new(전체 검증셋)에서 N개를 무작위로 뽑아
심링크로 별도 디렉토리를 만든다. 학습 중 매 epoch 도는 자동 검증(rollout 포함)이
전체 val_new(8,966개)로 돌면 너무 오래 걸려서, 빠르게 도는 작은 샘플이 필요해서 만듦.

이미 val_quick에 파일이 일부 있으면(예: 원본 파일이 옮겨져서 깨진 심링크를 다시
채워야 하는 경우), 있는 건 건드리지 않고 부족한 만큼만 새로 채운다.

사용법:
  # 처음 300개로 새로 생성
  python tools/make_val_quick.py --src val_new --dst val_quick --n 300

  # 이미 284개 있는데 300개로 다시 채우기 (부족한 16개만 추가)
  python tools/make_val_quick.py --src val_new --dst val_quick --n 300
"""
import argparse
import os
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', type=str, default='data/processed/val_new',
                        help='심링크 원본이 될 전체 val 디렉토리')
    parser.add_argument('--dst', type=str, default='data/processed/val_quick',
                        help='만들 quick val 디렉토리')
    parser.add_argument('--n', type=int, default=300, help='목표 샘플 수')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)

    existing = set(os.listdir(args.dst))
    if len(existing) >= args.n:
        print(f'이미 {len(existing)}개 있어서(목표 {args.n}) 추가 작업 없음')
        return

    all_src = os.listdir(args.src)
    candidates = [f for f in all_src if f not in existing]

    random.seed(args.seed)
    need = args.n - len(existing)
    picked = random.sample(candidates, need)

    src_dir_abs = os.path.abspath(args.src)
    for f in picked:
        src = os.path.join(src_dir_abs, f)
        dst = os.path.join(args.dst, f)
        if not os.path.exists(dst):
            os.symlink(src, dst)

    print(f'{need}개 추가 -> {args.dst} 총 {len(os.listdir(args.dst))}개')


if __name__ == '__main__':
    main()
