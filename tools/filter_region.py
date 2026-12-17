"""
특정 지역(region)을 제외한 서브셋을 심링크로 만든다.
train_unseen_half_no_livinglab을 만들 때 쓴 방법 — 공식 test set엔 livinglab이
없어서(hanam+jeju만), 파인튜닝 데이터에서도 livinglab을 빼고 테스트해보기 위함.

파일명 규칙: {region}_{date}__...pkl 에서 맨 앞 region 토큰 기준으로 필터링.

사용법:
  # livinglab 빼고 나머지 전부
  python tools/filter_region.py \
      --src data/processed/train_unseen_half \
      --dst data/processed/train_unseen_half_no_livinglab \
      --exclude livinglab

  # hanam만 남기기 (jeju, livinglab 제외)
  python tools/filter_region.py \
      --src data/processed/train_new \
      --dst data/processed/train_hanam_only \
      --include hanam
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', type=str, required=True, help='원본 디렉토리')
    parser.add_argument('--dst', type=str, required=True, help='필터링된 결과를 심링크로 만들 디렉토리')
    parser.add_argument('--exclude', type=str, nargs='*', default=[],
                        help='제외할 지역명 (예: livinglab)')
    parser.add_argument('--include', type=str, nargs='*', default=[],
                        help='이것만 남길 지역명 (지정하면 --exclude는 무시)')
    args = parser.parse_args()

    if not args.exclude and not args.include:
        raise SystemExit('--exclude 또는 --include 중 하나는 지정해야 함')

    os.makedirs(args.dst, exist_ok=True)
    src_dir_abs = os.path.abspath(args.src)

    files = os.listdir(args.src)
    kept = []
    for f in files:
        region = f.split('_')[0]
        if args.include:
            if region in args.include:
                kept.append(f)
        else:
            if region not in args.exclude:
                kept.append(f)

    for f in kept:
        src = os.path.join(src_dir_abs, f)
        dst = os.path.join(args.dst, f)
        if not os.path.exists(dst):
            os.symlink(src, dst)

    print(f'{len(files)}개 중 {len(kept)}개를 {args.dst} 에 심링크로 생성')
    from collections import Counter
    counts = Counter(f.split('_')[0] for f in kept)
    for region, n in counts.items():
        print(f'  {region}: {n}')


if __name__ == '__main__':
    main()
