"""
train_unseen_half를 만들 때 썼던 방법: 조직위가 train_half(baseline 사전학습 데이터)를
만든 방식(격번 서브샘플링)을 그대로 재현한다. 조직위 답변 기준:
  1) 원본 주행 로그(연속 녹화 세션) 안에서 "씬" 단위로 격번
  2) 정렬 기준은 로그 내 타임스탬프(오프셋 숫자) 순 — 파일명 문자열 정렬 아님
  3) 로그별로 독립 적용 (로그 1개 = 지역 1개 소속이므로 결과적으로 지역별 격번과 동일)

train_new(76,173개)에 이 방법을 적용하면 even-index 39,011개가 나와서, 조직위가
말한 공식 train_half(39,006개)와 거의 정확히 일치하는 걸 확인함(5개 차이는 val 경계
미세 차이로 추정). 즉 even-index = baseline이 학습에 쓴 절반, odd-index = 안 쓴 절반.

파일명 규칙 (전처리된 pkl 기준):
  {region}_{date}__{log_start_timestamp}_{offset}s_{version}_{session_id}_{index}.pkl
  예: hanam_2025-08-21__2025-08-21-12-40-32_1005s_v6_GYGI2_0000.pkl
  "로그"의 identity = (region, date, log_start_timestamp) 로 그룹핑 (session_id/index는 무시)

사용법:
  # even(=baseline이 학습에 쓴 절반)과 odd(=안 쓴 절반) 둘 다 심링크로 생성
  python tools/split_train_alternating.py \
      --src_dir data/processed/train_new \
      --out_even data/processed/train_seen_half \
      --out_odd data/processed/train_unseen_half
"""
import argparse
import os
import re
from collections import defaultdict

PATTERN = re.compile(
    r'^(?P<region>\w+)_(?P<date>[\d-]+)__(?P<logts>[\d-]+)_(?P<offset>\d+)s_(?P<rest>.+)\.pkl$'
)


def group_by_log(src_dir):
    files = os.listdir(src_dir)
    groups = defaultdict(list)
    unmatched = 0
    for f in files:
        m = PATTERN.match(f)
        if not m:
            unmatched += 1
            continue
        key = (m.group('region'), m.group('date'), m.group('logts'))
        offset = int(m.group('offset'))
        groups[key].append((offset, f))
    if unmatched:
        print(f'경고: 패턴에 안 맞는 파일 {unmatched}개는 건너뜀')
    return groups


def split_even_odd(groups):
    even_files, odd_files = [], []
    for key, items in groups.items():
        items.sort(key=lambda x: x[0])  # 로그 내 타임스탬프(오프셋) 순 정렬
        even_files.extend(f for _, f in items[0::2])
        odd_files.extend(f for _, f in items[1::2])
    return even_files, odd_files


def make_symlinks(src_dir, file_list, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    src_dir_abs = os.path.abspath(src_dir)
    for f in file_list:
        src = os.path.join(src_dir_abs, f)
        dst = os.path.join(out_dir, f)
        if os.path.islink(dst) and not os.path.exists(dst):
            os.unlink(dst)  # 다른 컴퓨터에서 복사돼 깨진 링크는 교체 (exists()는 깨진 링크를 False로 봐서 symlink가 FileExistsError로 죽음)
        if not os.path.lexists(dst):
            os.symlink(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir', type=str, required=True,
                        help='격번 적용할 전처리된 pkl 디렉토리 (예: data/processed/train_new)')
    parser.add_argument('--out_even', type=str, default=None,
                        help='even-index(=baseline이 학습에 쓴 절반) 출력 디렉토리')
    parser.add_argument('--out_odd', type=str, default=None,
                        help='odd-index(=baseline이 안 쓴 절반) 출력 디렉토리')
    args = parser.parse_args()

    groups = group_by_log(args.src_dir)
    print(f'로그 개수: {len(groups)}')

    even_files, odd_files = split_even_odd(groups)
    print(f'even(baseline이 학습에 씀): {len(even_files)}개')
    print(f'odd(baseline이 안 씀):      {len(odd_files)}개')

    if args.out_even:
        make_symlinks(args.src_dir, even_files, args.out_even)
        print(f'-> {args.out_even} 에 심링크 생성')
    if args.out_odd:
        make_symlinks(args.src_dir, odd_files, args.out_odd)
        print(f'-> {args.out_odd} 에 심링크 생성')


if __name__ == '__main__':
    main()
