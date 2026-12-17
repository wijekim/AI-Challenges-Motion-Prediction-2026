"""
val_new/train_new를 만들 때 썼던 방법: 지역(hanam/jeju/livinglab)별로 날짜순 정렬 후,
뒤쪽(가장 최근) 날짜들을 val로 떼어낸다. 조직위의 val_full("각 지역 시간순 마지막 날짜")과
같은 원리 — 씬 단위가 아니라 "날짜" 단위로 미리 떼어내야, 같은 로그(연속 주행)가
train/val에 걸쳐 섞이는 정보 누수가 안 생긴다.

사용법:
  python tools/split_val_by_date.py \
      --raw_root /mnt/d/Users/wjkim/train_data \
      --val_fraction 0.10 \
      --out_dir data_splits

출력:
  data_splits/train_new.txt, data_splits/val_new.txt
  (각 줄은 raw tfrecord 파일의 전체 경로 — dataset_preprocess.py의 --file_list 입력으로 바로 사용 가능)
"""
import argparse
import os
from collections import defaultdict


def collect_files_by_region_date(raw_root):
    """raw_root/<region>/<date>/*.tfrecord 구조를 훑어서 (region, date) -> [파일경로,...] 로 묶는다."""
    by_region_date = defaultdict(list)
    for region in sorted(os.listdir(raw_root)):
        region_dir = os.path.join(raw_root, region)
        if not os.path.isdir(region_dir):
            continue
        for date in sorted(os.listdir(region_dir)):
            date_dir = os.path.join(region_dir, date)
            if not os.path.isdir(date_dir):
                continue
            for fname in os.listdir(date_dir):
                if fname.endswith('.tfrecord'):
                    by_region_date[(region, date)].append(os.path.join(date_dir, fname))
    return by_region_date


def split_by_trailing_dates(by_region_date, val_fraction):
    """지역별로 날짜를 정렬한 뒤, 뒤(가장 최근)에서부터 floor(날짜수 * val_fraction)개의
    '날짜'를 val로 뗀다. 실제 val_new/train_new를 역산해본 결과, 씬 개수가 아니라
    '날짜 개수'의 10%(내림)로 자른 것으로 확인됨 — hanam(9/99일), livinglab(3/30일)은
    정확히 일치, jeju만 1개 날짜 차이(계산상 4개인데 실제 5개) — 아마 최소 씬 수 확보 등
    수동 보정이 있었던 것으로 추정. 완전히 자동으로 100% 재현되진 않을 수 있으니,
    지역별로 --val_fraction 이나 결과 날짜 목록을 보고 필요시 수동 조정할 것."""
    regions = sorted({r for r, _ in by_region_date})
    train_files, val_files = [], []

    for region in regions:
        dates = sorted(d for (r, d) in by_region_date if r == region)
        n_val_dates = int(len(dates) * val_fraction)  # floor
        val_dates = set(dates[len(dates) - n_val_dates:]) if n_val_dates > 0 else set()

        val_count = 0
        for d in dates:
            files = by_region_date[(region, d)]
            if d in val_dates:
                val_files.extend(files)
                val_count += len(files)
            else:
                train_files.extend(files)

        total = sum(len(by_region_date[(region, d)]) for d in dates)
        print(f'[{region}] 날짜 {len(dates)}개 중 val {n_val_dates}개 / '
             f'씬 전체 {total} / val 씬 {val_count} ({val_count/total:.1%}) '
             f'/ val 날짜: {sorted(val_dates)}')

    return train_files, val_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_root', type=str, required=True,
                        help='raw tfrecord 루트 (예: /mnt/d/Users/wjkim/train_data)')
    parser.add_argument('--val_fraction', type=float, default=0.10,
                        help='지역별 val로 뗄 목표 비율 (기본 10%%)')
    parser.add_argument('--out_dir', type=str, default='data_splits')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    by_region_date = collect_files_by_region_date(args.raw_root)
    train_files, val_files = split_by_trailing_dates(by_region_date, args.val_fraction)

    train_path = os.path.join(args.out_dir, 'train_new.txt')
    val_path = os.path.join(args.out_dir, 'val_new.txt')
    with open(train_path, 'w') as f:
        f.write('\n'.join(sorted(train_files)) + '\n')
    with open(val_path, 'w') as f:
        f.write('\n'.join(sorted(val_files)) + '\n')

    print(f'\ntrain: {len(train_files)}개 -> {train_path}')
    print(f'val:   {len(val_files)}개 -> {val_path}')


if __name__ == '__main__':
    main()
