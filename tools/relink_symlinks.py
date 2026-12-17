"""
심링크 폴더(train_unseen_half, val_quick, *_turnup 등)를 다른 컴퓨터로 복사하면, 링크가
원래 컴퓨터의 절대경로(/home/airlab/SMART/...)를 가리키는 채로 깨진다.
이 스크립트는 깨진 링크만 골라서, 링크 대상의 "파일명"을 --real_dir에서 찾아 다시 연결한다.

- 정상 링크와 실파일은 건드리지 않는다(깨진 링크만 교체).
- --real_dir에 파일이 없어서 못 고친 링크는 개수와 예시를 출력하고 종료코드 1로 끝난다.

사용법:
  # 어디로 연결돼 있었는지 먼저 확인
  readlink data/processed/train_unseen_half/$(ls data/processed/train_unseen_half | head -1)

  # 실파일이 있는 폴더(예: train_new)로 다시 연결. --dry_run으로 먼저 개수만 확인 가능
  python tools/relink_symlinks.py --dir data/processed/train_unseen_half --real_dir data/processed/train_new
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True, help='깨진 심링크가 들어있는 폴더')
    ap.add_argument('--real_dir', required=True, help='링크 대상 실파일이 있는 폴더')
    ap.add_argument('--dry_run', action='store_true', help='고치지 않고 개수만 보고')
    args = ap.parse_args()

    real_abs = os.path.abspath(args.real_dir)
    ok = fixed = missing = not_link = 0
    missing_examples = []
    for name in os.listdir(args.dir):
        p = os.path.join(args.dir, name)
        if not os.path.islink(p):
            not_link += 1
            continue
        if os.path.exists(p):
            ok += 1
            continue
        target = os.path.join(real_abs, os.path.basename(os.readlink(p)))
        if not os.path.exists(target):
            missing += 1
            if len(missing_examples) < 3:
                missing_examples.append(target)
            continue
        if not args.dry_run:
            os.unlink(p)
            os.symlink(target, p)
        fixed += 1

    verb = '고칠 수 있음' if args.dry_run else '재연결'
    print(f'정상 {ok} | {verb} {fixed} | 대상 없음 {missing} | 링크 아닌 항목(무시) {not_link}')
    if missing:
        print('대상 없는 링크 예시(--real_dir 경로가 맞는지 확인):')
        for e in missing_examples:
            print('  ', e)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
