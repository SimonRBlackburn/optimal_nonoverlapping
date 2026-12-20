"""Run the bundled checks, stopping on the first error."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def check_counts(q, path, limit):
    # For a fixed prefix polynomial R, cache coefficients of (qz-1)/(1-R).
    previous = None
    with path.open(newline='', encoding='utf-8-sig') as source:
        rows = csv.DictReader(source, strict=True)
        for n in range(1, limit+1):
            row = next(rows, None)
            if row is None or row['n'] != str(n):
                raise ValueError(f'{path}: expected length {n}')
            digits = row['right_digits']
            r = tuple(map(int, digits))
            size = int(row[f'S_{q}_n'])
            if n == 1:
                if r or size != q:
                    raise ValueError(f'{path}: incorrect length-one row')
                continue
            if not r or not r[0] or max(r) >= q or len(r) >= n:
                raise ValueError(f'{path}: invalid digits at {n}')
            if previous != r:
                previous = r
                f = [-1, q-r[0]]
                terms = [(i,v) for i,v in enumerate(r,1) if v]
            while len(f) <= n:
                j = len(f)
                value = sum(v*f[j-i] for i,v in terms if i <= j)
                if value < 0:
                    raise ValueError(f'{path}: infeasible at {n}, index {j}')
                f.append(value)
            if f[n] != size:
                raise ValueError(f'{path}: wrong cardinality at {n}')
        if limit == 4095 and next(rows, None) is not None:
            raise ValueError(f'{path}: extra rows')
    print(f'q={q}: cardinalities and feasibility checked through {limit}', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q', type=int, choices=range(2,10))
    parser.add_argument('--through', type=int, default=4095)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--counts-only', action='store_true', help='skip optimality proofs')
    args = parser.parse_args()
    if not 2 <= args.through <= 4095 or args.jobs < 1:
        parser.error('Use 2 <= through <= 4095 and jobs >= 1')
    tables = {q: ROOT/f's{q}_1_4095.csv' for q in ([args.q] if args.q else range(2,10))}
    for q, path in tables.items():
        check_counts(q, path, args.through)
    if args.counts_only:
        return
    for q, path in tables.items():
        if q == 2:
            cmd = [ROOT/'s2_verify_4095_checked.py', path]
        else:
            cmd = [ROOT/'s3_to_10_verify.py', str(q), '--check', path, '--jobs', str(args.jobs)]
        subprocess.run([sys.executable, *cmd, '--through', str(args.through)],
                       check=True, stdout=subprocess.DEVNULL)
    print('All requested optimality checks passed.')

if __name__ == '__main__':
    main()
