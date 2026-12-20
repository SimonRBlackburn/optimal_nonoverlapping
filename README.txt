Maximum non-overlapping codes, q = 2,...,9 and n = 1,...,4095
============================================================

Download all files into a directory then open terminal there.
Use Python 3.11 or later. Only the standard library is needed.

  python3 verify.py --through 100
  python3 verify.py --counts-only
  python3 verify.py --q 3 --jobs 4
  python3 verify.py

These commands respectively test a short range for every alphabet,
check all witness sizes and feasibility, run full verification for q=3,
and run full verification for all eight tables. The last can take a
long time. Progress appears in Terminal. The program stops on error.
The --jobs option controls worker processes for q >= 3 only.
Always start at length 1 because the optimality proofs use induction.

Each sQ_1_4095.csv gives n, S_Q_n and right_digits, followed by
additional columns. Treat right_digits as text, one digit per right
count starting with r_1. Omitted counts are zero. At n=1 the empty
list represents the full alphabet. Use arbitrary-precision integers
for cardinalities. Spreadsheet software can silently round them.

verify.py checks the coefficient recurrence for (qz-1)/(1-R(z)),
where R is the polynomial of the supplied right counts. Nonnegative
positive-degree coefficients through n-1 certify feasibility, and
the coefficient at n gives the size for n >= 2. The --counts-only
option stops here and makes no claim about optimality.

For full verification the runner then calls the following scripts.
They can also be run directly from this directory.

  python3 s2_verify_4095_checked.py s2_1_4095.csv > binary_verified.csv
  python3 s3_to_10_verify.py 9 --check s9_1_4095.csv --jobs 4

The binary verifier checks lengths 2 onward, including membership
of the oriented witness in the list of ties. The runner checks the
trivial length 1 separately. The binary GL comparison columns are
informational and are not checked. For q >= 3 the verifier compares
all supplied fields. Use --help on each script for details.
