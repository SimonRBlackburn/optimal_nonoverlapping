#!/usr/bin/env python3
"""Certify maximum binary non-overlapping codes by strong induction.

    python3 s2_verify_4095_checked.py > verified.csv
    python3 s2_verify_4095_checked.py s2_1_4095.csv --through 30

Python 3.9+ with the standard library. The default input is beside this file.
Each output row specifies the entire code by its space-separated right blocks.
Take the length-n words with a block starting at every position 2,...,n and
none at position 1. For example, at n=9 the blocks are 1, 01 and 0011.
The last column counts maximising count vectors with r_2=1 through
degree n-2, ignoring the immaterial split in degree n-1. At n=2,3
there is just one effective vector.

Notation and bounds follow Sections 1-3 of "Maximum binary non-overlapping
codes at every length". A failed bound always leaves the branch open.
All comparisons use integers. A normalised quantity x is stored as Q*x,
with explicit lower or upper rounding where needed.
"""

import argparse
import csv
import sys
from functools import lru_cache
from pathlib import Path

BITS = 76
Q = 1 << BITS


def right_blocks(digits):
    """At occupied lengths i_0 < i_1 < ... take blocks 0^j 1^(i_j-j)."""
    positions = (i for i, bit in enumerate(digits, 1) if bit == "1")
    return tuple("0" * j + "1" * (i - j) for j, i in enumerate(positions))


def candidate(n, digits):
    """Check the digit witness and count its words by the block recurrence."""
    if not digits or not digits.startswith("1") or set(digits) - {"0", "1"}:
        raise ValueError(f"Invalid right digits at n={n}")
    if len(digits) >= n or len(digits) > (n * n - 1).bit_length():
        raise ValueError(f"Invalid support at n={n}")
    blocks = right_blocks(digits)
    lengths = [len(block) for block in blocks]
    v = [1]
    for i in range(1, n + 1):
        v.append(sum(v[i - j] for j in lengths if j <= i))
    return blocks, 2 * v[n - 1] - v[n]


# Coefficient bounds. Neighbouring lengths often use the same prefix.
@lru_cache(maxsize=32)
def series(r):
    """Cache [x^j](1-2x)/(1-R)^(p+1) = 2^j C_{p,j}, with R=sum r_i x^i."""
    terms = [(i, v) for i, v in enumerate(r, 1) if v]
    rows = []

    def coefficients(p, end):
        # The caller requests powers in order, with decreasing end indices.
        if p == len(rows):
            rows.append([1])
        row = rows[p]
        for j in range(len(row), end + 1):
            if p == 0:
                value = -2 if j == 1 else 0
            else:
                value = rows[p - 1][j]
            for i, v in terms:
                if i > j:
                    break
                value += v * row[j - i]
            row.append(value)
        return row

    return coefficients


def floor_scaled(value, j):
    """Round Q * value / 2^j down, also for negative values."""
    return (value << BITS) >> j


def tangent(costs, gain, gap):
    """Certify gain*z - sum(costs[p-2]*z^p) < gap for all z >= 0."""
    if len(costs) == 1:
        return gain * gain < 4 * gap * costs[0]

    # Find t with derivative >= gain. Horner rounds the derivative down.
    derivative = [p * v for p, v in enumerate(costs, 2)]
    scale = 1 << 42
    lo, hi = 0, scale
    while hi - lo > 1:
        mid = (lo + hi) // 2
        value = 0
        for v in reversed(derivative):
            value = (value + v) * mid // scale
        if value >= gain:
            hi = mid
        else:
            lo = mid
    if hi == scale:  # No tested point reached the required slope.
        return False

    # Round sum (p-1)*cost_p*t^p upwards, with t = hi/scale.
    value = 0
    for j in reversed(range(len(costs))):
        value = ((value + (j + 1) * costs[j]) * hi + scale - 1) // scale
    return value * hi < gap * scale


def affine_slope(row, j, p, base, theta):
    """Bound the p-th cost below by base + slope times the total shift."""
    if len(theta) == 1:
        return 0
    slope = Q * Q
    # The rounded upper bounds theta are log concave. At fixed sum the
    # largest product therefore has shifts differing by at most one.
    for shift in range(1, min(j + 1, p * (len(theta) - 1)) + 1):
        u, v = divmod(shift, p)
        product = theta[u] ** (p - v)
        if v:
            product *= theta[u + 1] ** v
        cost = floor_scaled(row[j - shift], j - shift) if shift <= j else 0
        ratio = (cost << (BITS * p)) // product
        slope = min(slope, (ratio - base) // shift)
    # If j+1 was reached the line is nonpositive from that shift onwards.
    return p * slope  # coefficient of the mean shift mu


def higher_order(n, k, H, h, get, gap):
    """Tangent test of Section 2, with E=1 and degrees up to nine."""
    gap = floor_scaled(gap, n)
    if gap <= 0 or 2 * (k + h - 1) > n:
        return False
    m = n - k
    gain = -floor_scaled(H[m], m)
    lower = floor_scaled(-H[m], m)
    if lower <= 0:
        return False

    # C_2 >= 0 implies C_p >= 0 in the needed range for every p >= 2.
    j = n - 2 * k
    if min(get(2, j)[:j + 1]) < 0:
        return False
    bases, slopes = [], []
    for p in range(2, min(9, n // k) + 1):
        j = n - p * k
        bases.append(floor_scaled(get(p, j)[j], j))
        if not tangent(bases, gain, gap):  # try mu=0 before computing slopes
            continue
        if not slopes:
            theta = [Q]
            for i in range(1, h):
                # Upper bound on Q times the ratio of the two linear gains.
                theta.append(-(floor_scaled(H[m - i], m - i) * Q // lower))
            if any(b * b < a * c for a, b, c in zip(theta, theta[1:], theta[2:])):
                return False
        for t in range(len(slopes) + 2, p + 1):
            j = n - t * k
            slopes.append(affine_slope(get(t, j), j, t, bases[t - 2], theta))
        if slopes[0] < 0:
            return False
        # For fixed mass the bound is piecewise linear in mu. It suffices
        # to check zero and the positive-part breakpoints mu = b / (-s).
        for b, s in zip(bases, slopes):
            if s < 0:
                costs = [max(0, x + y * b // (-s)) for x, y in zip(bases, slopes)]
                if not tangent(costs, gain, gap):
                    break
        else:
            return True
    return False


# Weight bounds. F and G are upper bounds on x_i and y_{n-i}.
# A selection chooses A[k] in {0, G[k]}. The best payoff from row i is
# F[i] * max(0, sum_h gamma[h]*A[i+h] - c*sum_{k<i} A[k]).
# Payoffs and budgets are scaled by Q^3.
def uniform(n, a, cap, lam, limit):
    """Uniform rectangles for the prefix 1^a 0."""
    p = Q >> (a + 1)
    c = Q // 2 - p
    # With unit caps, before the first selected column at most h rows
    # can earn the offset-h term p. Later unselected rows earn zero
    # since a*p <= c. The j-th selection has lost (j-1)*c already.
    unit_bound = p * a * (a + 1) // 2
    reward = Q // 2 + (a + 1) * p
    while reward > 0:
        unit_bound += reward
        reward -= c

    def f(i):
        return min(p // 2, cap[i])

    for H in (2 * a + 2, 12, 20):
        if H < 2 * a + 2 or 2 * H >= n:
            continue
        budget = limit - c * lam[n - H + 1] * Q
        if budget < 0:
            continue
        # Round the decreasing row caps up on consecutive intervals.
        # Split this staircase into layers. A layer ending at hi can
        # earn only from columns j >= n-hi-a, each capped by f(n-hi-a).
        hi, previous, area = n - H, 0, 0
        width = max(1, n // 28)
        while hi >= H - a:
            lo = max(H - a, hi - width + 1)
            area += (f(lo) - previous) * f(n - hi - a)
            previous = f(lo)
            hi = lo - 1
        if unit_bound * area <= budget:
            return True
    return False


def frontier(states):
    """Keep only strict payoff records in order of increasing older mass."""
    kept = []
    for mass, payoff in sorted(states.items()):
        if not kept or payoff > kept[-1][1]:
            kept.append((mass, payoff))
    return kept


def exact_box(F, G, gamma, c, H, budget):
    """Exact rectangle calculation, keeping the last s-1 selected amounts."""
    s = len(gamma)
    D = len(F) - H
    current = {(0,) * (s - 1): [(0, 0)]}
    for k in range(H, D + s):
        i = k - s + 1
        following = {}
        for history, states in current.items():
            choices = (0, G[k]) if G[k] else (0,)
            for amount in choices:
                window = history + (amount,)
                gain = sum(x * y for x, y in zip(gamma, window))
                dest = following.setdefault(window[1:], {})
                for mass, payoff in states:
                    value = payoff + F[i] * max(0, gain - c * mass)
                    if value > budget:
                        return False
                    new_mass = mass + window[0]
                    dest[new_mass] = max(value, dest.get(new_mass, 0))
        current = {key: frontier(states) for key, states in following.items()}
    return True


def relaxed_box(F, G, gamma, c, H, budget):
    """First-column relaxation, processing equal column caps together."""
    s = len(gamma)
    D = len(F) - H
    start = H
    while start <= D and G[start] == 0:
        start += 1
    stop = max(start, D - s + 2)
    width = max(1, D // 20)
    groups = []
    for k in range(start, stop, width):
        j = min(stop, k + width)
        G[k:j] = [max(G[k:j])] * (j - k)
        groups.append((k, j))
    groups.extend((i, i + 1) for i in range(stop, D + s))

    current = []
    for k, j in groups:
        u, count = G[k], j - k
        # If this group contains the first selection, bound all earlier
        # rows. At offset h only the h preceding rows can contribute.
        if count == 1:
            before = 0
            for i in range(k - s + 1, min(k, D + 1)):
                before += F[i] * sum(gamma[h] * G[i + h] for h in range(k - i, s))
        else:
            pairs = sum(h * v for h, v in enumerate(gamma))
            before = pairs * max(F[k - s + 1:j - 1]) * max(G[k:j + s - 2])
        if u and before > budget:
            return False
        if k > D:
            continue

        f = max(F[k:j])
        extra = sum(gamma[h] * max(G[k + h:j + h]) for h in range(1, s))
        following = {}
        for mass, payoff in current + [(0, before)]:
            # After the first selection, a skipped row sees at least
            # 'mass' in earlier columns, or u if the first is in this group.
            skip = max(0, extra - c * (mass or u))
            payoff += count * f * skip
            if mass:
                following[mass] = max(payoff, following.get(mass, 0))
            if u == 0:
                continue
            # Replace skipped rows by selected ones. Each selection adds u
            # to the mass. After the first one, all later increments decrease.
            for _ in range(count):
                increment = gamma[0] * u + extra - c * mass - skip
                if mass and increment <= 0:
                    break
                payoff += f * increment
                mass += u
                following[mass] = max(payoff, following.get(mass, 0))
        current = frontier(following)
        if current and current[-1][1] > budget:
            return False
    return True


def weight_bound(n, r, left, cap, lam, limit):
    """Try the rectangle inequality of Section 3 with exact prefix weights."""
    d = len(r)
    if 0 not in r or d > BITS - 2:
        return False
    a = r.index(0)
    if d == a + 1 and uniform(n, a, cap, lam, limit):
        return True
    x = [0] + [(v * Q) >> i for i, v in enumerate(left, 1)]
    y = [0] + [(v * Q) >> i for i, v in enumerate(r, 1)]
    w = [Q]
    for i in range(1, d + 1):
        z = max(sum(v[j] * w[i - j] for j in range(1, i + 1)) for v in (x, y))
        if z % Q or z // Q > w[-1]:
            raise ArithmeticError("Invalid prefix weight")
        w.append(z // Q)

    # The two caps are from P_a and the induction hypothesis, respectively.
    tail = [min(Q >> (a + 2), v) for v in cap[d + 1:n]]
    F = x + tail
    G = [0] + (y + tail)[:0:-1]
    # Deleting a last occupied position n-i would improve the objective.
    G[1] = 0
    total = 0
    for i in range(2, (n + 1) // 2):
        if total + 2 * F[i] >= Q // 4:
            break
        total += F[i]
        G[i] = 0

    for s in range(min(d, n // 2 - 1), a, -1):
        if w[s] == w[s - 1]:
            continue
        c = w[s]
        gamma = [v - c for v in w[:s]]
        for H in range(s + 1, min(s + 3, n // 2) + 1):
            budget = limit - c * lam[n - H + 1] * Q
            if budget >= 0 and relaxed_box(F, G.copy(), gamma, c, H, budget):
                return True
        H = s + 1
        budget = limit - c * lam[n - s] * Q
        if s <= 6 and budget >= 0 and exact_box(F, G, gamma, c, H, budget):
            return True
    return False


def verify(n, size, cap, lam):
    """Return all oriented maximising prefixes, with later zeroes implicit."""
    if n <= 3:  # No effective split: r_1 = l_1 = 1 and l_2 + r_2 = 1.
        if size != 1:
            raise ArithmeticError(f"Incorrect base case at n={n}")
        return [(1,)]
    limit = ((size * Q - 1) >> n) * Q * Q
    ties = []

    def visit(r, left):
        # True also certifies every larger choice of the last right count.
        k = len(r) + 1
        m = n - k
        prefix = r
        while not prefix[-1]:
            prefix = prefix[:-1]
        get = series(prefix)
        gap = size + get(0, n)[n]
        if gap < 0:
            raise ArithmeticError(f"Better code at n={n} with prefix {r}")
        H = get(1, m + 1)
        least = min(H[2:m + 1], default=1)
        if least >= 0 and (gap > 0 or least > 0):
            if gap == 0:
                ties.append(prefix)
            # Extending the sign check one degree includes an increment
            # at the last fixed position as part of the unknown tail.
            return H[m + 1] > 0 or (gap > 0 and H[m + 1] == 0)

        # If a linear cost vanishes at a tie, split further to resolve it.
        if gap > 0:
            h = 0
            while H[m - h] < 0:
                h += 1
            if h and min(H[:m - h + 1]) >= 0 and higher_order(n, k, H, h, get, gap):
                return False
            if weight_bound(n, r, left, cap, lam, limit):
                return False

        available = sum(x * y for x, y in zip(left, reversed(r)))
        for j in range(available + 1):
            if visit(r + (j,), left + (available - j,)):
                break
        return False

    visit((1, 1), (1, 0))  # orient by r_2=1, suppress the final split
    if not ties:
        raise ArithmeticError(f"No oriented maximiser found at n={n}")
    return ties


def main():
    parser = argparse.ArgumentParser(description="Verify the binary maxima from 2 through N.")
    parser.add_argument("table", nargs="?", type=Path,
                        default=Path(__file__).with_name("s2_1_4095.csv"))
    parser.add_argument("--through", type=int, default=4095, metavar="N")
    args = parser.parse_args()
    if not 2 <= args.through <= 4095:
        parser.error("N must be between 2 and 4095")

    with args.table.open(newline="", encoding="utf-8-sig") as table:
        rows = {}
        for row in csv.DictReader(table):
            n = int(row["n"])
            if 2 <= n <= args.through:
                if n in rows:
                    parser.error(f"Duplicate length {n}")
                rows[n] = row["right_digits"], int(row["S_2_n"])

    cap, lam = [0, 0], [0, 0]
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["n", "right_digits", "right_blocks", "S_2_n", "oriented_maximisers"])
    for n in range(2, args.through + 1):
        if n not in rows:
            parser.error(f"Missing length {n}")
        digits, claimed = rows[n]
        blocks, size = candidate(n, digits)
        if size != claimed:
            raise ArithmeticError(f"The supplied digits have the wrong size at n={n}")
        ties = verify(n, size, cap, lam)
        witness = oriented_witness(n, digits)
        if witness not in ties:
            raise ArithmeticError(
                f"Missing maximiser at n={n}: {digits} gives {witness}, ties={ties}"
            )
        # Only certified shorter lengths are used as induction hypotheses.
        cap.append(-((-size * Q) >> n))
        lam.append(-(-Q * (n - 1)**(n - 1) // n**n))
        if n > 2 and cap[n] > cap[n - 1]:
            raise ArithmeticError(f"Caps are not decreasing at n={n}")
        output.writerow([n, digits, " ".join(blocks), size, len(ties)])
        for r in ties:
            if max(r) > 1:
                print(f"Non-binary count in a tied prefix at n={n}: {r}", file=sys.stderr)
        if n % 500 == 0 or n == args.through:
            print(f"Verified all lengths from 2 through {n}.", file=sys.stderr)


def oriented_witness(n, digits):
    """Return the validated witness in the same form as a member of ties."""
    if n <= 3:
        return (1,)

    # The last split has no effect. Omitted right counts are zero.
    if digits.startswith("11"):
        return tuple(map(int, digits[:n - 2].rstrip("0")))

    # Here r_2 = 0, so interchange left and right. Compute l_i through
    # n-2 before trimming, since l_i can be positive even when r_i = 0.
    r = [0] + list(map(int, digits.ljust(n - 2, "0")))
    left = [0, 1]  # use indices starting at 1
    for i in range(2, n - 1):
        left.append(sum(left[i - j] * r[j] for j in range(1, i)) - r[i])
    while left[-1] == 0:
        left.pop()
    return tuple(left[1:])


if __name__ == "__main__":
    main()
