#!/usr/bin/env python3
"""Find and verify S(q,n) for 3 <= q <= 10, with a length limit of 4095.

Run with --help for examples. All proof decisions use integer arithmetic.
The optional numerical predictor only sets the first feasible lower bound.
The original notes cover q=3 and 4. For larger alphabets the same tests
apply, but their effectiveness and the digit properties must be checked.
If an induction bound or the dictionary representation fails, no complete
table is emitted. Use --through for a shorter run.
"""
import argparse
import csv
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def trim(r):
    """Suppress trailing zeroes."""
    while r and not r[-1]:
        r = r[:-1]
    return r


def predict(q, n):
    """Try short right digit strings using the positive pole of 1/(1-R).

    With B(z)=R(z/q), B(rho)=1 and M=rho*B'(rho), the pole suggests
    (rho-1)/(M*rho**n) for the normalised score. The sign of its derivative
    in the NEXT digit suggests whether to keep decreasing the current one.
    The upper-bound search is independent of this heuristic.
    """
    b = q - 1
    if n == 1:
        return ()
    if n == 2:
        return ((q+1) // 2,)
    if n <= 4:
        return (b,)
    t = 1
    while q**t < n*n:
        t += 1
    a = 1
    while q**(a+2) <= b*n:
        a += 1
    r = witness = (b,) * a
    best = -1.0
    for k in range(a+1, min(t+2, n-2)+1):
        for digit in range(b, -1, -1):
            v = r + (digit,)
            rho = 1 + 1/n
            for step in range(7):
                z = rho/q
                moment = second = value = 0.0
                for i, count in enumerate(v, 1):
                    y = z*count
                    value += y
                    moment += i*y
                    second += i*i*y
                    z *= rho/q
                if abs(value-1) < 8e-16 or step == 6:
                    break
                rho -= (value-1)*rho/moment
            score = (rho-1)/moment/rho**n
            if score > best:
                best, witness = score, v
            positive = (rho-1)*(n + second/moment - k - 1) > rho
            if positive or digit == 0:
                r = v
                break
        if not positive:
            break
    return trim(witness)


def validate(q, n, r):
    """Check integer feasibility, including orientation and the final split."""
    if n == 1:
        require(not r, "Use an empty count vector at n=1")
        return
    require(0 < len(r) <= max(1, n-2) and r[-1] > 0, f"Bad support at n={n}")
    require(q <= 2*r[0] < 2*q, f"Bad first count at n={n}")
    left = [q-r[0]]
    for i, v in enumerate(r[1:], 1):
        available = sum(x*y for x, y in zip(left, reversed(r[:i])))
        require(0 <= v <= available, f"Infeasible split at n={n}, i={i+1}")
        left.append(available-v)


def setup(alphabet, N, initial_caps=None, lambdas=None):
    """One alphabet per process. Q is the unit for the normalised bounds."""
    global q, b, Q, powers, cap, lam
    q = alphabet
    b = q-1
    Q = q**50
    series.cache_clear()
    powers = [1]
    for _ in range(max(52, N)):
        powers.append(q*powers[-1])
    if initial_caps is None:
        cap = [0, Q]
        lam = [0, Q]
        for n in range(2, N+1):
            lam.append(-(-Q*(n-1)**(n-1) // n**n))
    else:
        cap, lam = initial_caps, lambdas


@lru_cache(maxsize=40)
def series(r):
    """Return exact rows [z^j](1-qz)/(1-R)^(p+1) for a fixed prefix.

    Cache successive rows across nearby lengths. Row p is requested only
    after row p-1 has been extended far enough. All coefficients are signed.
    """
    terms = [(i, v) for i, v in enumerate(r, 1) if v]
    rows = []

    def coefficients(p, end):
        if p == len(rows):
            rows.append([1])
        row = rows[p]
        if end < len(row):
            return row
        previous = rows[p-1] if p else None
        for j in range(len(row), end+1):
            value = previous[j] if p else (-q if j == 1 else 0)
            for i, v in terms:
                if i > j:
                    break
                value += v*row[j-i]
            row.append(value)
        return row

    return coefficients


def floor_scaled(value, j):
    """Floor of Q*value/q**j, including when value is negative."""
    if q == 4:
        return (value << 100) >> (2*j)
    return value*Q // powers[j]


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
        ratio = (cost * Q**p) // product
        slope = min(slope, (ratio - base) // shift)
    # If j+1 was reached the line is nonpositive from that shift onwards.
    return p * slope  # coefficient of the mean shift mu


def higher_order(n, k, H, h, get, gap):
    """Tangent test for the weighted gain, using degrees through twelve."""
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
    for p in range(2, min(12, n // k) + 1):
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
    stop = max(start, D - 2*s - 5)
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


def unit_payoff(gamma, c):
    """Upper bound when all row and column caps are one."""
    reward = sum(gamma)
    if reward - gamma[0] > c:
        return None
    total = sum(i*v for i, v in enumerate(gamma))
    while reward > 0:
        total += reward
        reward -= c
    return total


def uniform(n, a, c, roof, limit):
    """First non-full split. Integrate the unit bound over row layers."""
    unit = unit_payoff([Q-c] + [Q*b//q-c]*a, c)
    if unit is None:
        return False
    # H-a >= 2d+1 where d=a+1. Hence all nonzero positive terms
    # have both indices in the region covered by the common roof.
    for delta in (0, 2, 6, 14, 30, 62):
        H = 3*a + 3 + delta
        if 2*H > n:
            break
        budget = limit - c*lam[n-H+1]*Q
        if budget < 0:
            break
        hi, previous, area = n-H, 0, 0
        while hi >= H-a:
            step = min(min(hi, n-hi-a)//8 + 1, n//24)
            lo = max(H-a, hi-step)
            v = min(roof, cap[lo])
            area += (v-previous)*min(roof, cap[n-hi-a])
            previous = v
            hi = lo-1
        if unit*area <= budget:
            return True
    return False


def layers(F, G, gamma, c, H, budget):
    """Layer calculation for general caps, including the forced zeroes."""
    unit = unit_payoff(gamma, c)
    if unit is None:
        return False
    s, D = len(gamma), len(F)-H
    previous = area = 0
    # A row layer ending at i can use columns H through i+s-1.
    # Enlarge both profiles monotonically before taking differences.
    maxima = [0]*H
    top = 0
    for v in G[H:D+s]:
        if v > top:
            top = v
        maxima.append(top)
    for i in range(D, H-s, -1):
        if F[i] > previous:
            area += (F[i]-previous)*maxima[i+s-1]
            previous = F[i]
    return area*unit <= budget


def weights(r, left):
    """q**i times the optimal weights w_i, using the unscaled counts."""
    w = [1]
    for i in range(1, len(r)+1):
        w.append(max(sum(v*w[i-j] for j, v in enumerate(seq[:i], 1))
                     for seq in (r, left)))
    return w


def weight_bound(n, r, left, limit):
    """Bound all maximising continuations with the rectangle inequality."""
    d = len(r)
    a = 0
    while a < d and r[a] == b:
        a += 1
    if a == d or d > 49:
        return None
    w = [v*(Q//powers[i]) for i, v in enumerate(weights(r, left))]
    top = min(d, n//2)
    if all(w[s]*lam[n-s+1]*Q > limit for s in range(a+1, top+1)):
        return None
    x = [0] + [v*(Q//powers[i]) for i, v in enumerate(left, 1)]
    y = [0] + [v*(Q//powers[i]) for i, v in enumerate(r, 1)]
    # P_a is a single monomial when a>0. Beyond 2d, every term
    # in P_d is multiplied by a weight at most w_1.
    roof = b*b*Q//powers[a+2] if a else Q
    roof2 = min(roof, -(-(Q-sum(x))*(Q-sum(y))*w[1] // (Q*Q)))
    if a+1 == d and uniform(n, a, w[d], roof2, limit):
        return 'uniform'
    tail = [min(roof if i <= 2*d else roof2, v)
            for i, v in enumerate(cap[d+1:n], d+1)]
    F = x + tail
    G = [0] + (y + tail)[:0:-1]
    G[1] = 0
    total = 0
    for i in range(2, (n+1)//2):
        if 2*y[1]*total + 2*F[i]*Q >= y[1]**2:
            break
        total += F[i]
        G[i] = 0

    windows = []
    for s in range(top, a, -1):
        c = w[s]
        if c == w[s-1]:
            continue
        gamma = [v-c for v in w[:s]]
        for H in range(s, min(s+6, n//2)+1):
            budget = limit - c*lam[n-H+1]*Q
            if budget < 0:
                break
            if H <= s+1 and s <= 6 and n <= 350:
                windows.append((gamma, c, H, budget))
            if relaxed_box(F, G.copy(), gamma, c, H, budget):
                return 'relaxed'
            if n <= 1500 and layers(F, G, gamma, c, H, budget):
                return 'layers'
    # A coarser grid reduces the number of distinct DP states. It only
    # increases column caps, and is optional. Try fine caps on small n.
    if windows:
        step = max(1, cap[n-1]//8)
        enlarged = [-(-v//step)*step for v in G]
        for columns in ([enlarged, G] if n <= 80 else [enlarged]):
            for gamma, c, H, budget in windows:
                if exact_box(F, columns, gamma, c, H, budget):
                    return 'exact'
    return None


def half_bound(n, r, left):
    """Exact best objective after floor((n-1)/2) splits."""
    d = len(r)
    w = weights(r, left)
    result = sum(x*y*w[n-i-j]
                 for i, x in enumerate(left, 1) for j, y in enumerate(r, 1)
                 if i+j >= n-d)
    if n == 2*d+1:
        return result
    k = d+1
    available = sum(x*y for x, y in zip(left, reversed(r)))
    A, B = [sum(v*w[k-j] for j, v in enumerate(seq, 1)) for seq in (left, r)]
    z = min(available, max(0, (available+A-B)//2))
    return result + z*A + (available-z)*B + z*(available-z)


def solve(n, witness):
    """Prove the optimum, starting at any validated feasible witness."""
    validate(q, n, witness)
    stats = Counter()
    if n == 1:
        return q, [()], stats
    if n <= 3:
        values = [(i**(n-1)*(q-i), (i,)) for i in range((q+1)//2, q)]
        best = max(v for v, r in values)
        return best, [r for v, r in values if v == best], stats

    best = -series(witness)(0, n)[n]
    limit = ((best*Q-1)//powers[n])*Q*Q
    ties = []

    def visit(r, left):
        # A true return value also covers larger choices for r_d.
        nonlocal best, limit, ties
        d = len(r)
        k = d+1
        m = n-k
        stats['nodes'] += 1
        stats['depth'] = max(stats['depth'], d)
        if d == (n-1)//2 and half_bound(n, r, left) < best:
            stats['half'] += 1
            return False
        # No strict bound can close a proper prefix of the initial
        # witness while it is still optimal. Splitting immediately is safe.
        if d >= len(witness) or r != witness[:d]:
            missing = powers[d] - sum(v*powers[d-i] for i, v in enumerate(r, 1))
            early = n > 40 and b*n*missing > 2*q*powers[d]
            if early:
                reason = weight_bound(n, r, left, limit)
                if reason:
                    stats[reason] += 1
                    return False
            prefix = trim(r)
            get = series(prefix)
            score = -get(0, n)[n]
            if score > best:
                best, ties = score, []
                limit = ((best*Q-1)//powers[n])*Q*Q
            gap = best-score
            H = get(1, m+1)
            least = min(H[2:m+1], default=1)
            # H[0]=1 and H[1]=2*r_1-q >= 0. We set r_(n-1)=0.
            if least >= 0 and (gap or least > 0):
                stats['linear'] += 1
                if gap == 0:
                    ties.append(prefix)
                return H[m+1] > 0 or (gap > 0 and H[m+1] == 0)
            if gap:
                h = 0
                while H[m-h] < 0:
                    h += 1
                if (h and min(H[:m-h+1]) >= 0
                        and higher_order(n, k, H, h, get, gap)):
                    stats['higher'] += 1
                    return False
                if not early:
                    reason = weight_bound(n, r, left, limit)
                    if reason:
                        stats[reason] += 1
                        return False
        require(k <= n-2, f"Unresolved leaf at n={n}")
        available = sum(x*y for x, y in zip(left, reversed(r)))
        for j in range(available+1):
            if visit(r+(j,), left+(available-j,)):
                break
        return False

    for i in range(b, (q-1)//2, -1):
        visit((i,), (q-i,))
    require(ties and len(ties) == len(set(ties)), f"Invalid tie list at n={n}")
    return best, ties, stats


def right_blocks(q, r):
    """One explicit prefix-free dictionary for the digit witnesses."""
    if not r:
        return ()
    require(max(r) < q and max(r) <= r[0], "Witness needs general block selection")
    used = [0]*q
    blocks = []
    for i, count in enumerate(r, 1):
        for a in range(1, count+1):
            j = used[a]
            blocks.append("0"*j + str(a)*(i-j))
            used[a] += 1
    return tuple(blocks)


def classical(q, N):
    """Best GL construction for every 1<=a<q and 1<=k<=n-2."""
    record = [(0, 0, 0)]*(N+1)
    for a in range(1, q):
        c = q-a
        for k in range(1, N-1):
            factor = c*a**k
            # v_m counts sequences of blocks from I^j J, 0<=j<k.
            v = [1, c]
            for m in range(1, N-k):
                if m >= 2:
                    value = q*v[-1]
                    if m >= k+1:
                        value -= factor*v[m-k-1]
                    v.append(value)
                n = m+k+1
                size = factor*v[m]
                if size > record[n][0]:
                    record[n] = (size, a, k)
            # Dropping the run constraint gives an upper bound at k+1
            # which decreases with increasing k at fixed n and a.
            if all(c*factor*a*powers[n-k-3] <= record[n][0]
                   for n in range(k+3, N+1)):
                break
    return record


def columns(q):
    return ["n", f"S_{q}_n", "right_digits", "right_blocks", "oriented_maximisers",
            "G_n", "best_GL_a", "best_GL_k", "S_minus_G"]


def csv_row(n, answer, gl):
    size, r, count, _ = answer
    blocks = right_blocks(q, r)
    digits = "".join(map(str, r))
    row = [n, size, digits, " ".join(blocks), count]
    if n < 3:
        row.extend([""]*4)
    else:
        g, a, k = gl
        require(0 < g <= size, f"Invalid comparison at n={n}")
        row.extend([g, a, k, size-g])
    return list(map(str, row))


def read_claims(path, q, N, prefix):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        require(next(reader, None) == columns(q), "Incorrect header or alphabet")
        for number, row in enumerate(reader, 1):
            if number > N and prefix:
                break
            require(number <= N and len(row) == len(columns(q)) and row[0] == str(number),
                    f"Expected a single ordered row for length {number}")
            require(all(x in "0123456789"[:q] for x in row[2]),
                    f"Invalid right digits at n={number}")
            r = tuple(map(int, row[2]))
            validate(q, number, r)
            rows[number] = row
    require(len(rows) == N, f"Missing length {len(rows)+1}")
    return rows


def run_one(n, claim):
    witness = predict(q, n) if claim is None else tuple(map(int, claim[2]))
    size, ties, stats = solve(n, witness)
    if claim is not None:
        require(witness in ties, f"Supplied witness is not optimal at n={n}")
        require(str(size) == claim[1], f"Wrong size at n={n}")
    chosen = witness if witness in ties else min(ties)
    validate(q, n, chosen)
    if n >= 2:
        require(-series(chosen)(0, n)[n] == size, f"Witness count failed at n={n}")
    return size, chosen, len(ties), stats


def batch(tasks):
    """Process consecutive lengths together to reuse exact series rows."""
    out = []
    for n, claim in tasks:
        result = run_one(n, claim)
        require(result[0]*Q <= cap[n]*powers[n],
                f"Proposed induction bound too small at q={q}, n={n}")
        out.append((n, result))
    return out


def run(alphabet, N, jobs, claims):
    start = time.monotonic()
    setup(alphabet, N)
    results = {}
    first = min(N, 350)
    for n in range(1, first+1):
        result = run_one(n, claims.get(n))
        results[n] = result
        if n >= 2:
            cap.append(-(-result[0]*Q // powers[n]))
            require(cap[n] <= cap[n-1], f"Non-monotone short caps at n={n}")
    if N > first:
        # These are proposed induction bounds, checked at each length.
        # The descending pass ensures the monotonicity used by uniform().
        for n in range(first+1, N+1):
            cap.append(min(lam[n], -(-37*b*Q // (100*q*(n-10)))))
        for i in range(N-1, 0, -1):
            cap[i] = max(cap[i], cap[i+1])
        series.cache_clear()
        print(f"q={q}  Verified 1 through {first}. Checking the remaining "
              f"{N-first} lengths with {jobs} worker(s).", file=sys.stderr, flush=True)
        # Longer chunks go first for load balancing. No result is accepted
        # until every shorter induction bound has also been verified.
        tasks = [[(n, claims.get(n)) for n in range(i, min(i+80, N+1))]
                 for i in range(first+1, N+1, 80)]
        tasks.reverse()

        def collect(groups):
            for j, group in enumerate(groups, 1):
                results.update(group)
                if j % 4 == 0 or j == len(tasks):
                    elapsed = time.monotonic()-start
                    print(f"q={q}  Checked {len(results)}/{N} lengths in "
                          f"{elapsed:.1f} s", file=sys.stderr, flush=True)
        if jobs == 1:
            collect(map(batch, tasks))
        else:
            with ProcessPoolExecutor(max_workers=jobs, initializer=setup,
                                     initargs=(q, N, cap, lam)) as pool:
                collect(pool.map(batch, tasks))
    gl = classical(q, N)
    rows = []
    stats = Counter()
    deepest = 0
    for n in range(1, N+1):
        answer = results[n]
        row = csv_row(n, answer, gl[n])
        if claims:
            for field, computed, supplied in zip(columns(q), row, claims[n]):
                require(computed == supplied, f"Incorrect {field} at n={n}")
        rows.append(row)
        deepest = max(deepest, answer[-1]['depth'])
        stats.update(answer[-1])
    elapsed = time.monotonic()-start
    print(f"q={q}  Certified all lengths 1 through {N} in {elapsed:.2f} s. "
          f"{stats['nodes']:,} nodes, maximum depth {deepest}.", file=sys.stderr)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Find optimal non-overlapping codes or certify an existing CSV.",
        epilog="Examples\n"
               "  python3 s3_to_10_verify.py 3 --through 50 --output demo.csv\n"
               "  python3 s3_to_10_verify.py 4 --check s4_1_4095.csv --jobs 4",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("q", type=int, choices=range(3, 11))
    parser.add_argument("--through", metavar="N", type=int,
                        help="certify 1 through N (default 4095)")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                        help="worker processes above length 350 (default up to 4)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, metavar="FILE",
                       help="write CSV to FILE (default is standard output)")
    group.add_argument("--check", type=Path, metavar="FILE",
                       help="check all supplied fields by redoing the proof")
    args = parser.parse_args()
    N = 4095 if args.through is None else args.through
    if not 1 <= N <= 4095 or args.jobs < 1:
        parser.error("Expected 1 <= N <= 4095 and at least one worker")
    try:
        claims = (read_claims(args.check, args.q, N, args.through is not None)
                  if args.check else {})
        rows = run(args.q, N, args.jobs, claims)
        if args.check:
            print(f"All {N} CSV rows match, including the optimal witnesses.",
                  file=sys.stderr)
        else:
            def emit(stream):
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(columns(args.q))
                writer.writerows(rows)
            if args.output:
                with args.output.open("w", newline="", encoding="utf-8") as out:
                    emit(out)
            else:
                emit(sys.stdout)
    except (ArithmeticError, ValueError, OSError, csv.Error) as error:
        parser.exit(1, f"Verification failed. {error}\n")


if __name__ == "__main__":
    main()
