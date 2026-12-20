#!/usr/bin/env python3
"""Search for S(q,n) using 'A uniform logarithmic support bound for
maximum non-overlapping codes', Theorem 1 and Corollary 5.

Example: python3 uniform_search.py 3 4096
Python 3.9+ with no third-party dependencies. Only integer arithmetic.
This is a search using the proved bounds, not an independent verifier.
"""

import argparse
import sys


def _parity_product(a, b, parity):
    """Coefficients of a(z)b(z) at indices parity, parity+2, ..."""
    out = [0] * ((len(a) + len(b) - parity) // 2)
    for i, x in enumerate(a):
        if x:
            for j in range((parity - i) % 2, len(b), 2):
                out[(i+j)//2] += x * b[j]
    return out


def cardinality(q, n, digits):
    """Extract [z^n](qz-1)/(1-sum r_i z^i), for valid right digits."""
    if len(digits) == 1:
        return (q-digits[0]) * digits[0]**(n-1)
    numerator = [-1, q]
    denominator = [1] + [-x for x in digits]
    while n:
        # Higher degrees cannot affect the coefficient still sought.
        numerator = numerator[:n+1]
        denominator = denominator[:n+1]
        # Multiply top and bottom by D(-z). The new denominator is even.
        # Keep the required parity upstairs and replace z^2 by z.
        reflected = [a if i % 2 == 0 else -a for i, a in enumerate(denominator)]
        numerator = _parity_product(numerator, reflected, n % 2)
        denominator = _parity_product(denominator, reflected, 0)
        n //= 2
    return numerator[0]   # denominator still has constant coefficient 1


def _window(q, n):
    """Return t, smallest M and largest M in equation (13)."""
    t, power = 1, q
    while power < n*n:
        power *= q
        t += 1
    scale = 100 * n * (q-1)
    lower = power - (111 * q * power) // scale
    upper = power - (90 * q * power + scale - 1) // scale
    return t, lower, upper


def _digits(q, index, t):
    counts = [0] * t
    for i in range(t-1, -1, -1):
        index, counts[i] = divmod(index, q)
    while counts and counts[-1] == 0:
        counts.pop()
    return counts


def maximum(q, n):
    """Return (maximum size, one list of right counts, evaluation count)."""
    if not isinstance(q, int) or not isinstance(n, int) or q < 2 or n < 4096:
        raise ValueError("The proof requires integers q >= 2 and n >= 4096.")
    return _search(q, n)


def _search(q, n):
    if q >= n*n:
        left, rem = divmod(q*(n-1), n)
        choices = [left, left+1] if rem else [left]
        size, digits = max((cardinality(q, n, [r]), [r]) for r in choices)
        return size, digits, len(choices)

    t, lower, upper = _window(q, n)
    evaluations = 0
    best = -1
    for prefix in range(lower//q, upper//q + 1):
        lo = max(lower, q*prefix)
        hi = min(upper, q*prefix + q-1)
        cache = {}

        def score(index):
            if index not in cache:
                cache[index] = cardinality(q, n, _digits(q, index, t))
            return cache[index]

        # The differences score(i+1)-score(i) decrease within this prefix.
        while lo < hi:
            mid = (lo+hi)//2
            if score(mid) < score(mid+1):
                lo = mid+1
            else:
                hi = mid
        value = score(lo)
        if value > best:
            best, argmax = value, lo
        evaluations += len(cache)
    return best, _digits(q, argmax, t), evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q", type=int, help="alphabet size, at least 2")
    parser.add_argument("n", type=int, help="length, at least 4096")
    args = parser.parse_args()
    if args.q < 2 or args.n < 4096:
        parser.error("Expected q >= 2 and n >= 4096.")
    size, digits, evaluations = maximum(args.q, args.n)
    print("Right counts (trailing zeros omitted):", digits)
    print("Objective evaluations:", evaluations)
    # Permit long decimal output of the locally computed cardinality.
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    print("S(%d,%d) =" % (args.q, args.n), size)


if __name__ == "__main__":
    main()
