"""Sum of divisors (sigma) for up to 128 integers below 2^62.

Reads the single case file in the input directory (MAKEFUN_INPUT_DIR,
default /input) and writes one answer per line to the matching .out
file in the output directory (MAKEFUN_OUTPUT_DIR, default /output).

Method: trial division by the primes below 1000, a deterministic
Miller-Rabin test for 64-bit integers (the known seven-base set), a
perfect-square shortcut, and Pollard's rho with Brent's cycle search
and batched gcd for whatever is left. Results are memoised, so a
repeated input costs nothing the second time.
"""

import os
from math import gcd, isqrt


def _primes_below(limit):
    sieve = bytearray(b"\x01") * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i in range(limit) if sieve[i]]


_SMALL_PRIMES = _primes_below(1000)

# Deterministic for every n < 2^64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n):
    """Return a non-trivial factor of the composite n."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    c = 1
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        m = 128
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            # Backtrack one step at a time to isolate the factor.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
            if g == n:
                # This constant failed; try the next one.
                c += 1
                continue
        return g


def _factor_into(n, out):
    """Add the prime factorisation of n (no small factors) into out."""
    stack = [n]
    while stack:
        x = stack.pop()
        if x == 1:
            continue
        if is_prime(x):
            out[x] = out.get(x, 0) + 1
            continue
        root = isqrt(x)
        if root * root == x:
            # Factor the root once and double its exponents.
            sub = {}
            _factor_into(root, sub)
            for p, e in sub.items():
                out[p] = out.get(p, 0) + 2 * e
            continue
        d = _pollard_brent(x)
        stack.append(d)
        stack.append(x // d)


_cache = {}


def sigma(n):
    cached = _cache.get(n)
    if cached is not None:
        return cached
    if n < 4:
        # sigma(2) = 3 and sigma(3) = 4; skip the machinery.
        _cache[n] = n + 1
        return n + 1
    x = n
    factors = {}
    for p in _SMALL_PRIMES:
        if p * p > x:
            break
        if x % p == 0:
            e = 0
            while x % p == 0:
                x //= p
                e += 1
            factors[p] = e
            if x == 1:
                break
    if x > 1:
        _factor_into(x, factors)
    result = 1
    for p, e in factors.items():
        result *= (pow(p, e + 1) - 1) // (p - 1)
    _cache[n] = result
    return result


def solve_text(text):
    numbers = [int(tok) for tok in text.split()]
    if not numbers:
        return ""
    count = numbers[0]
    values = numbers[1 : 1 + count]
    return "".join(f"{sigma(v)}\n" for v in values)


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
            answer = solve_text(fh.read())
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(answer)


if __name__ == "__main__":
    main()
