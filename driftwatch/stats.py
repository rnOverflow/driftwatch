import math
from functools import lru_cache


@lru_cache(maxsize=None)
def binomial_threshold(n: int, p0: float, alpha: float = 1e-4) -> int:
    """Smallest k with P(X >= k) < alpha for X ~ Binomial(n, p0).

    n + 1 when no count up to n is that unlikely: the test can then never alarm.
    The tail is exact up to float rounding: 1 minus the sum of the terms below k.
    """
    if p0 <= 0:
        return 1
    if p0 >= 1:
        return n + 1
    log_p, log_q = math.log(p0), math.log1p(-p0)
    below = 0.0  # P(X < k)
    for k in range(n + 1):
        if 1 - below < alpha:
            return k
        below += math.exp(math.log(math.comb(n, k)) + k * log_p + (n - k) * log_q)
    return n + 1
