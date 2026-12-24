"""Counts primes with loops and conditions that depend on the data."""

import yothon as yo
import yothon.lang as yl


@yl.func
def is_prime(n):
    """`@yl.func` allows loops and conditions in functions that kernels call."""
    prime = n > 1
    d = yl.i32(2)
    while prime and d * d <= n:
        if n % d == 0:
            prime = False
        d += 1

    return prime


@yl.kernel
def count(total: yl.ptr(yl.i32), first: yl.i32):
    n = first + yl.group_id()
    if is_prime(n):
        yl.atomic_add(total, 0, 1)


if __name__ == "__main__":
    dev = yo.device("ref")
    total = dev.zeros(1, yl.i32)
    count[1000](total, 0)

    print(total.tolist())
    print(count.variants[0].yl)
