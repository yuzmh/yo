"""Multiplies matrices, with the size of the tiles found by measuring."""

import yothon as yo
import yothon.lang as yl


@yl.kernel
def matmul(
    a: yl.ptr(yl.f32),
    b: yl.ptr(yl.f32),
    c: yl.ptr(yl.f32),
    n: yl.scalar(yl.i32, min=1),
    B: yl.const,
):
    # Each group computes a tile of B rows and B columns.
    row = yl.range(B).reshape(B, 1)
    column = yl.range(B, axis=1)

    total = yl.broadcast_to(0.0, B, B)
    for k in yl.loop(n):
        total = yl.fma(a[row * n + k], b[k * n + column], total)

    c[row * n + column] = total


if __name__ == "__main__":
    n = 32
    dev = yo.device("ref")
    a = dev.array([[float(i == j) * 2 for j in range(n)] for i in range(n)])
    b = dev.array([[float(i + j) for j in range(n)] for i in range(n)])
    c = dev.empty((n, n))

    best = yo.tune(matmul, lambda B: (n // B, n // B), (a, b, c, n), B=[4, 8, 16])
    print(best)

    B = best.constants["B"]
    matmul[n // B, n // B](a, b, c, n, B=B)
    print(c[1].tolist()[:4])
