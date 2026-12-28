# Cookbook

Complete kernels to copy and change. The blocks use the same first lines:

```python
import yothon as yo

dev = yo.device("cpu")
```

## Convolution

```python
@yo.func
def conv2d(x, w):
    n, c_in, h, width = x.shape
    c_out, _, kh, kw = w.shape
    b, o, i, j = yo.axes(n, c_out, h - kh + 1, width - kw + 1)
    c, p, q = yo.axes(c_in, kh, kw)
    return yo.bind(yo.sum(x[b, c, i + p, j + q] * w[o, c, p, q], c, p, q), b, o, i, j)


y = conv2d(dev.ones((2, 3, 8, 8)), dev.ones((4, 3, 3, 3)))
assert y.shape == (2, 4, 6, 6) and y[0, 0, 0, 0].item() == 27.0
```

The names of the axes are the formula: `i + p` is the row of the image below the row `p` of the
filter.

## Maximum pooling

```python
@yo.func
def pool(x, size):
    n, c, h, w = x.shape
    b, k, i, j, p, q = yo.axes(n, c, h // size, w // size, size, size)
    return yo.bind(x[b, k, i * size + p, j * size + q].max(p, q), b, k, i, j)


y = pool(dev.arange(16, dtype="f32").reshape(1, 1, 4, 4), 2)
assert y.tolist() == [[[[5.0, 7.0], [13.0, 15.0]]]]
```

## Layer normalization

```python
@yo.func
def layernorm(x, scale, shift, eps=1e-5):
    d = x - x.mean(-1, keepdims=True)
    return d * yo.rsqrt((d * d).mean(-1, keepdims=True) + eps) * scale + shift


y = layernorm(dev.array([[1.0, 3.0]]), dev.ones(2), dev.zeros(2))
assert abs(y[0, 1].item() - 1) < 1e-4
```

## Attention with a mask

```python
@yo.func
def attention(q, k, v):
    n = q.shape[0]
    i, j = yo.axes(n, n)
    score = q @ k.T / q.shape[-1] ** 0.5
    score = yo.bind(yo.where(j <= i, score[i, j], -float("inf")), i, j)
    e = yo.exp(score - score.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True) @ v


v = dev.arange(4, dtype="f32")[:, None]
assert attention(dev.zeros((4, 8)), dev.zeros((4, 8)), v).tolist() == [[0.0], [0.5], [1.0], [1.5]]
```

## A product of quantized matrices

```python
@yo.kernel
def matmul_i8(a: yo.i8["n", "k"], b: yo.i8["k", "m"], y: yo.i32["n", "m"]):
    i, j, k = yo.axes(*y.shape, b.shape[0])
    y[i, j] = yo.sum(yo.i32(a[i, k]) * yo.i32(b[k, j]), k)


a, b = dev.full((8, 64), -3, "i8"), dev.full((64, 8), 5, "i8")
y = dev.empty((8, 8), "i32")
matmul_i8(a, b, y)
assert y[0, 0].item() == -960
```

## Distances of bits

The Hamming distance of all pairs of rows, with one bit for each element:

```python
@yo.func
def hamming(a: yo.u1["n", 512], b: yo.u1["m", 512]):
    i, j, k = yo.axes(a.shape[0], b.shape[0], a.shape[1])
    return yo.bind(yo.sum(yo.i32(a[i, k] ^ b[j, k]), k), i, j)


a, b = dev.zeros((3, 512), "u1"), dev.ones((2, 512), "u1")
assert hamming(a, b).tolist() == [[512, 512]] * 3
```

## Nearest centers

One step of k-means: each point goes to its nearest center, and centers move to the mean of their
points.

```python
@yo.kernel
def kmeans(points, centers, group, sums, counts):
    n, d = points.shape
    i, k, j = yo.axes(n, centers.shape[0], d)
    delta = points[i, j] - centers[k, j]
    distance = yo.bind(yo.sum(delta * delta, j), i, k)

    best = distance.min(1)
    group[...] = 0
    yo.update("max", group[i], yo.i32(k), where=distance[i, k] == best[i])

    sums[...] = 0
    counts[...] = 0
    sums[group[i], j] += points[i, j]
    counts[group[i]] += 1
    centers[k, j] = sums[k, j] / yo.max(yo.f32(counts[k]), 1.0)


points = dev.array([[0.0, 0.0], [0.0, 2.0], [9.0, 9.0], [9.0, 7.0]])
centers = dev.array([[1.0, 1.0], [8.0, 8.0]])
kmeans(points, centers, dev.empty(4, "i32"), dev.empty((2, 2)), dev.empty(2, "i32"))
assert centers.tolist() == [[0.0, 1.0], [9.0, 8.0]]
```

## Heat

A simulation with many steps on a grid, whose border keeps its values:

```python
@yo.kernel
def heat(x, steps, rate: yo.f32):
    h, w = x.shape
    old = yo.var(x.shape)
    i, j = yo.axes(h - 2, w - 2)
    for _ in yo.loop(steps):
        old[...] = x
        around = old[i, j + 1] + old[i + 2, j + 1] + old[i + 1, j] + old[i + 1, j + 2]
        x[i + 1, j + 1] = old[i + 1, j + 1] + rate * (around - 4 * old[i + 1, j + 1])


x = dev.zeros((16, 16))
x[0] = 1
heat(x, 2000, 0.2)
assert 0 < x[8, 8].item() < x[2, 8].item() < 1
```

## The game of life

```python
@yo.func
def life(x):
    h, w = x.shape
    i, j, p, q = yo.axes(h, w, 3, 3)
    count = yo.sum(yo.i32(x[(i + p + h - 1) % h, (j + q + w - 1) % w]), p, q)
    return yo.bind((count == 3) | ((count == 4) & (x[i, j] != 0)), i, j)


x = dev.zeros((5, 5), "u1")
x[2, 1:4] = 1
y = life(x)
assert y[1:4, 2].tolist() == [True] * 3 and y.sum().item() == 3
```

`%` joins the opposite borders. The count includes the cell itself.

## The Mandelbrot set

```python
@yo.kernel
def mandelbrot(count, most):
    h, w = count.shape
    i, j = yo.axes(h, w)
    re = yo.bind(yo.f32(j) * (3 / w) - 2, i, j)
    im = yo.bind(yo.f32(i) * (2 / h) - 1, i, j)
    a, b, old = yo.var((h, w)), yo.var((h, w)), yo.var((h, w))
    a[...], b[...], count[...] = 0, 0, 0
    for _ in yo.loop(most):
        inside = a * a + b * b <= 4
        count[...] = count + yo.i32(inside)
        old[...] = a
        a[...] = yo.where(inside, a * a - b * b + re, a)
        b[...] = yo.where(inside, 2 * old * b + im, b)


count = dev.empty((20, 30), "i32")
mandelbrot(count, 50)
assert count[10, 20].item() == 50 and count[0, 0].item() < 5
```

## The largest elements

```python
def largest(x, k):
    return yo.argsort(x, descending=True)[..., :k]


assert largest(dev.array([[1.0, 9.0, 5.0], [7.0, 2.0, 3.0]]), 2).tolist() == [[1, 2], [0, 2]]
```
