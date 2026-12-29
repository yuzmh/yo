# Cookbook

Complete kernels to copy and change. The blocks use the same first lines:

```python
import yothon as yo

dev = yo.device("cpu")
```

## Convolution

```python
@yo.jit
def conv2d(x, w):
    n, c_in, h, width = x.shape
    c_out, _, kh, kw = w.shape
    b, o, i, j = yo.axes(n, c_out, h - kh + 1, width - kw + 1)
    c, p, q = yo.axes(c_in, kh, kw)
    return yo.sum(x[b, c, i + p, j + q] * w[o, c, p, q], c, p, q)


y = conv2d(dev.ones((2, 3, 8, 8)), dev.ones((4, 3, 3, 3)))
assert y.shape == (2, 4, 6, 6) and y[0, 0, 0, 0].item() == 27.0
```

The names of the axes are the formula: `i + p` is the row of the image below the row `p` of the
filter. With a border of zeros, the result has the size of the image:

```python
@yo.jit
def conv2d_same(x, w):
    b, o, i, j = yo.axes(x.shape[0], w.shape[0], *x.shape[2:])
    c, p, q = yo.axes(*w.shape[1:])
    row, column = i + p - w.shape[2] // 2, j + q - w.shape[3] // 2
    return yo.sum(x.at(b, c, row, column, edge=0) * w[o, c, p, q], c, p, q)


y = conv2d_same(dev.ones((2, 3, 8, 8)), dev.ones((4, 3, 3, 3)))
assert y.shape == (2, 4, 8, 8) and y[0, 0, 0, 0].item() == 12.0
```

## Maximum pooling

```python
@yo.jit
def pool(x, size):
    n, c, h, w = x.shape
    b, k, i, j, p, q = yo.axes(n, c, h // size, w // size, size, size)
    return x[b, k, i * size + p, j * size + q].max(p, q)


y = pool(dev.arange(16, dtype="f32").reshape(1, 1, 4, 4), 2)
assert y.tolist() == [[[[5.0, 7.0], [13.0, 15.0]]]]
```

## Layer normalization

```python
@yo.jit
def layernorm(x, scale, shift, eps=1e-5):
    d = x - x.mean(-1, keepdims=True)
    return d * yo.rsqrt((d * d).mean(-1, keepdims=True) + eps) * scale + shift


y = layernorm(dev.array([[1.0, 3.0]]), dev.ones(2), dev.zeros(2))
assert abs(y[0, 1].item() - 1) < 1e-4
```

## Attention with a mask

```python
@yo.jit
def attention(q, k, v):
    score = q @ k.T / q.shape[-1] ** 0.5
    i, j = yo.axes(score)
    score = yo.bind(yo.where(j <= i, score[i, j], -float("inf")))
    e = yo.exp(score - score.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True) @ v


v = dev.arange(4, dtype="f32")[:, None]
assert attention(dev.zeros((4, 8)), dev.zeros((4, 8)), v).tolist() == [[0.0], [0.5], [1.0], [1.5]]
```

## A product of quantized matrices

```python
@yo.jit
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
@yo.jit
def hamming(a: yo.u1["n", 512], b: yo.u1["m", 512]):
    i, j, k = yo.axes(a.shape[0], b.shape[0], a.shape[1])
    return yo.sum(a[i, k] ^ b[j, k], k)


a, b = dev.zeros((3, 512), "u1"), dev.ones((2, 512), "u1")
assert hamming(a, b).tolist() == [[512, 512]] * 3
```

## Nearest centers

One step of k-means: each point goes to its nearest center, and centers move to the mean of their
points.

```python
@yo.jit
def kmeans(points, centers, group, sums, counts):
    n, d = points.shape
    i, k, j = yo.axes(n, centers.shape[0], d)
    delta = points[i, j] - centers[k, j]
    group[...] = yo.bind(yo.sum(delta * delta, j)).argmin(1)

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
@yo.jit
def heat(x, steps, rate: yo.f32):
    h, w = x.shape
    old = yo.var(x)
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
@yo.jit
def life(x):
    h, w = x.shape
    i, j, p, q = yo.axes(h, w, 3, 3)
    count = yo.sum(x.at(i + p - 1, j + q - 1, edge="wrap"), p, q)
    return (count == 3) | ((count == 4) & x[i, j])


x = dev.zeros((5, 5), "u1")
x[2, 1:4] = 1
y = life(x)
assert y[1:4, 2].tolist() == [True] * 3 and y.sum().item() == 3
```

`edge="wrap"` joins the opposite borders. The count includes the cell itself.

## The Mandelbrot set

```python
@yo.jit
def mandelbrot(count, most):
    h, w = count.shape
    i, j = yo.axes(count)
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
    places = yo.argsort(x, descending=True)[..., :k]
    return yo.take_along_axis(x, places), places


numbers, places = largest(dev.array([[1.0, 9.0, 5.0], [7.0, 2.0, 3.0]]), 2)
assert numbers.tolist() == [[9.0, 5.0], [7.0, 3.0]]
assert places.tolist() == [[1, 2], [0, 2]]
```

## A histogram of numbers

```python
@yo.jit
def histogram(x, low, high, bins):
    count = yo.var(bins, "i32")
    count[...] = 0
    i = yo.axis(x)
    place = yo.i32((x[i] - low) * (bins / (high - low)))
    count[place.clip(0, bins - 1)] += 1
    return count


y = histogram(dev.array([0.1, 0.2, 0.6, 0.9, 1.0]), 0.0, 1.0, 2)
assert y.tolist() == [2, 3]
```

`clip` puts the greatest number into the last bin, and keeps all positions inside of the array. For
whole numbers, `yo.bincount(x, bins)` does the same.

## A product of a sparse matrix and a vector

The elements that are not 0 stand in three arrays: the row, the column and the value of each.

```python
@yo.jit
def sparse(rows, columns, values, x, height):
    y = yo.var(height)
    y[...] = 0
    i = yo.axis(values)
    y[rows[i]] += values[i] * x[columns[i]]
    return y


rows, columns = dev.array([0, 0, 2]), dev.array([0, 2, 1])
y = sparse(rows, columns, dev.array([1.0, 2.0, 3.0]), dev.array([1.0, 10.0, 100.0]), 3)
assert y.tolist() == [201.0, 0.0, 30.0]
```

## Random numbers

`dev.random(shape, seed)` returns numbers from 0 to below 1. All others follow from them, such as
those of a normal distribution:

```python
def normal(dev, shape, seed):
    a, b = dev.random(shape, 2 * seed), dev.random(shape, 2 * seed + 1)
    return yo.sqrt(-2 * yo.log(1 - a)) * yo.cos(2 * 3.14159265 * b)


x = normal(dev, 10000, 42)
assert abs(x.mean().item()) < 0.05 and abs(x.std().item() - 1) < 0.05
```

The generator Philox computes each number from its position and the seed. So all threads make their
numbers at the same time, and the same seed always gives the same ones, on all devices.

## Conjugate gradients

This solves a system of linear equations, until the error is small enough:

```python
@yo.jit
def solve(a, b, x, most):
    x[...] = 0
    r, p = yo.var(b), yo.var(b)
    for _ in yo.loop(most):
        ap = a @ p
        old = (r * r).sum()
        rate = old / (p @ ap)
        x[...] = x + rate * p
        r[...] = r - rate * ap
        new = (r * r).sum()
        p[...] = r + new / old * p
        yo.until(new < 1e-10)


a = dev.array([[4.0, 1.0], [1.0, 3.0]])
x = dev.empty(2)
solve(a, dev.array([1.0, 2.0]), x, 100)
assert abs(x[0].item() - 1 / 11) < 1e-5 and abs(x[1].item() - 7 / 11) < 1e-5
```
