"""Finds clusters of points with arrays alone: no kernel is written by hand."""

import sys

import yothon as yo
import yothon.lang as yl

dev = yo.device(sys.argv[1] if len(sys.argv) > 1 else "ref")

# Three clouds of points.
centers = dev.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
kind = dev.integers(3000, 0, 3, seed=1)
points = centers[kind] + dev.normal((3000, 2), seed=2)

guess = dev.array([[1.0, 1.0], [5.0, 1.0], [1.0, 5.0]])

for _ in range(10):
    # Each row is a point, and each column a cluster. All of this is one kernel.
    distance = ((points[:, None] - guess) ** 2).sum(axis=2)
    nearest = distance.argmin(axis=1)

    member = (nearest[:, None] == dev.arange(3)).astype(yl.f32)
    guess = (member.T @ points) / member.sum(axis=0)[:, None].maximum(1)

print("centers", sorted(tuple(round(v) for v in row) for row in guess.tolist()))
print(repr(guess))
