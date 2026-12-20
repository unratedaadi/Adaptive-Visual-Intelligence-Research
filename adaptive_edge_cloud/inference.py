"""Small trained centroid classifier for grayscale inspection features."""
import math
import random


def sample(rng):
    label = rng.randrange(2)
    mean = rng.gauss(0.65 if label else 0.25, 0.10)
    texture = rng.gauss(0.55 if label else 0.20, 0.13)
    return [mean, texture], label


def train(seed=42):
    rng = random.Random(seed)
    rows = [sample(rng) for _ in range(500)]
    return [[sum(x[j] for x, y in rows if y == c) / sum(y == c for _, y in rows)
             for j in range(2)] for c in range(2)]


def predict(features, centers):
    if len(features) != 2 or not all(math.isfinite(float(v)) for v in features):
        raise ValueError("expected two finite inspection features")
    distances = [sum((float(v) - c) ** 2 for v, c in zip(features, center))
                 for center in centers]
    return min(range(len(distances)), key=distances.__getitem__)
