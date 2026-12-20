import numpy as np
from sklearn.preprocessing import StandardScaler

class PrototypeSegmenter:
    """Pixel-feature prototype classifier; fit only on labelled support pixels."""
    def __init__(self, classes=(0, 1, 2), ignore=255):
        self.classes = tuple(classes); self.ignore = ignore
    def fit(self, features, labels):
        x = np.asarray(features).transpose(1, 2, 0).reshape(-1, features.shape[0])
        y = np.asarray(labels).reshape(-1)
        valid = (y != self.ignore) & np.all(np.isfinite(x), axis=1)
        self.scaler = StandardScaler().fit(x[valid]); z = self.scaler.transform(x[valid]); yy = y[valid]
        self.prototypes = {}
        for c in self.classes:
            if np.any(yy == c): self.prototypes[c] = z[yy == c].mean(axis=0)
        if len(self.prototypes) < 2: raise ValueError("Support labels must contain at least two classes")
        return self
    def predict(self, features):
        shape = features.shape[1:]
        x = np.asarray(features).transpose(1, 2, 0).reshape(-1, features.shape[0])
        z = self.scaler.transform(x)
        cs = list(self.prototypes)
        d = np.stack([((z-self.prototypes[c])**2).sum(axis=1) for c in cs], axis=1)
        order = np.argsort(d, axis=1)
        labels = np.asarray(cs)[order[:, 0]]
        confidence = 1 - d[np.arange(len(d)), order[:, 0]] / (d[np.arange(len(d)), order[:, 1]]+1e-8)
        return labels.reshape(shape), confidence.reshape(shape).astype("float32")

