import numpy as np

def segmentation_metrics(reference, prediction, classes=(1, 2), ignore=255):
    y = np.asarray(reference).ravel(); p = np.asarray(prediction).ravel()
    valid = (y != ignore) & (p != ignore)
    y, p = y[valid], p[valid]
    result = {}
    for c in classes:
        yt, yp = y == c, p == c
        tp = int(np.sum(yt & yp)); fp = int(np.sum(~yt & yp)); fn = int(np.sum(yt & ~yp))
        denom = tp + fp + fn
        result[str(c)] = {"iou": tp / denom if denom else float("nan"),
                          "dice": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else float("nan"),
                          "precision": tp/(tp+fp) if tp+fp else float("nan"),
                          "recall": tp/(tp+fn) if tp+fn else float("nan"),
                          "support": int(np.sum(yt))}
    return result

