"""Stable softmax and mean cross-entropy with the exact logit gradient."""
import numpy as np


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def softmax_crossentropy_with_logits(logits, labels):
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    if logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError('logits must be a nonempty 2D array')
    if labels.shape != (len(logits),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('labels must be an integer vector with one label per sample')
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError('Label outside the logit class range')
    shifted = logits - logits.max(axis=1, keepdims=True)
    rows = np.arange(len(logits))
    loss = np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[rows, labels])
    grad = softmax(logits)
    grad[rows, labels] -= 1
    grad /= len(logits)
    return float(loss), grad
