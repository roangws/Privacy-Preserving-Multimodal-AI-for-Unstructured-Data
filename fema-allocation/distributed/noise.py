"""Gaussian noise for a complete ten-client graph in a local simulation."""
import math
import numpy as np

CLIENTS = 10
CAP = .25
RHO = .12
SCALE = 2*CAP / math.sqrt(2*RHO)
LOCAL = SCALE / math.sqrt(8)
PAIR = SCALE * math.sqrt(7/16)


def generate(width, gaussian):
    # This local simulator knows all draws. The observer gets perturbed messages only.
    independent = gaussian((CLIENTS, width)) * LOCAL
    result = independent.clone()
    for i in range(CLIENTS):
        for j in range(i):
            shared = gaussian((width,)) * PAIR
            result[i].add_(shared)
            result[j].sub_(shared)
    if (result.sum(0) - independent.sum(0)).abs().max().item() > 1e-11:
        raise ValueError('cancellation')
    return result


def covariance_check():
    edges = []
    for i in range(CLIENTS):
        for j in range(i):
            x = np.zeros(CLIENTS)
            x[i], x[j] = 1., -1.
            edges.append(x)
    a = np.stack(edges)
    cov = LOCAL**2*np.eye(CLIENTS)+PAIR**2*(a.T@a)
    loss = .5*(2*CAP)**2*np.diag(np.linalg.inv(cov))
    if np.max(np.abs(loss-RHO))>1e-12 or abs(cov.sum()-CLIENTS*LOCAL**2)>1e-12:
        raise ValueError('accounting')
    return cov
