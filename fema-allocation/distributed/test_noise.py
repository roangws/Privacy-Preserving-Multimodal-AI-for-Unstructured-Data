"""Source-free checks for the distributed mechanism."""
import torch
import numpy as np
from noise import CLIENTS, RHO, CAP, SCALE, PAIR, LOCAL, generate, covariance_check


def test():
    torch.set_num_threads(1)
    n = 250000
    g = torch.Generator().manual_seed(11246)
    sample = generate(n, lambda shape: torch.randn(shape, generator=g, dtype=torch.float64)).numpy()
    cov = covariance_check()
    observed = np.cov(sample)
    error = np.max(np.abs(observed-cov))/SCALE**2
    ratio = sample.sum(0).std(ddof=1)/(SCALE*np.sqrt(CLIENTS))
    if error > .06 or abs(ratio - 8**(-.5))>.005:
        raise ValueError('synthetic covariance')
    print('Scaled covariance max error %.6f. Aggregate SD ratio %.6f.'%(error,ratio))
    for participants in (10,9,8,5,2,1):
        # Reveal and remove incident pair masks for excluded clients.
        block = LOCAL**2*np.eye(participants)+PAIR**2*(participants*np.eye(participants)-1)
        cost = .5*(2*CAP)**2*np.linalg.inv(block)[0,0]
        if (participants == CLIENTS and abs(cost-RHO)>1e-12) or (participants<CLIENTS and cost<=RHO):
            raise ValueError('observer check')
        print('Unexposed clients %d, rho %.8f'%(participants,cost))


if __name__=='__main__':
    test()
