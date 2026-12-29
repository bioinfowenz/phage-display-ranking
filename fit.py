"""CPU refits for the primary AUROC decomposition and the full-model shortlists."""
import os
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prepare import TASKS, SEEDS, POOLS

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Linear(20*3, 32)
        self.c2 = nn.Linear(32*3, 32)
        self.out = nn.Sequential(nn.Dropout(.2), nn.Linear(32, 1))

    @staticmethod
    def conv(x, layer, mask):
        # Apply the same linear layer at each position to width-three windows.
        n, length, channels = x.shape
        padded = F.pad(x, (0, 0, 1, 1))
        windows = padded.as_strided((n, length, 3*channels),
                                    ((length+2)*channels, channels, 1))
        return F.relu(layer(windows))*mask

    def forward(self, x, mask):
        h = self.conv(x, self.c1, mask)
        h = self.conv(h, self.c2, mask)
        return self.out(h.amax(dim=1)).flatten()


def features(code):
    x = torch.tensor(code, dtype=torch.long)
    return F.one_hot(x, 21)[:, :, 1:].float().contiguous(), (x != 0).float().unsqueeze(2)


@lru_cache(maxsize=1)
def inputs(folder):
    with np.load(folder/'design.npz', allow_pickle=False) as z:
        return (features(z['a']), features(z['u']), torch.tensor(z['ay'], dtype=torch.float32),
                z['fold'], z['purge'], z['deletions'])


def fit(job):
    folder, arm, fold, k = job
    a, u, y, folds, purge, deleted = inputs(folder)
    seed = SEEDS[k]
    torch.manual_seed(seed)
    net = CNN()
    keep = np.ones(len(y), dtype=bool)
    if arm == 'Purge':
        keep = purge != fold
    if arm == 'Matched':
        keep = ~deleted[fold, k]
    train = torch.from_numpy(np.flatnonzero(keep))
    test = torch.from_numpy(np.flatnonzero(folds == fold) if fold >= 0 else np.arange(len(folds)))
    opt = torch.optim.Adam(net.parameters(), lr=.001, foreach=False)
    criterion = nn.BCEWithLogitsLoss()
    rng = torch.Generator().manual_seed(seed)
    for _ in range(8):
        net.train()
        order = torch.randperm(len(train), generator=rng)
        for b in train[order].split(128):
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(a[0][b], a[1][b]), y[b])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(u[0][b], u[1][b]) for b in test.split(512)]).sigmoid()
    dst = folder / f'{arm}_{fold}_{k}.npy'
    np.save(dst, pred.numpy(), allow_pickle=False)
    return str(dst)


def jobs(out):
    for task in TASKS:
        for pool in POOLS:
            dst = out / f'{task}_{pool}'
            for k in range(len(SEEDS)):
                yield dst, 'Full', -1, k
                if pool == 'original':
                    for f in range(5):
                        for arm in ('Matched', 'Purge'):
                            yield dst, arm, f, k


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('work'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    tasks = list(jobs(args.out))
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        for count, path in enumerate(exe.map(fit, tasks), 1):
            print(count, '/', len(tasks), path, flush=True)
