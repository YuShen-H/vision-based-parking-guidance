"""Small, reproducible Neural A* parking-grid training run."""
from __future__ import annotations
import argparse
import csv
import heapq
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'neural-astar-upstream'))
from neural_astar.planner import NeuralAstar

MOVES = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]

def astar(grid, start, goal, transitions=None, heuristic=None):
    """Search the original grid or accept weighted directed links between its cells."""
    def grid_heuristic(p):
        return max(abs(p[0]-goal[0]), abs(p[1]-goal[1]))

    def grid_neighbors(p):
        return (((p[0] + dy, p[1] + dx), 1) for dy, dx in MOVES)

    h = heuristic if heuristic is not None else grid_heuristic
    neighbors = transitions.get if transitions is not None else grid_neighbors
    queue = [(h(start), 0, start)]
    dist, parent, expanded = {start: 0}, {start: None}, set()
    while queue:
        _, cost, node = heapq.heappop(queue)
        if node in expanded or cost != dist[node]:
            continue
        expanded.add(node)
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1], len(expanded)
        for nxt, weight in neighbors(node) or ():
            if not (0 <= nxt[0] < grid.shape[0] and 0 <= nxt[1] < grid.shape[1]) or not grid[nxt]:
                continue
            new = cost + weight
            if new < dist.get(nxt, float('inf')):
                dist[nxt], parent[nxt] = new, node
                heapq.heappush(queue, (new+h(nxt), new, nxt))
    return None, len(expanded)

def sample(rng, size):
    # Rows of parked cars, intersected by two broad aisles.
    grid = np.ones((size, size), dtype=np.float32)
    offset = int(rng.integers(0, 2))
    for x in range(3 + offset, size-2, 4):
        grid[2:size-2, x:x+2] = 0
    lane = int(rng.integers(size//2-1, size//2+1))
    grid[lane:lane+2, :] = 1
    # Choose a parking cell adjacent to an aisle, and free it.
    candidates = [(y, x) for y in (lane-1, lane+2) for x in range(2, size-2)
                  if 0 <= y < size and grid[y, x] == 0]
    goal = candidates[int(rng.integers(len(candidates)))]
    grid[goal] = 1
    start = (size-1, int(rng.integers(1, size-1)))
    for _ in range(size//3):
        y, x = int(rng.integers(1, size-1)), int(rng.integers(1, size-1))
        if (y, x) not in (start, goal):
            grid[y, x] = 0
    path, _ = astar(grid, start, goal)
    if path is None:
        return None
    s, g, p = (np.zeros_like(grid) for _ in range(3))
    s[start], g[goal] = 1, 1
    for node in path: p[node] = 1
    return grid, s, g, p

def dataset(seed, count, size):
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < count:
        item = sample(rng, size)
        if item is not None: rows.append(item)
    return tuple(torch.from_numpy(np.stack(items)[:, None]) for items in zip(*rows))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-count', type=int, default=100)
    p.add_argument('--val-count', type=int, default=20)
    p.add_argument('--size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    if args.size < 12 or min(args.train_count, args.val_count, args.epochs, args.batch_size) < 1:
        p.error('size must be >= 12 and counts must be positive')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device))
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
    out = ROOT / 'outputs'; out.mkdir(exist_ok=True)
    train = dataset(args.seed, args.train_count, args.size)
    val = dataset(args.seed + 100000, args.val_count, args.size)
    for name, data in [('train', train), ('val', val)]:
        np.savez_compressed(out / f'{name}.npz', **{k: v.numpy() for k, v in zip(('map','start','goal','path'), data)})
    model = NeuralAstar(encoder_arch='CNN', encoder_depth=2, Tmax=1.0).to(device)
    optim = torch.optim.RMSprop(model.parameters(), lr=0.0001)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*train), batch_size=args.batch_size, shuffle=True)
    history = []
    print(f'device={device} torch={torch.__version__} train={args.train_count} val={args.val_count}', flush=True)
    for epoch in range(args.epochs):
        model.train(); total = 0.0; start_time = time.time()
        for i, batch in enumerate(loader):
            maps, starts, goals, paths = (x.to(device) for x in batch)
            optim.zero_grad()
            output = model(maps, starts, goals)
            loss = F.l1_loss(output.histories, paths)
            if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
            loss.backward()
            if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in model.encoder.parameters()):
                raise RuntimeError('no finite nonzero encoder gradients')
            optim.step(); total += loss.item() * len(maps)
            if (i+1) % 5 == 0 or i+1 == len(loader): print(f'epoch={epoch+1} batch={i+1}/{len(loader)} loss={loss.item():.6f}', flush=True)
        train_loss = total / len(train[0])
        model.eval()
        with torch.no_grad():
            val_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*val), batch_size=args.batch_size)
            val_loss = sum(F.l1_loss(model(m.to(device),s.to(device),g.to(device)).histories, path.to(device), reduction='sum').item() for m,s,g,path in val_loader) / val[0].numel()
        history.append({'epoch':epoch+1,'train_loss':train_loss,'val_loss':val_loss,'seconds':round(time.time()-start_time, 2)})
        print(json.dumps(history[-1]), flush=True)
    torch.save({'model_state_dict':model.state_dict(), 'encoder_depth':2, 'args':vars(args), 'history':history}, out/'model.pt')
    with (out/'metrics.json').open('w', encoding='utf-8') as f: json.dump({'device':str(device), 'torch':torch.__version__, 'history':history}, f, indent=2)
    print(f'checkpoint={out / "model.pt"}', flush=True)

if __name__ == '__main__': main()
