"""Load the saved checkpoint and inspect a validation example."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from train import ROOT, NeuralAstar, astar

out = ROOT / 'outputs'
data = np.load(out / 'val.npz')
ckpt = torch.load(out / 'model.pt', map_location='cpu', weights_only=False)
model = NeuralAstar(encoder_arch='CNN', encoder_depth=ckpt['encoder_depth'], Tmax=1.0)
model.load_state_dict(ckpt['model_state_dict']); model.eval()
maps, starts, goals, labels = (torch.from_numpy(data[k][:1]) for k in ('map','start','goal','path'))
with torch.no_grad(): result = model(maps, starts, goals)
grid = maps[0,0].numpy(); s = tuple(np.argwhere(starts[0,0].numpy())[0]); g = tuple(np.argwhere(goals[0,0].numpy())[0])
pred = result.paths[0,0].numpy().astype(bool)
valid_cells = np.logical_and(pred, grid > 0).astype(np.float32)
path, _ = astar(valid_cells, s, g) if valid_cells[s] and valid_cells[g] and not np.any(pred & (grid == 0)) else (None, 0)
expert, _ = astar(grid, s, g)
summary = {'example_neural_path_valid':path is not None, 'expert_steps':len(expert)-1,
           'neural_path_steps_if_valid':len(path)-1 if path else None,
           'neural_explored_cells':int(result.histories.sum().item())}
(out/'example.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, mask, title in [(axes[0], labels[0,0].numpy(), 'A* expert'), (axes[1], pred, 'Neural A* (smoke test)')]:
    ax.imshow(grid, cmap='gray', vmin=0, vmax=1)
    y, x = np.where(mask); ax.scatter(x, y, s=18, c='tab:blue', marker='s')
    ax.scatter(s[1], s[0], s=80, c='lime', marker='o', label='start')
    ax.scatter(g[1], g[0], s=100, c='red', marker='*', label='goal')
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
axes[1].legend(loc='upper left', bbox_to_anchor=(1, 1)); fig.tight_layout()
fig.savefig(out/'example.png', dpi=150, bbox_inches='tight'); plt.close(fig)
print(json.dumps(summary, indent=2))
