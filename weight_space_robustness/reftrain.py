"""Gradient-based reference training (local only; never used to produce Astra edits). Same recipe as weight_space_robustness/run/clean_headroom.py."""
import torch, torch.nn.functional as F
from .config import seed_everything

def aug(x):
    flip = torch.rand(len(x), device=x.device) < 0.5; x = torch.where(flip[:, None, None, None], x.flip(3), x)
    p = F.pad(x, (2, 2, 2, 2)); dx, dy = torch.randint(0, 5, (2,)).tolist(); return p[:, :, dy:dy + 28, dx:dx + 28]

def fit(model, train, epochs, lr, wd, seed, augment, dev, params=None, bs=128):
    seed_everything(seed); params = params if params is not None else model.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd); n = len(train); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g).to(dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; xb = aug(train.x[idx]) if augment else train.x[idx]
            loss = F.cross_entropy(model(xb), train.y[idx]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    return model.eval()
