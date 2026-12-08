"""Reproducible baseline training."""
import time, torch, torch.nn.functional as F
from .config import seed_everything
from .models import build_model, n_params

@torch.no_grad()
def accuracy(model, x, y, bs=4096):
    model.eval()
    return sum((model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item() for i in range(0, len(y), bs)) / len(y)

def train_model(cfg, splits, seed, device, log=print):
    seed_everything(seed)
    t = cfg["train"]
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    n = len(splits.train); steps = t["epochs"] * ((n + t["batch_size"] - 1) // t["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.time()
    for ep in range(t["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        for i in range(0, n, t["batch_size"]):
            idx = perm[i:i + t["batch_size"]]
            loss = F.cross_entropy(model(splits.train.x[idx]), splits.train.y[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        log(f"seed {seed} ep {ep+1}/{t['epochs']} loss {loss.item():.3f} val_acc {accuracy(model, splits.val.x, splits.val.y):.4f}")
    model.eval()
    metrics = {"val_acc": accuracy(model, splits.val.x, splits.val.y), "test_acc": accuracy(model, splits.test.x, splits.test.y),
               "n_params": n_params(model), "train_seconds": time.time() - t0}
    return model, metrics
