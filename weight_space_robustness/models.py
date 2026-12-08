"""Compact CNN with named, inspectable modules. Input normalisation lives INSIDE the model so that all
attacks / epsilons act on the raw [0,1] pixel scale."""
import torch, torch.nn as nn

class SmallCNN(nn.Module):
    MEAN, STD = 0.2860, 0.3530
    def __init__(self, channels=(16, 32, 32), pool_out=3, n_classes=10):
        super().__init__()
        c1, c2, c3 = channels
        self.register_buffer("norm_mean", torch.tensor(self.MEAN))
        self.register_buffer("norm_std", torch.tensor(self.STD))
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1); self.act1 = nn.ReLU(); self.pool1 = nn.MaxPool2d(2)   # 28->14
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1); self.act2 = nn.ReLU(); self.pool2 = nn.MaxPool2d(2)  # 14->7
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1); self.act3 = nn.ReLU()
        self.pool3 = nn.AdaptiveAvgPool2d(pool_out)                                                        # 7->pool_out
        self.fc = nn.Linear(c3 * pool_out * pool_out, n_classes)

    def forward(self, x, return_acts=False):
        x = (x - self.norm_mean) / self.norm_std
        a1 = self.act1(self.conv1(x)); h = self.pool1(a1)
        a2 = self.act2(self.conv2(h)); h = self.pool2(a2)
        a3 = self.act3(self.conv3(h))
        out = self.fc(self.pool3(a3).flatten(1))
        return (out, {"conv1": a1, "conv2": a2, "conv3": a3}) if return_acts else out

def build_model(cfg):
    m = cfg["model"]
    return SmallCNN(tuple(m["channels"]), m["pool_out"])

def n_params(model): return sum(p.numel() for p in model.parameters())

def load_checkpoint(path, cfg, device):
    ck = torch.load(path, map_location=device)
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck
