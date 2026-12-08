# --- cell 1 ---
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _hash(keys):
    multiplier = 0x45d9f * 256 + 59
    mask = 2 ** 32 - 1
    keys = ((keys ^ (keys >> 16)) * multiplier) & mask
    keys = ((keys ^ (keys >> 16)) * multiplier) & mask
    return keys ^ (keys >> 16)


def _build_vgg16(widths):
    blocks = nn.ModuleList()
    channels = 3
    for width, depth in zip(widths, (2, 2, 3, 3, 3)):
        layers = []
        for _ in range(depth):
            layers.extend((
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            ))
            channels = width
        blocks.append(nn.Sequential(*layers))

    hidden = max(64, widths[-1])
    values = nn.ParameterList()
    biases = nn.ParameterList()
    hashes = []
    shapes = ((sum(widths), hidden), (hidden, hidden), (hidden, 10))
    for salt, (in_features, out_features) in enumerate(shapes, 1):
        size = in_features * out_features
        count = (size + 3) // 4
        keys = torch.arange(size).view(out_features, in_features)
        keys = keys + salt * 0x1389a3
        bucket = _hash(keys) % count
        sign = (1 - 2 * (_hash(keys ^ 0x51ac29) % 2)).float()
        hashes.append((bucket, sign))
        scale = 1.0 / math.sqrt(in_features)
        values.append(nn.Parameter(torch.empty(count).uniform_(-scale, scale)))
        biases.append(nn.Parameter(torch.zeros(out_features)))

    norms = nn.ModuleList((nn.LayerNorm(hidden), nn.LayerNorm(hidden)))
    net = nn.ModuleDict({"blocks": blocks, "banks": values, "biases": biases, "norms": norms})
    return net, hashes


def _vgg_logits(net, hashes, x):
    features = []
    for block in net["blocks"]:
        x = F.max_pool2d(block(x), 2)
        features.append(x.amax(dim=(2, 3)))
    x = torch.cat(features, dim=1)
    for layer, (bucket, sign) in enumerate(hashes):
        weight = net["banks"][layer][bucket] * sign
        x = F.linear(x, weight, net["biases"][layer])
        if layer < len(net["norms"]):
            x = F.relu(net["norms"][layer](x), inplace=True)
    return x


def _normalize(X, device, mean, scale):
    x = torch.from_numpy(np.ascontiguousarray(X)).to(device).float()
    return ((x - mean) * scale).to(torch.float16 if device.type == "cuda" else torch.float32)


def _augment(images, indices, axis, rng):
    device = images.device
    shift = torch.randint(0, 7, (len(indices), 2, 1), generator=rng, device=device)
    mirror = torch.rand((len(indices), 1), generator=rng, device=device) < 0.5
    cols = torch.where(mirror, 31 - axis, axis) + shift[:, 1]
    rows = axis + shift[:, 0]
    return images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]


def train(X_train, y_train, budget_seconds):
    start = time.perf_counter()
    gpu = torch.cuda.is_available()
    device = torch.device("cuda" if gpu else "cpu")
    batch = 128 if gpu else 32
    group_size = 4 if gpu else 1
    deadline = start + budget_seconds * 0.94
    if gpu:
        torch.backends.cudnn.benchmark = False

    labels = torch.from_numpy(np.ascontiguousarray(y_train)).to(device)
    stats = torch.from_numpy(np.ascontiguousarray(X_train[::8])).to(device).float()
    mean = stats.mean(dim=(0, 1, 2))
    scale = stats.std(dim=(0, 1, 2), unbiased=False).clamp_min(10).reciprocal()
    images = _normalize(X_train, device, mean, scale)
    if gpu:
        images = F.pad(images.permute(0, 3, 1, 2), (3, 3, 3, 3), mode="reflect")
        images = images.permute(0, 2, 3, 1).contiguous()
        axis = torch.arange(32, device=device)

    rng = torch.Generator(device=device).manual_seed(42)
    widths = (32, 64, 96, 128, 160) if gpu else (12, 16, 24, 32, 48)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        net, hashes = _build_vgg16(widths)
    net = net.to(device=device, memory_format=torch.channels_last)
    hashes = [(bucket.to(device), sign.to(device)) for bucket, sign in hashes]
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.015, fused=gpu)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=gpu)
    step_time = 0.02 if gpu else 0.05
    steps = 0
    while True:
        order = torch.randperm(len(labels), generator=rng, device=device)
        for group in order.split(batch * group_size):
            batches = group.split(batch)
            now = time.perf_counter()
            if now + step_time * (len(batches) + 1) >= deadline:
                return net.eval(), hashes, mean, scale, batch
            progress = (now - start) / max(budget_seconds, 0.001)
            decay = (1.0 + math.cos(math.pi * max(0.0, progress - 0.18) / 0.82)) / 2
            rate = (0.003 if gpu else 0.004) * (0.12 + 0.88 * decay)
            for indices in batches:
                warmup = min(1.0, (steps + 3) / (20 if gpu else 8))
                opt.param_groups[0]["lr"] = rate * warmup
                x = _augment(images, indices, axis, rng) if gpu else images[indices]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=gpu):
                    logits = _vgg_logits(net, hashes, x.permute(0, 3, 1, 2))
                    loss = F.cross_entropy(logits.float(), labels[indices], label_smoothing=0.03)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                steps += 1
            if gpu:
                torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - now) / len(batches)
            step_time = elapsed if steps == len(batches) else 0.85 * step_time + 0.15 * elapsed


def predict_proba(model, X):
    net, hashes, mean, scale, batch = model
    device = mean.device
    if len(X) == 0:
        return np.empty((0, 10), dtype=np.float32)
    images = _normalize(X, device, mean, scale)
    results = []
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda",
    ):
        for x in images.split(batch):
            logits = _vgg_logits(net, hashes, x.permute(0, 3, 1, 2))
            results.append(logits.float().softmax(dim=1))
    return torch.cat(results).cpu().numpy()