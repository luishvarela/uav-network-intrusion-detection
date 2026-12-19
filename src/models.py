"""Shared architectures and local SGD adapted from the original collaboration."""

import torch, torch.nn as nn
from contextlib import nullcontext

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LAYERS = [
    {"width": 96, "activation": "tanh", "dropout": 0.4},
    {"width": 192, "activation": "tanh", "dropout": 0.0},
    {"width": 96, "activation": "relu", "dropout": 0.0},
]
ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU}


class MLP(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        layers = []
        prev = input_dim
        for cfg in LAYERS:
            layers.append(nn.Linear(prev, cfg["width"]))
            layers.append(ACTIVATIONS[cfg["activation"]]())
            if cfg["dropout"] > 0:
                layers.append(nn.Dropout(cfg["dropout"]))
            prev = cfg["width"]
        head = 1 if n_classes == 2 else n_classes
        layers.append(nn.Linear(prev, head))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class RecurrentBase(nn.Module):
    cell = None

    def __init__(self, input_size, n_classes):
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        prev = input_size
        for cfg in LAYERS:
            kwargs = {"batch_first": True}
            if self.cell is nn.RNN:
                kwargs["nonlinearity"] = cfg["activation"]
            self.layers.append(self.cell(prev, cfg["width"], **kwargs))
            self.dropouts.append(
                nn.Dropout(cfg["dropout"]) if cfg["dropout"] > 0 else nn.Identity()
            )
            prev = cfg["width"]
        head = 1 if n_classes == 2 else n_classes
        self.head = nn.Linear(prev, head)

    def forward(self, x):
        n = len(self.layers)
        for i, (layer, drop) in enumerate(zip(self.layers, self.dropouts)):
            sequence, _ = layer(x)
            sequence = drop(sequence)
            if i < n - 1:
                x = sequence
            else:
                x = sequence[:, -1, :]
        return self.head(x)


class RNN(RecurrentBase):
    cell = nn.RNN


class GRU(RecurrentBase):
    cell = nn.GRU


class LSTM(RecurrentBase):
    cell = nn.LSTM


class CNN(nn.Module):
    def __init__(self, in_channels, n_classes):
        super().__init__()
        layers = []
        prev = in_channels
        for cfg in LAYERS:
            layers.append(nn.Conv1d(prev, cfg["width"], kernel_size=3, padding=1))
            layers.append(ACTIVATIONS[cfg["activation"]]())
            layers.append(nn.MaxPool1d(kernel_size=2, ceil_mode=True))
            if cfg["dropout"] > 0:
                layers.append(nn.Dropout(cfg["dropout"]))
            prev = cfg["width"]
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        head = 1 if n_classes == 2 else n_classes
        self.head = nn.Linear(prev, head)

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)


def build_mlp(input_dim, n_classes):
    return MLP(input_dim, n_classes)


def build_rnn(input_shape, n_classes):
    return RNN(input_shape[-1], n_classes)


def build_cnn(input_shape, n_classes):
    return CNN(input_shape[-1], n_classes)


def build_gru(input_shape, n_classes):
    return GRU(input_shape[-1], n_classes)


def build_lstm(input_shape, n_classes):
    return LSTM(input_shape[-1], n_classes)


BUILDERS = {
    "MLP": (build_mlp, False),
    "RNN": (build_rnn, True),
    "CNN": (build_cnn, True),
    "GRU": (build_gru, True),
    "LSTM": (build_lstm, True),
}


def build_model(name, n_features, n_classes, sequence_input):
    build_fn, _ = BUILDERS[name]
    if sequence_input:
        return build_fn((n_features, 1), n_classes)
    return build_fn(n_features, n_classes)


# Sequence positions are ordered columns within one record, never time steps.
def format_input(x, name, sequence_input):
    if sequence_input:
        x = x.unsqueeze(-1)  # (B, F) -> (B, F, 1)
        if name == "CNN":
            x = x.permute(0, 2, 1)  # (B, F, 1) -> (B, 1, F)
    return x


def forward(model, x, name, sequence_input):
    return model(format_input(x, name, sequence_input))


def loss_fn(head, y, binary):
    if binary:
        return nn.functional.binary_cross_entropy_with_logits(head.view(-1), y.float())
    return nn.functional.cross_entropy(head, y.long())


def _gradient_context(name):
    """Use native recurrent operators for evaluation gradients on CUDA."""
    if name in ("RNN", "GRU", "LSTM") and DEVICE.type == "cuda":
        return torch.backends.cudnn.flags(enabled=False)
    return nullcontext()


def _input_gradient(model, Xb, yb, name, sequence_input, binary):
    Xb = Xb.clone().detach().requires_grad_(True)
    head = forward(model, Xb, name, sequence_input)
    loss = loss_fn(head, yb, binary)
    (grad,) = torch.autograd.grad(loss, Xb)
    return grad


def fgsm(model, Xb, yb, name, sequence_input, binary, eps):
    if eps == 0.0:
        return Xb.clone()
    with _gradient_context(name):
        grad = _input_gradient(model, Xb, yb, name, sequence_input, binary)
    return (Xb + eps * grad.sign()).detach()


def pgd(model, Xb, yb, name, sequence_input, binary, eps, n_iter, alpha):
    if eps == 0.0:
        return Xb.clone()
    Xb_orig = Xb.clone().detach()
    Xb_adv = (Xb_orig + torch.empty_like(Xb_orig).uniform_(-eps, eps)).detach()
    with _gradient_context(name):
        for _ in range(n_iter):
            grad = _input_gradient(model, Xb_adv, yb, name, sequence_input, binary)
            Xb_adv = Xb_adv + alpha * grad.sign()
            Xb_adv = Xb_orig + torch.clamp(Xb_adv - Xb_orig, -eps, eps)
            Xb_adv = Xb_adv.detach()
    return Xb_adv


import numpy as np, warnings, time
from sklearn.model_selection import StratifiedKFold

CLIP_RNN = True
BATCH_SIZE = 256
TRAIN_STEPS = 5


def perturb(
    model, xb, yb, defense, eps, name, sequence_input, binary, n_iter=TRAIN_STEPS
):
    """Generate training examples with dropout disabled, then restore model mode."""
    was_training = model.training
    model.eval()
    if defense == "AT-PGD":
        alpha = 2.5 * eps / n_iter
        xp = pgd(model, xb, yb, name, sequence_input, binary, eps, n_iter, alpha)
    elif defense == "AT-FGSM":
        xp = fgsm(model, xb, yb, name, sequence_input, binary, eps)
    else:
        xp = xb
    model.train(was_training)
    return xp


LOCAL_EPOCHS = 5
FL_MU = 0.01  # FedProx
TRAIN_EPS = 0.05
ADV_WEIGHT = 0.5


def partition_clients(y, clients, seed):
    skf = StratifiedKFold(n_splits=clients, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [np.sort(idx) for _, idx in skf.split(np.zeros(len(y)), y)]


def train_client(
    model,
    X,
    y,
    method,
    defense,
    w_global,
    c_glob,
    c_cli,
    name,
    sequence_input,
    binary,
    lr,
):
    model.train()
    for layer in model.modules():
        if isinstance(layer, (nn.RNN, nn.GRU, nn.LSTM)):
            layer.flatten_parameters()
    params = list(model.parameters())
    optimizer = torch.optim.SGD(params, lr=lr)
    use_defense = defense in ("AT-PGD", "AT-FGSM")
    n, steps, attack_time = len(X), 0, 0.0

    for _ in range(LOCAL_EPOCHS):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            xb, yb = X[idx], y[idx]
            xa = None

            if use_defense:
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                xa = perturb(
                    model,
                    xb,
                    yb,
                    defense,
                    TRAIN_EPS,
                    name,
                    sequence_input,
                    binary,
                    n_iter=TRAIN_STEPS,
                )
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                attack_time += time.perf_counter() - t0

            optimizer.zero_grad()
            loss = loss_fn(forward(model, xb, name, sequence_input), yb, binary)
            if xa is not None:
                adv_loss = loss_fn(forward(model, xa, name, sequence_input), yb, binary)
                loss = (1 - ADV_WEIGHT) * loss + ADV_WEIGHT * adv_loss
            loss.backward()

            # Apply server corrections before clipping and the SGD update.
            if method == "FedProx":
                for p, g in zip(params, w_global):
                    p.grad.add_(p.data - g, alpha=FL_MU)
            elif method == "SCAFFOLD":
                for p, c, ci in zip(params, c_glob, c_cli):
                    p.grad.add_(c - ci)

            if name == "RNN" and CLIP_RNN:
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite RNN gradient")
            optimizer.step()
            steps += 1
    return steps, attack_time
