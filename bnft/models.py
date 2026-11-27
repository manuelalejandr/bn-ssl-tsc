"""Backbones split into `encoder` (pre-trained by SSL) and a linear `head`.

The same encoder is used for SSL pre-training and for fine-tuning, so the
pre-trained weights and BN running statistics are transferred.
"""
import torch
import torch.nn as nn


def init_weights(m):
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def conv_bn_relu(cin, cout, k):
    return [nn.Conv1d(cin, cout, k, padding="same"), nn.BatchNorm1d(cout), nn.ReLU()]


class FCNEncoder(nn.Module):
    """Wang et al. (2017): 3 conv blocks + global average pooling."""
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(*conv_bn_relu(in_ch, 128, 8), *conv_bn_relu(128, 256, 5),
                                 *conv_bn_relu(256, 128, 3))
        self.out_dim = 128

    def forward(self, x):
        return self.net(x).mean(dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(*conv_bn_relu(cin, cout, 8), *conv_bn_relu(cout, cout, 5),
                                  nn.Conv1d(cout, cout, 3, padding="same"), nn.BatchNorm1d(cout))
        self.short = (nn.Sequential(nn.Conv1d(cin, cout, 1), nn.BatchNorm1d(cout))
                      if cin != cout else nn.Identity())
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.short(x))


class ResNetEncoder(nn.Module):
    """Wang et al. (2017) ResNet: 3 residual blocks (64-128-128)."""
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(ResBlock(in_ch, 64), ResBlock(64, 128), ResBlock(128, 128))
        self.out_dim = 128

    def forward(self, x):
        return self.net(x).mean(dim=-1)


class InceptionModule(nn.Module):
    def __init__(self, cin, nf=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, nf, 1, bias=False) if cin > 1 else nn.Identity()
        b = nf if cin > 1 else cin
        self.convs = nn.ModuleList([nn.Conv1d(b, nf, k, padding="same", bias=False) for k in (39, 19, 9)])
        self.pool_conv = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(cin, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(4 * nf)
        self.act = nn.ReLU()

    def forward(self, x):
        z = self.bottleneck(x)
        out = torch.cat([c(z) for c in self.convs] + [self.pool_conv(x)], dim=1)
        return self.act(self.bn(out))


class InceptionEncoder(nn.Module):
    """Ismail Fawaz et al. (2020): 6 modules, kernels {39,19,9}, residual every 3."""
    def __init__(self, in_ch, nf=32, depth=6):
        super().__init__()
        self.mods = nn.ModuleList()
        self.shorts = nn.ModuleList()
        cin, res_in = in_ch, in_ch
        for d in range(depth):
            self.mods.append(InceptionModule(cin, nf))
            cin = 4 * nf
            if d % 3 == 2:
                self.shorts.append(nn.Sequential(nn.Conv1d(res_in, cin, 1, bias=False), nn.BatchNorm1d(cin)))
                res_in = cin
        self.act = nn.ReLU()
        self.out_dim = 4 * nf

    def forward(self, x):
        res = x
        for d, m in enumerate(self.mods):
            x = m(x)
            if d % 3 == 2:
                x = self.act(x + self.shorts[d // 3](res))
                res = x
        return x.mean(dim=-1)


class LSTMFCNEncoder(nn.Module):
    """Karim et al. (2018): LSTM(128) branch + FCN branch, concatenated."""
    def __init__(self, in_ch):
        super().__init__()
        self.lstm = nn.LSTM(in_ch, 128, batch_first=True)
        self.drop = nn.Dropout(0.8)
        self.fcn = nn.Sequential(*conv_bn_relu(in_ch, 128, 8), *conv_bn_relu(128, 256, 5),
                                 *conv_bn_relu(256, 128, 3))
        self.out_dim = 256

    def forward(self, x):
        h, _ = self.lstm(x.transpose(1, 2))
        return torch.cat([self.drop(h[:, -1, :]), self.fcn(x).mean(dim=-1)], dim=1)


ENCODERS = {"FCN": FCNEncoder, "ResNet1D": ResNetEncoder,
            "InceptionTime": InceptionEncoder, "LSTMFCN": LSTMFCNEncoder}
ARCHITECTURES = list(ENCODERS)


def build_encoder(arch: str, in_ch: int) -> nn.Module:
    enc = ENCODERS[arch](in_ch)
    enc.apply(init_weights)
    return enc


class Classifier(nn.Module):
    def __init__(self, encoder: nn.Module, n_classes: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.out_dim, n_classes)
        init_weights(self.head)

    def forward(self, x):
        return self.head(self.encoder(x))
