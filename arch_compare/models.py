# =============================================================
# The three architecture families compared here.
#
#   resnet   LightX3ECG, the published model (same code as train_lightx3ecg.ipynb): one 1-D
#            SE-ResNet backbone per lead, depthwise-separable convolutions, lead-wise attention.
#   cnn      Plain 1-D CNN: Conv-BN-ReLU stacks with max-pool downsampling and NO skip
#            connections.
#   cnnlstm  CNN-LSTM hybrid: a convolutional front-end extracts morphology and downsamples,
#            a bidirectional LSTM models the sequence, mean+max pooling over time feeds the head.
#
# All three take (batch, T, 3) and return (batch, 5) logits, so the training loop,
# ONNX export and latency harness are shared.
# =============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- resnet: LightX3ECG ----------------
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv1d(in_c, in_c, k, stride, padding, groups=in_c, bias=False)
        self.pointwise = nn.Conv1d(in_c, out_c, 1, bias=False)
    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class SEBlock1D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.squeeze    = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(ch, max(ch // r, 4), bias=False), nn.ReLU(inplace=True),
            nn.Linear(max(ch // r, 4), ch, bias=False), nn.Sigmoid())
    def forward(self, x):
        b, c, _ = x.size()
        return x * self.excitation(self.squeeze(x).view(b, c)).view(b, c, 1)


class SEResNetBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1, kernel_size=7, block_dropout=0.0):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = DepthwiseSeparableConv1d(in_c, out_c, kernel_size, stride, pad)
        self.bn1   = nn.BatchNorm1d(out_c)
        self.conv2 = DepthwiseSeparableConv1d(out_c, out_c, kernel_size, 1, pad)
        self.bn2   = nn.BatchNorm1d(out_c)
        self.se    = SEBlock1D(out_c)
        self.dropout  = nn.Dropout(block_dropout) if block_dropout > 0 else nn.Identity()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm1d(out_c))
    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.se(self.bn2(self.conv2(x)))
        return F.relu(self.dropout(x) + residual)


class SEResNetBackbone(nn.Module):
    # `width` and `stem_kernel` exist only for the sweep. Their defaults (1.0 and 15) give
    # the published design: widths 32/64/128/256 and a 15-tap stem.
    def __init__(self, kernel_size=15, block_dropout=0.0, stem_stride=2, stem_pool=2,
                 width=1.0, stem_kernel=15):
        super().__init__()
        c0, c1, c2, c3 = (int(round(c * width)) for c in (32, 64, 128, 256))
        self.out_dim = c3
        self.init_conv = nn.Sequential(
            nn.Conv1d(1, c0, stem_kernel, stem_stride, stem_kernel // 2, bias=False),
            nn.BatchNorm1d(c0), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stem_pool, 1) if stem_pool > 1 else nn.Identity())
        self.layer1 = SEResNetBlock(c0, c1, 2, kernel_size, block_dropout)
        self.layer2 = SEResNetBlock(c1, c2, 2, kernel_size, block_dropout)
        self.layer3 = SEResNetBlock(c2, c3, 2, kernel_size, block_dropout)
        self.pool   = nn.AdaptiveAvgPool1d(1)
    def forward(self, x):
        x = self.init_conv(x)
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.pool(x).flatten(1)


class LeadWiseAttention(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(feature_dim, 64), nn.Tanh(), nn.Linear(64, 1))
    def forward(self, x):
        w = torch.softmax(self.attention(x), dim=1)
        return torch.sum(x * w, dim=1), w


class LightX3ECG(nn.Module):
    def __init__(self, num_classes=5, kernel_size=15, block_dropout=0.0,
                 classifier_dropout=0.5, stem_stride=2, stem_pool=2, width=1.0, stem_kernel=15):
        super().__init__()
        bb = lambda: SEResNetBackbone(kernel_size, block_dropout, stem_stride, stem_pool,
                                      width, stem_kernel)
        self.backbone_I, self.backbone_II, self.backbone_V1 = bb(), bb(), bb()
        f = self.backbone_I.out_dim
        self.lead_attention = LeadWiseAttention(f)
        self.classifier = nn.Sequential(nn.Dropout(classifier_dropout), nn.Linear(f, num_classes))
    def forward(self, x):
        x = x.transpose(1, 2)
        f = torch.stack([self.backbone_I(x[:, 0:1, :]),
                         self.backbone_II(x[:, 1:2, :]),
                         self.backbone_V1(x[:, 2:3, :])], dim=1)
        fused, _ = self.lead_attention(f)
        return self.classifier(fused)


# ---------------- cnn: plain 1-D CNN ----------------
def _widths(n, base, max_w):
    return [min(base * 2 ** i, max_w) for i in range(n)]


class PlainCNN1D(nn.Module):
    """stem Conv(3->base, 15, stride) -> n_blocks x [ (Conv-BN-ReLU) x convs_per_block,
    MaxPool(2), Dropout ] -> global avg+max pool -> Dropout -> Linear. All three leads
    enter as channels of one network (the standard multi-lead CNN)."""
    def __init__(self, num_classes=5, n_blocks=5, convs_per_block=2, base_width=32,
                 max_width=256, kernel_size=7, stem_stride=2, block_dropout=0.1,
                 classifier_dropout=0.5, in_leads=3, stem_kernel=15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, base_width, stem_kernel, stem_stride, stem_kernel // 2, bias=False),
            nn.BatchNorm1d(base_width), nn.ReLU(inplace=True))
        layers, c_in = [], base_width
        for c_out in _widths(n_blocks, base_width, max_width):
            for j in range(convs_per_block):
                layers += [nn.Conv1d(c_in, c_out, kernel_size, 1, kernel_size // 2, bias=False),
                           nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
                c_in = c_out
            layers += [nn.MaxPool1d(2, 2)]
            if block_dropout > 0:
                layers += [nn.Dropout(block_dropout)]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(classifier_dropout),
                                        nn.Linear(2 * c_in, num_classes))
    def forward(self, x):
        x = self.features(self.stem(x.transpose(1, 2)))
        x = torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)
        return self.classifier(x)


# ---------------- cnnlstm: CNN front-end + BiLSTM ----------------
def to_device(model, device):
    """model.to(device), except a CNNLSTM keeps its LSTM on the CPU when the device is
    DirectML. Use this instead of .to() wherever a model is trained or evaluated."""
    model = model.to(device)
    if isinstance(model, CNNLSTM) and torch.device(device).type == "privateuseone":
        model.lstm.to("cpu"); model.lstm_device = torch.device("cpu")
    return model


class CNNLSTM(nn.Module):
    """stem Conv(3->base, 15, stride) -> n_conv x [Conv-BN-ReLU, MaxPool(2), Dropout]
    -> BiLSTM(hidden, layers) over the downsampled sequence -> mean+max over time
    -> Dropout -> Linear."""
    def __init__(self, num_classes=5, n_conv=4, base_width=32, max_width=128,
                 kernel_size=7, stem_stride=2, lstm_hidden=64, lstm_layers=1,
                 block_dropout=0.1, classifier_dropout=0.5, in_leads=3, stem_kernel=15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, base_width, stem_kernel, stem_stride, stem_kernel // 2, bias=False),
            nn.BatchNorm1d(base_width), nn.ReLU(inplace=True))
        layers, c_in = [], base_width
        for c_out in _widths(n_conv, base_width, max_width):
            layers += [nn.Conv1d(c_in, c_out, kernel_size, 1, kernel_size // 2, bias=False),
                       nn.BatchNorm1d(c_out), nn.ReLU(inplace=True), nn.MaxPool1d(2, 2)]
            if block_dropout > 0:
                layers += [nn.Dropout(block_dropout)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.lstm = nn.LSTM(c_in, lstm_hidden, num_layers=lstm_layers, batch_first=True,
                            bidirectional=True,
                            dropout=block_dropout if lstm_layers > 1 else 0.0)
        self.classifier = nn.Sequential(nn.Dropout(classifier_dropout),
                                        nn.Linear(4 * lstm_hidden, num_classes))

    # Set by to_device(): the LSTM's parameters live on the CPU while the conv front-end
    # and head live on the GPU. torch-directml has no LSTM kernel, and an unrolled Python
    # LSTM measured 7 GB of VRAM at batch 32 on DirectML (3.2x slower); the fused CPU op
    # is exact, fast at these lengths, and autograd flows through the .to() copies.
    # Deployment-side numbers (ONNX export, latency) use the whole model on one device.
    lstm_device = None

    def forward(self, x):
        x = self.features(self.stem(x.transpose(1, 2)))       # (B, C, T')
        x = x.transpose(1, 2)
        if self.lstm_device is not None:
            dev = x.device
            h, _ = self.lstm(x.to(self.lstm_device))
            h = h.to(dev)
        else:
            h, _ = self.lstm(x)                                # (B, T', 2H)
        x = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        return self.classifier(x)


# ---------------- factory ----------------
ARCHS = ("resnet", "cnn", "cnnlstm")


def build(arch, p):
    if arch == "resnet":
        return LightX3ECG(5, p["kernel_size"], p["block_dropout"], p["classifier_dropout"],
                          p["stem_stride"], p.get("stem_pool", 2), p.get("width", 1.0),
                          p.get("stem_kernel", 15))
    if arch == "cnn":
        return PlainCNN1D(5, p["n_blocks"], p["convs_per_block"], p["base_width"],
                          p["max_width"], p["kernel_size"], p["stem_stride"],
                          p["block_dropout"], p["classifier_dropout"],
                          stem_kernel=p.get("stem_kernel", 15))
    if arch == "cnnlstm":
        return CNNLSTM(5, p["n_conv"], p["base_width"], p["max_width"], p["kernel_size"],
                       p["stem_stride"], p["lstm_hidden"], p["lstm_layers"],
                       p["block_dropout"], p["classifier_dropout"],
                       stem_kernel=p.get("stem_kernel", 15))
    raise ValueError(arch)


def count_macs(model, T=5000, C=3):
    """Multiply-accumulates for one (1, T, C) inference: Conv1d, Linear and LSTM.
    BN, ReLU, pooling and sigmoid are not counted."""
    macs = [0]
    def conv_hook(m, i, o):
        macs[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0]
    def lin_hook(m, i, o):
        macs[0] += o.numel() * m.in_features
    def lstm_hook(m, i, o):
        T_ = i[0].shape[1]
        dirs = 2 if m.bidirectional else 1
        for l in range(m.num_layers):
            inp = m.input_size if l == 0 else m.hidden_size * dirs
            macs[0] += T_ * dirs * 4 * m.hidden_size * (inp + m.hidden_size)
    hs = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d): hs.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear): hs.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, nn.LSTM): hs.append(mod.register_forward_hook(lstm_hook))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, T, C))
    model.train(was)
    for h in hs: h.remove()
    return int(macs[0])
