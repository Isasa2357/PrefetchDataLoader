"""ResNet training models with a dataset-sized classifier."""
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.residual = self.make_residual(in_channels, out_channels, stride)
        self.shortcut = nn.Identity() if stride == 1 and in_channels == out_channels else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.residual(x) + self.shortcut(x))


class BasicBlock(_ResidualBlock):
    expansion = 1

    @staticmethod
    def make_residual(in_channels, out_channels, stride):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )


class Bottleneck(_ResidualBlock):
    expansion = 4

    @staticmethod
    def make_residual(in_channels, out_channels, stride):
        width = out_channels // Bottleneck.expansion
        return nn.Sequential(
            nn.Conv2d(in_channels, width, 1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )


RESNET_MODELS = {
    "resnet18": (BasicBlock, (2, 2, 2, 2)),
    "resnet34": (BasicBlock, (3, 4, 6, 3)),
    "resnet50": (Bottleneck, (3, 4, 6, 3)),
}


def make_model(num_classes: int = 10, model: str = "resnet34") -> nn.Module:
    try:
        block, counts = RESNET_MODELS[model]
    except KeyError as exc:
        raise ValueError(f"Unknown model: {model}") from exc
    layers = [nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
              nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1)]
    in_channels = 64
    for width, count in zip((64, 128, 256, 512), counts):
        out_channels = width * block.expansion
        for index in range(count):
            stride = 2 if width > 64 and index == 0 else 1
            layers.append(block(in_channels, out_channels, stride))
            in_channels = out_channels
    network = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_channels, num_classes))
    for layer in network.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
    return network
