
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from torchvision.models import (
    mobilenet_v2,
    MobileNet_V2_Weights,
)

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
)


def load_model_config():
    path = PROJECT_ROOT / "configs/model.yaml"

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


class MobileNetV2Encoder(nn.Module):
    def __init__(self, pretrained=True, freeze=True):
        super().__init__()

        weights = (
            MobileNet_V2_Weights.DEFAULT
            if pretrained else None
        )

        backbone = mobilenet_v2(weights=weights)
        features = backbone.features

        self.stages = nn.ModuleList([
            features[0:2],
            features[2:4],
            features[4:7],
            features[7:14],
            features[14:18],
        ])

        self.frozen = freeze

        if self.frozen:
            self.requires_grad_(False)
            self.eval()

    def train(self, mode=True):
        super().train(False if self.frozen else mode)
        return self

    def forward(self, x):
        outputs = []

        for stage in self.stages:
            x = stage(x)
            outputs.append(x)

        return outputs


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class MobileNetV2UNet(nn.Module):
    def __init__(
        self,
        num_classes=5,
        pretrained=True,
        freeze_encoder=True,
        decoder_channels=(128, 64, 32, 16),
    ):
        super().__init__()

        c1, c2, c3, c4 = decoder_channels

        self.encoder = MobileNetV2Encoder(
            pretrained=pretrained,
            freeze=freeze_encoder,
        )

        self.decoder1 = DecoderBlock(320, 96, c1)
        self.decoder2 = DecoderBlock(c1, 32, c2)
        self.decoder3 = DecoderBlock(c2, 24, c3)
        self.decoder4 = DecoderBlock(c3, 16, c4)

        self.head = nn.Conv2d(
            c4, num_classes, kernel_size=1
        )

    def forward(self, x):
        input_size = x.shape[-2:]

        s1, s2, s3, s4, bottleneck = self.encoder(x)

        x = self.decoder1(bottleneck, s4)
        x = self.decoder2(x, s3)
        x = self.decoder3(x, s2)
        x = self.decoder4(x, s1)

        x = self.head(x)

        return F.interpolate(
            x,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )


def build_model(pretrained=None):
    config = load_model_config()
    dataset_config = load_config()

    encoder = config["encoder"]

    if pretrained is None:
        pretrained = encoder["pretrained"]

    return MobileNetV2UNet(
        num_classes=len(dataset_config["classes"]),
        pretrained=pretrained,
        freeze_encoder=encoder["freeze"],
        decoder_channels=config["decoder"]["channels"],
    )
