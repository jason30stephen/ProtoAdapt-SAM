import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50FewShotEncoder(nn.Module):
    """
    ResNet-50 feature encoder for few-shot support/query semantic matching.

    Input:
      x: [B, 3, H, W] in [0, 1]

    Output:
      feat: [B, out_ch, Hr, Wr] from layer4 + 1x1 projection
    """

    def __init__(
        self,
        out_ch: int = 256,
    ) -> None:
        super().__init__()

        weights = ResNet50_Weights.DEFAULT
        backbone = resnet50(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.proj = nn.Conv2d(2048, out_ch, kernel_size=1, bias=False)
        self.out_channels = int(out_ch)
        self.output_stride = 32

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("pixel_mean", mean, persistent=False)
        self.register_buffer("pixel_std", std, persistent=False)

        for module in [
            self.conv1,
            self.bn1,
            self.layer1,
            self.layer2,
            self.layer3,
            self.layer4,
        ]:
            for param in module.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor):
        x = (x - self.pixel_mean) / self.pixel_std  # [B, 3, H, W]

        x = self.conv1(x)   # [B, 64, H/2, W/2]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # [B, 64, H/4, W/4]

        x = self.layer1(x)  # [B, 256, H/4, W/4]
        x = self.layer2(x)  # [B, 512, H/8, W/8]
        layer3 = self.layer3(x)  # [B, 1024, H/16, W/16]
        layer4 = self.layer4(layer3)  # [B, 2048, H/32, W/32]
        feat4 = self.proj(layer4)    # [B, out_ch, H/32, W/32]
        return feat4
