"""Small fake-positive CNN."""
from torch import nn
from .config import CONFIG


class SpeechCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = [1, *CONFIG['model']['channels']]
        for input_channels, output_channels in zip(channels, channels[1:]):
            layers += [nn.Conv2d(input_channels, output_channels, 3, padding=1),
                       nn.BatchNorm2d(output_channels), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels[-1], 1)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1)).squeeze(1)
