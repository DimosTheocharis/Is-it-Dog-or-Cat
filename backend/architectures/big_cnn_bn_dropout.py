import torch.nn as nn

def big_cnn_bn_dropout_model():
    return nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3, padding=1), # 64x128x128
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1), # 64x128x128
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2), # 64x64x64

        nn.Conv2d(64, 128, kernel_size=3, padding=1), # 128x64x64
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1), # 128x64x64
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2), # 128x32x32

        nn.Conv2d(128, 256, kernel_size=3, padding=1), # 256x32x32
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1), # 256x32x32
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(2), # 256x16x16

        nn.Conv2d(256, 256, kernel_size=3, padding=1), # 256x16x16
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1), # 256x16x16
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(2), # 256x8x8

        nn.Conv2d(256, 256, kernel_size=3, padding=1), # 256x8x8
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1), # 256x8x8
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(2), # 256x4x4

        nn.Flatten(), # 4096
        nn.Dropout(0.3),
        nn.Linear(4096, 256),
        nn.ReLU(),
        nn.Linear(256, 2)
    )
