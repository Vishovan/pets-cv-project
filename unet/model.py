import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#этот класс вызывается в Unet 
#тут свертка+релу х2
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels = in_channels, out_channels = out_channels, kernel_size = 3, padding = 0)
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=0)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        return x
        
def center_crop(skip, target):
    _, _, h, w = skip.shape
    _, _, th, tw = target.shape
    dh = (h - th) // 2
    dw = (w - tw) // 2
    return skip[:, :, dh:dh + th, dw:dw + tw]
    
    
    
class UNet(nn.Module):
    #методы
    def __init__(self):
        super().__init__()
        #левая ветка U
        self.enc1 = DoubleConv(3, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        self.bottom = DoubleConv(512, 1024)
        #правая ветка U
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(1024, 512)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(128, 64)

        self.out = nn.Conv2d(64, 2, kernel_size=1)

        self.initialize_weights()

        
    #Kaiming Normal
    def initialize_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
                std = math.sqrt(2.0 / fan_in)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
    #слои, сам U алгос в прпвильном порядке прохождения
    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        e4 = self.enc4(p3)
        p4 = self.pool4(e4)

        b = self.bottom(p4)

        u1 = self.up1(b)
        e4_crop = center_crop(e4, u1)
        d1 = self.dec1(torch.cat([e4_crop, u1], dim=1))

        u2 = self.up2(d1)
        e3_crop = center_crop(e3, u2)
        d2 = self.dec2(torch.cat([e3_crop, u2], dim=1))

        u3 = self.up3(d2)
        e2_crop = center_crop(e2, u3)
        d3 = self.dec3(torch.cat([e2_crop, u3], dim=1))

        u4 = self.up4(d3)
        e1_crop = center_crop(e1, u4)
        d4 = self.dec4(torch.cat([e1_crop, u4], dim=1))

        return self.out(d4)


def count_parameters(model=None):
    model = model if model is not None else UNet()
    return sum(parameter.numel() for parameter in model.parameters())


BLOCK_META = {
    "enc1": ("2×Conv + ReLU", "3×3", "1", "0"),
    "pool1": ("MaxPool", "2×2", "2", "0"),
    "enc2": ("2×Conv + ReLU", "3×3", "1", "0"),
    "pool2": ("MaxPool", "2×2", "2", "0"),
    "enc3": ("2×Conv + ReLU", "3×3", "1", "0"),
    "pool3": ("MaxPool", "2×2", "2", "0"),
    "enc4": ("2×Conv + ReLU", "3×3", "1", "0"),
    "pool4": ("MaxPool", "2×2", "2", "0"),
    "bottom": ("2×Conv + ReLU", "3×3", "1", "0"),
    "up1": ("ConvTranspose", "2×2", "2", "0"),
    "dec1": ("crop + cat + 2×Conv", "3×3", "1", "0"),
    "up2": ("ConvTranspose", "2×2", "2", "0"),
    "dec2": ("crop + cat + 2×Conv", "3×3", "1", "0"),
    "up3": ("ConvTranspose", "2×2", "2", "0"),
    "dec3": ("crop + cat + 2×Conv", "3×3", "1", "0"),
    "up4": ("ConvTranspose", "2×2", "2", "0"),
    "dec4": ("crop + cat + 2×Conv", "3×3", "1", "0"),
    "out": ("Conv", "1×1", "1", "0"),
}


def architecture_rows(input_size=572):
    """Таблица блоков: ядро, шаг, паддинг, каналы, размер карты, число параметров."""
    model = UNet()
    model.eval()
    rows = []
    handles = []

    def register(name, module):
        op, kernel, stride, padding = BLOCK_META[name]

        def hook(_module, _inputs, output):
            params = sum(parameter.numel() for parameter in module.parameters())
            channels = int(output.shape[1])
            height = int(output.shape[2])
            width = int(output.shape[3])
            rows.append(
                {
                    "name": name,
                    "op": op,
                    "kernel": kernel,
                    "stride": stride,
                    "padding": padding,
                    "channels": channels,
                    "spatial": f"{height}×{width}",
                    "params": params,
                }
            )

        handles.append(module.register_forward_hook(hook))

    register("enc1", model.enc1)
    register("pool1", model.pool1)
    register("enc2", model.enc2)
    register("pool2", model.pool2)
    register("enc3", model.enc3)
    register("pool3", model.pool3)
    register("enc4", model.enc4)
    register("pool4", model.pool4)
    register("bottom", model.bottom)
    register("up1", model.up1)
    register("dec1", model.dec1)
    register("up2", model.up2)
    register("dec2", model.dec2)
    register("up3", model.up3)
    register("dec3", model.dec3)
    register("up4", model.up4)
    register("dec4", model.dec4)
    register("out", model.out)

    with torch.no_grad():
        model(torch.zeros(1, 3, input_size, input_size))
    for handle in handles:
        handle.remove()

    rows.insert(
        0,
        {
            "name": "input",
            "op": "RGB",
            "kernel": "—",
            "stride": "—",
            "padding": "—",
            "channels": 3,
            "spatial": f"{input_size}×{input_size}",
            "params": 0,
        },
    )
    return rows, count_parameters(model)


def architecture_markdown(input_size=572):
    rows, total = architecture_rows(input_size)
    lines = [
        "# Классический U-Net (Ronneberger et al., 2015)",
        "",
        "Полностью свёрточная сеть без полносвязных слоёв, без BatchNorm и без dropout.",
        "Сжимающий путь собирает контекст, расширяющий возвращает разрешение.",
        "Skip-связи: центральная обрезка карты энкодера и склейка по каналам.",
        "",
        f"- Вход: {input_size}×{input_size}×3",
        "- Выход: 388×388×2 (фон и питомец)",
        "- Рамка, которую сеть не предсказывает: 92 пикселя с каждой стороны",
        "- Свёрток: 23",
        f"- Обучаемых параметров: {total:,}".replace(",", " "),
        "- Инициализация: N(0, √(2/N)), N = in_channels × kH × kW, bias = 0",
        "",
        "| Блок | Операция | Ядро | Шаг | Паддинг | Каналы | Размер | Параметры |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['op']} | {row['kernel']} | {row['stride']} | "
            f"{row['padding']} | {row['channels']} | {row['spatial']} | {row['params']:,} |".replace(",", " ")
        )
    lines.extend(
        [
            "",
            "DoubleConv — две свёртки 3×3 без паддинга и ReLU после каждой.",
            "После каждого энкодерного блока, кроме дна, MaxPool 2×2 со шагом 2.",
            "На подъёме ConvTranspose 2×2 со шагом 2, затем crop skip, concat и DoubleConv.",
            "Последний слой — свёртка 1×1 из 64 каналов в 2 класса.",
        ]
    )
    return "\n".join(lines) + "\n", rows, total

