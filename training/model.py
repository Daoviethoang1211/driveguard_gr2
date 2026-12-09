"""
Mô hình trạng thái người lái.

    ảnh mặt 160x160 ──Encoder (ResNet18 | MobileNetV3)──> đặc trưng D chiều, mỗi khung 1 vector
    trừ đặc trưng mốc của chính người đó (3 s đầu)
    cửa sổ T khung ──[trung bình | độ lệch chuẩn | thay đổi cuối-đầu]──> TemporalHead ──> K cụm

Số cụm K KHÔNG cố định: lúc tạo mô hình chưa có lớp phân loại. Sau khi gom cụm mới gọi
set_num_clusters(K); gọi lại ở mỗi vòng gom cụm để khởi tạo lớp mới (kiểu DeepCluster).

Encoder và head tách riêng để trên điện thoại mỗi khung chỉ qua encoder đúng một lần,
còn head chạy trên các đặc trưng đã lưu.
"""
import torch
import torch.nn as nn
from torchvision import models

import config as C

BACKBONES = ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large")


class Encoder(nn.Module):
    """Backbone pretrained ImageNet, bỏ lớp phân loại. [N,3,H,W] -> [N,D]"""

    def __init__(self, name="resnet18", pretrained=True):
        super().__init__()
        if name == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = nn.Sequential(*list(net.children())[:-2])
            self.dim = net.fc.in_features
        elif name == "mobilenet_v3_small":
            net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features, self.dim = net.features, 576
        elif name == "mobilenet_v3_large":
            net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
            self.features, self.dim = net.features, 960
        else:
            raise ValueError(f"backbone phải là một trong {BACKBONES}, nhận được {name!r}")
        self.name = name

    def forward(self, x):
        return self.features(x).mean((2, 3))


def temporal_pool(z):
    """[N,T,D] -> [N,3D]. Dùng std kiểu n để không NaN khi T=1; cộng eps để gradient hữu hạn."""
    mean = z.mean(1)
    std = ((z - mean.unsqueeze(1)).pow(2).mean(1) + 1e-6).sqrt()
    h = max(1, z.shape[1] // 2)
    delta = z[:, -h:].mean(1) - z[:, :h].mean(1)
    return torch.cat([mean, std, delta], 1)


class TemporalHead(nn.Module):
    """(đặc trưng cửa sổ, đặc trưng mốc) -> logits K cụm."""

    def __init__(self, dim, embed_dim=128, dropout=0.3):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(3 * dim, embed_dim), nn.BatchNorm1d(embed_dim),
                                     nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.embed_dim = embed_dim
        self.classifier = None

    def set_num_clusters(self, k):
        if k < 2:
            raise ValueError("Cần ít nhất 2 cụm")
        ref = self.project[0].weight
        self.classifier = nn.Linear(self.embed_dim, k).to(ref.device, ref.dtype)
        nn.init.normal_(self.classifier.weight, 0, 0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, feats, base):
        if self.classifier is None:
            raise RuntimeError("Chưa có số cụm: gọi set_num_clusters(K) sau bước gom cụm")
        return self.classifier(self.project(temporal_pool(feats - base.unsqueeze(1))))


class DriverStateNet(nn.Module):
    def __init__(self, backbone="resnet18", num_clusters=None, embed_dim=128, dropout=0.3, pretrained=True):
        super().__init__()
        self.hparams = {"backbone": backbone, "embed_dim": embed_dim, "dropout": dropout}
        self.encoder = Encoder(backbone, pretrained)
        self.head = TemporalHead(self.encoder.dim, embed_dim, dropout)
        if num_clusters is not None:
            self.set_num_clusters(num_clusters)

    @property
    def num_clusters(self):
        return None if self.head.classifier is None else self.head.classifier.out_features

    def set_num_clusters(self, k):
        self.head.set_num_clusters(k)

    def freeze_encoder(self, frozen=True):
        for p in self.encoder.parameters():
            p.requires_grad = not frozen
        self._encoder_frozen = frozen
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "_encoder_frozen", False):
            self.encoder.eval()     # giữ nguyên thống kê BatchNorm khi đóng băng
        return self

    def encode(self, x):
        """[N,T,3,H,W] -> [N,T,D]"""
        n, t = x.shape[:2]
        return self.encoder(x.flatten(0, 1)).unflatten(0, (n, t))

    def window_features(self, window, base):
        """Đặc trưng dùng để GOM CỤM (không qua head, không cần K): [N,3D]."""
        n, t = window.shape[:2]
        z = self.encode(torch.cat([window, base], 1))
        return temporal_pool(z[:, :t] - z[:, t:].mean(1, keepdim=True))

    def forward(self, window, base):
        """window [N,T,3,H,W], base [N,B,3,H,W] -> logits [N,K]"""
        t = window.shape[1]
        z = self.encode(torch.cat([window, base], 1))
        return self.head(z[:, :t], z[:, t:].mean(1))


def save_checkpoint(model, path, **extra):
    torch.save({"hparams": model.hparams, "num_clusters": model.num_clusters,
                "state": model.state_dict(), "extra": extra}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = DriverStateNet(**ck["hparams"], num_clusters=ck["num_clusters"], pretrained=False).to(device)
    m.load_state_dict(ck["state"])
    return m.eval(), ck["extra"]


class _HeadProb(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, feats, base):
        return self.head(feats, base).softmax(1)


def export_onnx(model, out_dir, opset=17):
    """Xuất encoder.onnx (ảnh -> đặc trưng) và head.onnx (cửa sổ + mốc -> xác suất cụm)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    s, d = C.CROP_SIZE, model.encoder.dim
    enc, head = out_dir / "encoder.onnx", out_dir / "head.onnx"
    torch.onnx.export(model.encoder, torch.zeros(1, 3, s, s, device=dev), str(enc), opset_version=opset,
                      input_names=["image"], output_names=["feat"],
                      dynamic_axes={"image": {0: "n"}, "feat": {0: "n"}})
    torch.onnx.export(_HeadProb(model.head).eval(),
                      (torch.zeros(1, C.WINDOW, d, device=dev), torch.zeros(1, d, device=dev)),
                      str(head), opset_version=opset, input_names=["feats", "base"], output_names=["prob"],
                      dynamic_axes={"feats": {0: "n"}, "base": {0: "n"}, "prob": {0: "n"}})
    model.train(was_training)
    return enc, head
