"""
resnet_hpp_v2.py

Cac kien truc nang cao cho 64x64 gait silhouettes (OpenGait / GaitBase / GaitPart-inspired):
    - geihpp    : ResGaitBackbone + Horizontal Pyramid Pooling (16 dai, Max+Avg) + Part-FC + BNNeck
    - meanhpp   : Frame ResGaitBackbone + SetPooling (Max+Mean theo T) + HPP + Part-FC + BNNeck
    - bilstmhpp : Dual Spatial-Part (SetPooling + HPP) + Residual Bidirectional LSTM + BNNeck

Thiet ke giu tuong thich 100% voi train_v2.py va evaluate_openset_v2.py:
    - embed(x) -> (B, feat_dim) (sau BNNeck)
    - forward(x, return_embed=False) -> logits hoac (logits, emb)
    - .drop va .head giu nguyen ten thuoc tinh de ArcFace / Dropout nhat quan.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.models.cnn_model_attention import CBAMBlock
except ImportError:
    from cnn_model_attention import CBAMBlock


class BasicResBlock(nn.Module):
    """Residual block 3x3 voi tuy chon downsample stride=2."""

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResGaitBackbone(nn.Module):
    """
    Backbone ResNet nhe cho anh 64x64:
        - Giu nguyen do phan giai 64x64 o tang dau (khong mat bien chan o goc 0/180)
        - Chi downsample 2 lan (64 -> 32 -> 16) thanh feature map (B, 256, 16, 16)
        - Ket hop CBAM(128) truoc stage cuoi.
    """

    def __init__(self, in_c=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            BasicResBlock(32, 32, stride=1),        # 64x64
        )
        self.stage2 = BasicResBlock(32, 64, stride=2)   # 32x32
        self.stage3 = nn.Sequential(
            BasicResBlock(64, 128, stride=2),           # 16x16
            CBAMBlock(128, reduction=8),
        )
        self.stage4 = BasicResBlock(128, 256, stride=1) # 16x16

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.stage4(x)  # (B, 256, 16, 16)


class HPPPartHead(nn.Module):
    """
    Horizontal Pyramid Pooling (Max + Avg theo chieu ngang W tren 16 dai doc H=16)
    ket hop Part-Independent Linear Projection cho tung dai doc co the,
    giup dac trung chan/dau khong bi nhieu ao khoac o than giua tron vao.
    """

    def __init__(self, in_channels=256, num_parts=16, out_dim=1024):
        super().__init__()
        assert out_dim % num_parts == 0, f"out_dim ({out_dim}) phai chia het cho num_parts ({num_parts})"
        self.num_parts = num_parts
        self.part_dim = out_dim // num_parts
        # Separate FC per strip: (P, C_in, part_dim)
        self.part_fc = nn.Parameter(torch.empty(num_parts, in_channels, self.part_dim))
        nn.init.xavier_uniform_(self.part_fc)

    def forward(self, feat_2d):
        # feat_2d: (B, C, H, W) voi H=16 -> pool ve (B, C, P, 1)
        if feat_2d.size(2) != self.num_parts:
            f_max = F.adaptive_max_pool2d(feat_2d, (self.num_parts, 1)).squeeze(-1)
            f_avg = F.adaptive_avg_pool2d(feat_2d, (self.num_parts, 1)).squeeze(-1)
        else:
            f_max = feat_2d.max(dim=-1).values
            f_avg = feat_2d.mean(dim=-1)
        # (B, P, C)
        parts = (f_max + f_avg).transpose(1, 2)
        out = torch.einsum("bpc,pcd->bpd", parts, self.part_fc)
        return out.reshape(feat_2d.size(0), self.num_parts * self.part_dim)


class ResGEIHPP(nn.Module):
    """Cau hinh GEI + ResGaitBackbone + HPP(16) + BNNeck."""

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = ResGaitBackbone(in_c=1)
        self.hpp = HPPPartHead(256, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def embed(self, x):
        f = self.backbone(x)
        parts = self.hpp(f)
        return self.bn(parts)

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class ResSeqHPP(nn.Module):
    """
    Cau hinh chuoi frame nang cao:
        - temporal="mean": ResGaitBackbone -> Temporal SetPooling (Max_T + Mean_T) -> HPP(16) -> BNNeck
        - temporal="bilstm": Dual Spatial-Part (SetPooling + HPP) + Residual BiLSTM Temporal Kinetics -> BNNeck
    """

    def __init__(self, num_classes, temporal="mean", feat_dim=1024, dropout=0.2):
        super().__init__()
        assert temporal in ("mean", "bilstm")
        self.temporal = temporal
        self.backbone = ResGaitBackbone(in_c=1)

        if temporal == "mean":
            self.hpp = HPPPartHead(256, num_parts=16, out_dim=feat_dim)
        else:
            # Chia 75% cho Spatial Part-HPP (chia het cho 16) va 25% cho BiLSTM dong hoc thoi gian
            temp_dim = max(128, (feat_dim // 4 // 2) * 2)
            part_dim = feat_dim - temp_dim
            part_dim = (part_dim // 16) * 16
            temp_dim = feat_dim - part_dim
            self.hpp = HPPPartHead(256, num_parts=16, out_dim=part_dim)
            self.frame_proj = nn.Sequential(
                nn.Linear(256, temp_dim, bias=False),
                nn.BatchNorm1d(temp_dim),
                nn.ReLU(inplace=True),
            )
            self.bilstm = nn.LSTM(
                temp_dim, temp_dim // 2, num_layers=1,
                batch_first=True, bidirectional=True,
            )

        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def embed(self, x):
        # x: (B, T, 1, S, S)
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))              # (B*T, 256, 16, 16)
        _, C, H, W = f.shape
        f_seq = f.view(B, T, C, H, W)
        # SetPooling (GaitSet / GaitBase): ket hop Max + Mean theo truc thoi gian
        f_tp = 0.5 * f_seq.max(dim=1).values + 0.5 * f_seq.mean(dim=1)
        part_emb = self.hpp(f_tp)

        if self.temporal == "mean":
            return self.bn(part_emb)

        # Nhanh Residual BiLSTM dong hoc cho goc 0/180 va CL:
        # Frame descriptor dung (Max_HW + Avg_HW) de giu bien chuyen dong chan
        g_frame = 0.5 * f.amax(dim=(-2, -1)) + 0.5 * f.mean(dim=(-2, -1))  # (B*T, 256)
        g_proj = self.frame_proj(g_frame).view(B, T, -1)                    # (B, T, temp_dim)
        lstm_out, _ = self.bilstm(g_proj)
        t_seq = g_proj + lstm_out                                           # Residual skip
        temp_emb = 0.5 * t_seq.max(dim=1).values + 0.5 * t_seq.mean(dim=1)
        return self.bn(torch.cat([part_emb, temp_emb], dim=1))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits
