"""
fast_gait_v2.py

Cac kien truc chuoi frame toi uu toc do cho GPU ROCm/CUDA (KHONG dung 1x1 Conv2d):
    - FastGaitCNN   : 4 tang Conv 3x3 thuần (1->32->64->128->128 residual) + CBAM(128) -> (N, 128, 16, 16)
    - fastset       : FastGaitCNN -> Temporal SetPooling (Max+Mean) -> HorizontalMaxAvgPool(16) -> Part-FC -> BNNeck
    - fastmt        : FastGaitCNN -> HorizontalMaxAvgPool(16) -> GaitPart Micro-Motion Capture (1D multi-scale Conv)
                      -> Temporal SetPooling -> Part-FC -> BNNeck
    - fastbilstm    : Dual Spatial-Part (SetPooling + Max+Avg HPP, 75%) + Residual BiLSTM (25%) -> BNNeck

Tat ca giu tuong thich 100% voi train_v2.py va evaluate_openset_v2.py (.embed, .forward, .drop, .head).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.models.cnn_model_attention import CBAMBlock
    from src.models.deepgait_p3d_v2 import (
        SeparatePartBNNeck,
        spatial_conv3d_bn_as_2d,
        temporal_conv3d_bn_as_2d,
    )
    from src.models.resnet_hpp_v2 import BasicResBlock
except ImportError:
    from cnn_model_attention import CBAMBlock
    from deepgait_p3d_v2 import (
        SeparatePartBNNeck,
        spatial_conv3d_bn_as_2d,
        temporal_conv3d_bn_as_2d,
    )
    from resnet_hpp_v2 import BasicResBlock


class HorizontalMaxAvgPool(nn.Module):
    """Horizontal Strip Pooling (Max + Avg theo chieu ngang W tren 16 dai doc), an toan tuyet doi tren BF16/FP16."""

    def __init__(self, num_parts=16):
        super().__init__()
        self.num_parts = num_parts

    def forward(self, feat_2d):
        if feat_2d.size(2) != self.num_parts:
            f_max = F.adaptive_max_pool2d(feat_2d, (self.num_parts, 1)).squeeze(-1)
            f_avg = F.adaptive_avg_pool2d(feat_2d, (self.num_parts, 1)).squeeze(-1)
        else:
            f_max = feat_2d.amax(dim=-1)
            f_avg = feat_2d.mean(dim=-1)
        return (0.5 * (f_max + f_avg)).transpose(1, 2)  # (B, P, C)


class FastGaitCNN(nn.Module):
    """
    Backbone Conv 3x3 thuan (zero 1x1 Conv2d -> an toan cho MIOpen ROCm & nhanh gap ~6x ResNet).
    Giu do phan giai cao 16x16 (16 dai doc co the) voi 128 kenh + CBAM(128) + residual 3x3.
    """

    def __init__(self, in_c=1):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_c, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # 32x32
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # 16x16
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            CBAMBlock(128, reduction=8),                    # 16x16
        )
        # Identity residual block 3x3 thuan (khong 1x1 shortcut)
        self.res_conv1 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.res_bn1 = nn.BatchNorm2d(128)
        self.res_conv2 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.res_bn2 = nn.BatchNorm2d(128)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        out = self.relu(self.res_bn1(self.res_conv1(x)))
        out = self.res_bn2(self.res_conv2(out))
        return self.relu(x + out)                           # (N, 128, 16, 16)


class PartProjector(nn.Module):
    """Part-independent linear projection cho tensor (B, P, C_in) -> (B, out_dim)."""

    def __init__(self, in_channels=128, num_parts=16, out_dim=1024):
        super().__init__()
        assert out_dim % num_parts == 0, f"out_dim ({out_dim}) phai chia het cho num_parts ({num_parts})"
        self.num_parts = num_parts
        self.part_dim = out_dim // num_parts
        self.part_fc = nn.Parameter(torch.empty(num_parts, in_channels, self.part_dim))
        nn.init.xavier_uniform_(self.part_fc)

    def forward(self, parts):
        # parts: (B, P, C_in)
        out = torch.einsum("bpc,pcd->bpd", parts, self.part_fc)
        return out.reshape(parts.size(0), self.num_parts * self.part_dim)


class FastSetHPP(nn.Module):
    """--model fastset: FastGaitCNN -> SetPooling (Max+Mean theo T) -> HorizontalMaxAvgPool(16) -> Part-FC -> BNNeck."""

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = FastGaitCNN(in_c=1)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.part_proj = PartProjector(128, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def embed(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                  # (B*T, 128, 16, 16)
        f_seq = f.view(B, T, 128, 16, 16)
        f_tp = 0.5 * f_seq.max(dim=1).values + 0.5 * f_seq.mean(dim=1)
        parts = self.hpp_pool(f_tp)                         # (B, 16, 128)
        return self.bn(self.part_proj(parts))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class FastMTHPP(nn.Module):
    """
    --model fastmt (GaitPart-inspired):
        FastGaitCNN -> HorizontalMaxAvgPool(16) theo tung frame
        -> Micro-Motion Capture Module (residual parallel grouped Conv1d k=3, k=5 doc truc T cho tung dai)
        -> Temporal SetPooling (Max+Mean) -> Part-FC -> BNNeck.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = FastGaitCNN(in_c=1)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        # Parallel grouped temporal 1D convs (zero 1x1 convs)
        self.mcm_conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1, groups=8, bias=False)
        self.mcm_bn3 = nn.BatchNorm1d(128)
        self.mcm_conv5 = nn.Conv1d(128, 128, kernel_size=5, padding=2, groups=8, bias=False)
        self.mcm_bn5 = nn.BatchNorm1d(128)
        self.part_proj = PartProjector(128, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def _encode_parts(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                  # (B*T, 128, 16, 16)
        parts_seq = self.hpp_pool(f)                        # (B*T, 16, 128)
        P = parts_seq.size(1)
        p_t = parts_seq.view(B, T, P, 128).permute(0, 2, 3, 1).reshape(B * P, 128, T)
        m3 = F.relu(self.mcm_bn3(self.mcm_conv3(p_t)))
        m5 = F.relu(self.mcm_bn5(self.mcm_conv5(p_t)))
        p_out = p_t + 0.5 * (m3 + m5)
        return (0.5 * p_out.amax(dim=-1) + 0.5 * p_out.mean(dim=-1)).view(B, P, 128)

    def embed(self, x):
        return self.bn(self.part_proj(self._encode_parts(x)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class FastMTPart(FastMTHPP):
    """
    --model fastmtpart:
        FastGaitCNN (3x3 thuan, ROCm-safe) + MCM-1D (k=3, k=5) + Temporal SetPool
        -> SeparatePartBNNeck (16 Part-FC + Part-BNNeck + Part-ArcFace + Part-Triplet + Per-Part L2 norm).
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__(num_classes, feat_dim=feat_dim, dropout=dropout)
        del self.part_proj, self.bn, self.drop, self.head
        self.part_neck = SeparatePartBNNeck(
            128, num_parts=16, out_dim=feat_dim,
            num_classes=num_classes, dropout=dropout,
        )

    def forward_parts(self, x):
        return self.part_neck.forward_parts(self._encode_parts(x))

    def embed(self, x):
        _, _, feat_post = self.forward_parts(x)
        return self.part_neck.embed_from_post(feat_post)

    def forward(self, x, return_embed=False):
        part_logits, _, feat_post = self.forward_parts(x)
        logits = part_logits.mean(dim=1)
        if return_embed:
            return logits, self.part_neck.embed_from_post(feat_post)
        return logits


class FastBiLSTMHPP(nn.Module):
    """
    --model fastbilstm:
        Dual Spatial-Part (SetPooling + Max+Avg HPP, 75% dim) + Residual BiLSTM (25% dim) -> BNNeck.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = FastGaitCNN(in_c=1)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)

        temp_dim = max(128, (feat_dim // 4 // 2) * 2)
        part_dim = ((feat_dim - temp_dim) // 16) * 16
        temp_dim = feat_dim - part_dim

        self.part_proj = PartProjector(128, num_parts=16, out_dim=part_dim)
        self.frame_proj = nn.Sequential(
            nn.Linear(128, temp_dim, bias=False),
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
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                  # (B*T, 128, 16, 16)
        f_seq = f.view(B, T, 128, 16, 16)
        f_tp = 0.5 * f_seq.max(dim=1).values + 0.5 * f_seq.mean(dim=1)
        part_emb = self.part_proj(self.hpp_pool(f_tp))

        g_frame = 0.5 * f.amax(dim=(-2, -1)) + 0.5 * f.mean(dim=(-2, -1))  # (B*T, 128)
        g_proj = self.frame_proj(g_frame).view(B, T, -1)
        lstm_out, _ = self.bilstm(g_proj)
        t_seq = g_proj + lstm_out
        temp_emb = 0.5 * t_seq.max(dim=1).values + 0.5 * t_seq.mean(dim=1)
        return self.bn(torch.cat([part_emb, temp_emb], dim=1))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class FastPartAttnHPP(FastMTHPP):
    """
    --model fastpartattn:
        Ke thua FastMTHPP (FastGaitCNN + MCM-1D + Temporal SetPool) -> 16-Part Self-Attention
        de don trong so sang dau/chan khi than giua bi che -> Multi-Scale HPM (16 + 4 + 1 bins) -> BNNeck.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__(num_classes, feat_dim=feat_dim, dropout=dropout)
        del self.part_proj
        p16_dim = ((feat_dim * 3 // 4) // 16) * 16
        p4_dim = (((feat_dim - p16_dim) * 3 // 4) // 4) * 4
        g_dim = feat_dim - p16_dim - p4_dim

        self.part_pos = nn.Parameter(torch.zeros(1, 16, 128))
        nn.init.normal_(self.part_pos, std=0.02)
        self.attn_norm = nn.LayerNorm(128)
        self.part_attn = nn.MultiheadAttention(128, num_heads=4, dropout=0.1, batch_first=True)
        self.ffn_norm = nn.LayerNorm(128)
        self.ffn = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.Dropout(0.1),
        )
        self.proj16 = PartProjector(128, num_parts=16, out_dim=p16_dim)
        self.proj4 = PartProjector(128, num_parts=4, out_dim=p4_dim)
        self.proj1 = nn.Linear(128, g_dim, bias=False)

    def embed(self, x):
        parts = self._encode_parts(x)                       # (B, 16, 128)
        h = parts + self.part_pos
        hn = self.attn_norm(h)
        attn_out, _ = self.part_attn(hn, hn, hn, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.ffn_norm(h))

        e16 = self.proj16(h)
        h4 = h.view(h.size(0), 4, 4, 128)
        p4 = 0.5 * h4.amax(dim=2) + 0.5 * h4.mean(dim=2)
        e4 = self.proj4(p4)
        pg = 0.5 * h.amax(dim=1) + 0.5 * h.mean(dim=1)
        eg = self.proj1(pg)
        return self.bn(torch.cat([e16, e4, eg], dim=1))


class _FastP3DBlock(nn.Module):
    """Khoi P3D gon: Conv3d (1,3,3) khong gian + residual Conv3d (3,1,1) thoi gian."""

    def __init__(self, in_c, out_c, spatial_stride=1, groups=4):
        super().__init__()
        self.fast_p3d = False
        self.spatial = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=(1, 3, 3),
                      stride=(1, spatial_stride, spatial_stride),
                      padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )
        self.temp_conv = nn.Conv3d(out_c, out_c, kernel_size=(3, 1, 1),
                                   padding=(1, 0, 0), groups=groups, bias=False)
        self.temp_bn = nn.BatchNorm3d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if not self.fast_p3d:
            s = self.spatial(x)
            t = self.temp_bn(self.temp_conv(s))
            return self.relu(s + t)
        B, C, T, H, W = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        s_2d = spatial_conv3d_bn_as_2d(x_2d, self.spatial[0], self.spatial[1], relu=True)
        C2, H2, W2 = s_2d.shape[1], s_2d.shape[2], s_2d.shape[3]
        s_5d = s_2d.view(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4).contiguous()
        t_5d = temporal_conv3d_bn_as_2d(s_5d, self.temp_conv, self.temp_bn, relu=False)
        return self.relu(s_5d + t_5d)


class FastGLHPP(nn.Module):
    """
    --model fastgl (GaitGL-inspired nhanh):
        Stem 2D (64->32) -> P3D Stage 2 (32->16) -> Dual Global + Local 4-Strip P3D (16x16)
        -> Temporal SetPool (Max+Mean) -> HorizontalMaxAvgPool(16) -> Part-FC -> BNNeck.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # 32x32
        )
        self.stage2 = _FastP3DBlock(32, 64, spatial_stride=2, groups=4)   # 16x16
        self.global3d = _FastP3DBlock(64, 128, spatial_stride=1, groups=8)
        self.local3d = _FastP3DBlock(64, 128, spatial_stride=1, groups=8)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.part_proj = PartProjector(128, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def embed(self, x):
        B, T = x.shape[:2]
        s = self.stem(x.flatten(0, 1))                      # (B*T, 32, 32, 32)
        f = s.view(B, T, 32, 32, 32).permute(0, 2, 1, 3, 4).contiguous()  # (B, 32, T, 32, 32)
        f = self.stage2(f)                                  # (B, 64, T, 16, 16)
        g = self.global3d(f)
        loc_in = f.view(B, 64, T, 4, 4, 16).permute(0, 3, 1, 2, 4, 5).reshape(B * 4, 64, T, 4, 16)
        loc_out = self.local3d(loc_in).view(B, 4, 128, T, 4, 16).permute(0, 2, 3, 1, 4, 5).reshape(B, 128, T, 16, 16)
        f3d = 0.5 * g + 0.5 * loc_out
        f_tp = 0.5 * f3d.amax(dim=2) + 0.5 * f3d.mean(dim=2)  # (B, 128, 16, 16)
        return self.bn(self.part_proj(self.hpp_pool(f_tp)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class FastResBackbone(nn.Module):
    """ResNet9 nhe ha ngay xuong 32x32 o stem de tang toc gap ~2.5x ResGaitBackbone."""

    def __init__(self, in_c=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 32, 3, stride=2, padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage2 = BasicResBlock(32, 64, stride=1)       # 32x32
        self.stage3 = nn.Sequential(
            BasicResBlock(64, 128, stride=2),               # 16x16
            CBAMBlock(128, reduction=8),
        )
        self.stage4 = BasicResBlock(128, 192, stride=1)     # 16x16

    def forward(self, x):
        return self.stage4(self.stage3(self.stage2(self.stem(x))))


class FastResHPP(nn.Module):
    """--model fastres: FastResBackbone -> SetPooling (Max+Mean) -> HorizontalMaxAvgPool(16) -> Part-FC -> BNNeck."""

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = FastResBackbone(in_c=1)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.part_proj = PartProjector(192, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def embed(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                  # (B*T, 192, 16, 16)
        f_seq = f.view(B, T, 192, 16, 16)
        f_tp = 0.5 * f_seq.max(dim=1).values + 0.5 * f_seq.mean(dim=1)
        return self.bn(self.part_proj(self.hpp_pool(f_tp)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class FastResMTHPP(nn.Module):
    """
    --model fastresmt:
        Ket hop diem manh nhat cua fastres (FastResBackbone 192 kenh, 32->16)
        va fastmt (HorizontalMaxAvgPool(16) theo tung frame + MCM-1D k=3, k=5 + SetPool) -> Part-FC -> BNNeck.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = FastResBackbone(in_c=1)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.mcm_conv3 = nn.Conv1d(192, 192, kernel_size=3, padding=1, groups=8, bias=False)
        self.mcm_bn3 = nn.BatchNorm1d(192)
        self.mcm_conv5 = nn.Conv1d(192, 192, kernel_size=5, padding=2, groups=8, bias=False)
        self.mcm_bn5 = nn.BatchNorm1d(192)
        self.part_proj = PartProjector(192, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def _encode_parts(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                  # (B*T, 192, 16, 16)
        parts_seq = self.hpp_pool(f)                        # (B*T, 16, 192)
        P = parts_seq.size(1)
        p_t = parts_seq.view(B, T, P, 192).permute(0, 2, 3, 1).reshape(B * P, 192, T)
        m3 = F.relu(self.mcm_bn3(self.mcm_conv3(p_t)))
        m5 = F.relu(self.mcm_bn5(self.mcm_conv5(p_t)))
        p_out = p_t + 0.5 * (m3 + m5)
        return (0.5 * p_out.amax(dim=-1) + 0.5 * p_out.mean(dim=-1)).view(B, P, 192)

    def embed(self, x):
        return self.bn(self.part_proj(self._encode_parts(x)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class FastResMTPart(FastResMTHPP):
    """
    --model fastresmtpart (Huong 2 - OpenGait Part-Wise, ROCm-safe):
        FastResBackbone (192ch, 32->16) + HorizontalMaxAvgPool(16) + MCM-1D (k=3, k=5) + SetPool
        -> SeparatePartBNNeck (16 Part-FC + Part-BNNeck + 16 Part-Heads + Per-Part L2 norm).
        Mac dinh feat_dim=2048 (16 x 128 chieu/part).
    """

    def __init__(self, num_classes, feat_dim=2048, dropout=0.2):
        super().__init__(num_classes, feat_dim=feat_dim, dropout=dropout)
        del self.part_proj, self.bn, self.drop, self.head
        self.part_neck = SeparatePartBNNeck(
            192, num_parts=16, out_dim=feat_dim,
            num_classes=num_classes, dropout=dropout,
        )

    def forward_parts(self, x):
        return self.part_neck.forward_parts(self._encode_parts(x))

    def embed(self, x):
        _, _, feat_post = self.forward_parts(x)
        return self.part_neck.embed_from_post(feat_post)

    def forward(self, x, return_embed=False):
        part_logits, _, feat_post = self.forward_parts(x)
        logits = part_logits.mean(dim=1)
        if return_embed:
            return logits, self.part_neck.embed_from_post(feat_post)
        return logits


class Res3x3Block(nn.Module):
    """Residual block thuan Conv 3x3 (khong dung 1x1 Conv2d -> an toan va nhanh tren ROCm MIOpen)."""

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class FastResWideBackbone(nn.Module):
    """Backbone ResNet rong hon (48->96->160->256, ~2.5M params), thuan Conv 3x3 (zero 1x1)."""

    def __init__(self, in_c=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 48, 3, stride=2, padding=1, bias=False),   # 32x32
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.stage2 = Res3x3Block(48, 96, stride=1)                    # 32x32
        self.stage3 = nn.Sequential(
            Res3x3Block(96, 160, stride=2),                            # 16x16
            Res3x3Block(160, 160, stride=1),
            CBAMBlock(160, reduction=8),
        )
        self.stage4 = nn.Sequential(
            Res3x3Block(160, 256, stride=1),                           # 16x16
            CBAMBlock(256, reduction=8),
        )

    def forward(self, x):
        return self.stage4(self.stage3(self.stage2(self.stem(x))))


class FastResMTDyHPP(nn.Module):
    """
    --model fastresmtdy (Muc 1, ~3.0M params, 100% ROCm-safe, zero 1x1 Conv2d):
        FastResWideBackbone (48->96->160->256) -> HorizontalMaxAvgPool(16)
        -> MCM-1D (k=3, k=5) + DyGait Dynamic Augmentation Module (ICCV 2023)
        -> MetaGait/GaitGS Adaptive Temporal Router (ECCV 2022 / ICIP 2024)
        -> PartProjector(256, 16, feat_dim) -> BNNeck -> Dropout -> Linear.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        c = 256
        self.backbone = FastResWideBackbone(in_c=1)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.mcm_conv3 = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.mcm_bn3 = nn.BatchNorm1d(c)
        self.mcm_conv5 = nn.Conv1d(c, c, kernel_size=5, padding=2, groups=8, bias=False)
        self.mcm_bn5 = nn.BatchNorm1d(c)
        self.dy_conv = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.dy_bn = nn.BatchNorm1d(c)
        self.router = nn.Sequential(
            nn.Linear(c, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 3),
        )
        self.part_proj = PartProjector(c, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def _encode_parts(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                              # (B*T, 256, 16, 16)
        parts_seq = self.hpp_pool(f)                                    # (B*T, 16, 256)
        P = parts_seq.size(1)
        p_t = parts_seq.view(B, T, P, 256).permute(0, 2, 3, 1).reshape(B * P, 256, T)
        m3 = F.relu(self.mcm_bn3(self.mcm_conv3(p_t)))
        m5 = F.relu(self.mcm_bn5(self.mcm_conv5(p_t)))
        p_dyn_in = p_t - p_t.mean(dim=-1, keepdim=True)
        p_dyn = F.relu(self.dy_bn(self.dy_conv(p_dyn_in)))
        p_out = p_t + 0.5 * (m3 + m5) + 0.5 * p_dyn

        f_max = p_out.amax(dim=-1)                                      # (B*P, 256)
        f_mean = p_out.mean(dim=-1)                                     # (B*P, 256)
        f_dyn = p_dyn.amax(dim=-1)                                      # (B*P, 256)
        w = torch.softmax(self.router(f_mean), dim=-1)                  # (B*P, 3)
        fused = (
            w[:, 0:1] * f_max
            + w[:, 1:2] * f_mean
            + w[:, 2:3] * f_dyn
        )
        return fused.view(B, P, 256)

    def embed(self, x):
        return self.bn(self.part_proj(self._encode_parts(x)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class _DropPath(nn.Module):
    """Stochastic Depth theo tung mau B de giam overfit cho model Muc 2 tren 64 ID CASIA-B."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * mask


class _P3DResBlock(nn.Module):
    """
    Khoi P3D Residual chuan OpenGait (khong dung 1x1 Conv2d/Conv3d -> an toan ROCm MIOpen):
        spatial1 (1,3,3) -> residual temporal (3,1,1, groups) -> spatial2 (1,3,3) + shortcut.
    """

    def __init__(self, in_c, out_c, spatial_stride=1, groups=8, drop_path=0.0):
        super().__init__()
        self.fast_p3d = False
        self.spatial1 = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=(1, 3, 3),
                      stride=(1, spatial_stride, spatial_stride),
                      padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )
        self.temporal = nn.Sequential(
            nn.Conv3d(out_c, out_c, kernel_size=(3, 1, 1),
                      padding=(1, 0, 0), groups=groups, bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )
        self.spatial2 = nn.Sequential(
            nn.Conv3d(out_c, out_c, kernel_size=(1, 3, 3),
                      padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_c),
        )
        if spatial_stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=(1, 3, 3),
                          stride=(1, spatial_stride, spatial_stride),
                          padding=(0, 1, 1), bias=False),
                nn.BatchNorm3d(out_c),
            )
        else:
            self.shortcut = nn.Identity()
        self.drop_path = _DropPath(drop_path)

    def forward(self, x):
        if not self.fast_p3d:
            s1 = self.spatial1(x)
            st = s1 + self.temporal(s1)
            out = self.spatial2(st)
            return F.relu(self.drop_path(out) + self.shortcut(x))
        B, C, T, H, W = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        s1_2d = spatial_conv3d_bn_as_2d(x_2d, self.spatial1[0], self.spatial1[1], relu=True)
        C2, H2, W2 = s1_2d.shape[1], s1_2d.shape[2], s1_2d.shape[3]
        s1_5d = s1_2d.view(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4).contiguous()
        t_5d = temporal_conv3d_bn_as_2d(s1_5d, self.temporal[0], self.temporal[1], relu=True)
        st_5d = s1_5d + t_5d
        st_2d = st_5d.permute(0, 2, 1, 3, 4).reshape(B * T, C2, H2, W2)
        out_2d = spatial_conv3d_bn_as_2d(st_2d, self.spatial2[0], self.spatial2[1], relu=False)
        out_5d = out_2d.view(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4)
        if isinstance(self.shortcut, nn.Identity):
            sc_5d = x
        else:
            sc_2d = spatial_conv3d_bn_as_2d(x_2d, self.shortcut[0], self.shortcut[1], relu=False)
            sc_5d = sc_2d.view(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4)
        return F.relu(self.drop_path(out_5d) + sc_5d)


class DeepGaitL2Backbone(nn.Module):
    """
    Backbone Muc 2 (~8.8M params): Stem 2D (64->32) + Res3x3Block (64->128 @ 32x32)
    + 4 khoi P3D (256->256->384->384 @ 16x16) kem CBAM & DropPath, zero 1x1 conv.
    Ho tro gradient checkpointing qua set_grad_ckpt(True).
    """

    def __init__(self, in_c=1, drop_path_rate=0.15, grad_ckpt=False):
        super().__init__()
        self.grad_ckpt = bool(grad_ckpt)
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 64, 3, stride=2, padding=1, bias=False),    # 32x32
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage2 = Res3x3Block(64, 128, stride=1)                    # 32x32
        dp = [drop_path_rate * (i + 1) / 4.0 for i in range(4)]
        self.stage3 = nn.ModuleList([
            _P3DResBlock(128, 256, spatial_stride=2, groups=8, drop_path=dp[0]),  # 16x16
            _P3DResBlock(256, 256, spatial_stride=1, groups=8, drop_path=dp[1]),
        ])
        self.cbam3 = CBAMBlock(256, reduction=8)
        self.stage4 = nn.ModuleList([
            _P3DResBlock(256, 384, spatial_stride=1, groups=8, drop_path=dp[2]),  # 16x16
            _P3DResBlock(384, 384, spatial_stride=1, groups=8, drop_path=dp[3]),
        ])
        self.cbam4 = CBAMBlock(384, reduction=8)

    def _run_stage(self, blocks, x):
        use_ckpt = self.training and self.grad_ckpt
        for blk in blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, x):
        # x: (B, T, 1, H, W)
        B, T = x.shape[:2]
        f = self.stage2(self.stem(x.flatten(0, 1)))                     # (B*T, 128, 32, 32)
        f5d = f.view(B, T, 128, 32, 32).permute(0, 2, 1, 3, 4).contiguous()
        f5d = self._run_stage(self.stage3, f5d)                         # (B, 256, T, 16, 16)
        f2d = self.cbam3(f5d.permute(0, 2, 1, 3, 4).reshape(B * T, 256, 16, 16))
        f5d = f2d.view(B, T, 256, 16, 16).permute(0, 2, 1, 3, 4).contiguous()
        f5d = self._run_stage(self.stage4, f5d)                         # (B, 384, T, 16, 16)
        return self.cbam4(f5d.permute(0, 2, 1, 3, 4).reshape(B * T, 384, 16, 16))


class DeepGaitL2HPP(nn.Module):
    """
    --model deepgaitl2 (Muc 2, ~9.3M params, 100% ROCm-safe, zero 1x1 conv):
        DeepGaitL2Backbone (2D + 4x P3D + CBAM + DropPath) -> HorizontalMaxAvgPool(16)
        -> MCM-1D (k=3, k=5) + DyGait DAM -> Adaptive Temporal Router (384->48->3)
        -> PartProjector(384, 16, feat_dim) -> BNNeck -> Dropout(0.3) -> Linear.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.3, drop_path_rate=0.15, grad_ckpt=False):
        super().__init__()
        c = 384
        self.backbone = DeepGaitL2Backbone(in_c=1, drop_path_rate=drop_path_rate, grad_ckpt=grad_ckpt)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.mcm_conv3 = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.mcm_bn3 = nn.BatchNorm1d(c)
        self.mcm_conv5 = nn.Conv1d(c, c, kernel_size=5, padding=2, groups=8, bias=False)
        self.mcm_bn5 = nn.BatchNorm1d(c)
        self.dy_conv = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.dy_bn = nn.BatchNorm1d(c)
        self.router = nn.Sequential(
            nn.Linear(c, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, 3),
        )
        self.part_proj = PartProjector(c, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def set_grad_ckpt(self, enabled=True):
        self.backbone.grad_ckpt = bool(enabled)

    def _encode_parts(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x)                                            # (B*T, 384, 16, 16)
        parts_seq = self.hpp_pool(f)                                    # (B*T, 16, 384)
        P = parts_seq.size(1)
        p_t = parts_seq.view(B, T, P, 384).permute(0, 2, 3, 1).reshape(B * P, 384, T)
        m3 = F.relu(self.mcm_bn3(self.mcm_conv3(p_t)))
        m5 = F.relu(self.mcm_bn5(self.mcm_conv5(p_t)))
        p_dyn_in = p_t - p_t.mean(dim=-1, keepdim=True)
        p_dyn = F.relu(self.dy_bn(self.dy_conv(p_dyn_in)))
        p_out = p_t + 0.5 * (m3 + m5) + 0.5 * p_dyn

        f_max = p_out.amax(dim=-1)
        f_mean = p_out.mean(dim=-1)
        f_dyn = p_dyn.amax(dim=-1)
        w = torch.softmax(self.router(f_mean), dim=-1)
        fused = (
            w[:, 0:1] * f_max
            + w[:, 1:2] * f_mean
            + w[:, 2:3] * f_dyn
        )
        return fused.view(B, P, 384)

    def embed(self, x):
        return self.bn(self.part_proj(self._encode_parts(x)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class DeepGaitL2Part(DeepGaitL2HPP):
    """
    --model deepgaitl2part (Muc 2 + OpenGait SeparatePartBNNeck, ~9.8M params, zero 1x1 conv):
        Mac dinh feat_dim=2048 (16 x 128 chieu/part). Ho tro set_grad_ckpt(True).
    """

    def __init__(self, num_classes, feat_dim=2048, dropout=0.3, drop_path_rate=0.15, grad_ckpt=False):
        super().__init__(num_classes, feat_dim=feat_dim, dropout=dropout,
                         drop_path_rate=drop_path_rate, grad_ckpt=grad_ckpt)
        del self.part_proj, self.bn, self.drop, self.head
        self.part_neck = SeparatePartBNNeck(
            384, num_parts=16, out_dim=feat_dim,
            num_classes=num_classes, dropout=dropout,
        )

    def forward_parts(self, x):
        return self.part_neck.forward_parts(self._encode_parts(x))

    def embed(self, x):
        _, _, feat_post = self.forward_parts(x)
        return self.part_neck.embed_from_post(feat_post)

    def forward(self, x, return_embed=False):
        part_logits, _, feat_post = self.forward_parts(x)
        logits = part_logits.mean(dim=1)
        if return_embed:
            return logits, self.part_neck.embed_from_post(feat_post)
        return logits


class DeepGaitL3Backbone(nn.Module):
    """
    Backbone Muc 3 (~16.5M-18.5M params, ROCm-safe, zero 1x1 conv):
        Stem 2D (64->32) + Res3x3Block (64->128 @ 32x32)
        + 3x P3D (128->256->256->256 @ 16x16) + CBAM(256)
        + 3x P3D (256->448->448->448 @ 16x16) + CBAM(448).
    """

    def __init__(self, in_c=1, drop_path_rate=0.20, grad_ckpt=False):
        super().__init__()
        self.grad_ckpt = bool(grad_ckpt)
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 64, 3, stride=2, padding=1, bias=False),    # 32x32
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage2 = Res3x3Block(64, 128, stride=1)                    # 32x32
        dp = [drop_path_rate * (i + 1) / 6.0 for i in range(6)]
        self.stage3 = nn.ModuleList([
            _P3DResBlock(128, 256, spatial_stride=2, groups=8, drop_path=dp[0]),  # 16x16
            _P3DResBlock(256, 256, spatial_stride=1, groups=8, drop_path=dp[1]),
            _P3DResBlock(256, 256, spatial_stride=1, groups=8, drop_path=dp[2]),
        ])
        self.cbam3 = CBAMBlock(256, reduction=8)
        self.stage4 = nn.ModuleList([
            _P3DResBlock(256, 448, spatial_stride=1, groups=8, drop_path=dp[3]),  # 16x16
            _P3DResBlock(448, 448, spatial_stride=1, groups=8, drop_path=dp[4]),
            _P3DResBlock(448, 448, spatial_stride=1, groups=8, drop_path=dp[5]),
        ])
        self.cbam4 = CBAMBlock(448, reduction=8)

    def _run_stage(self, blocks, x):
        use_ckpt = self.training and self.grad_ckpt
        for blk in blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, x):
        B, T = x.shape[:2]
        f = self.stage2(self.stem(x.flatten(0, 1)))                     # (B*T, 128, 32, 32)
        f5d = f.view(B, T, 128, 32, 32).permute(0, 2, 1, 3, 4).contiguous()
        f5d = self._run_stage(self.stage3, f5d)                         # (B, 256, T, 16, 16)
        f2d = self.cbam3(f5d.permute(0, 2, 1, 3, 4).reshape(B * T, 256, 16, 16))
        f5d = f2d.view(B, T, 256, 16, 16).permute(0, 2, 1, 3, 4).contiguous()
        f5d = self._run_stage(self.stage4, f5d)                         # (B, 448, T, 16, 16)
        return self.cbam4(f5d.permute(0, 2, 1, 3, 4).reshape(B * T, 448, 16, 16))


class DeepGaitL3HPP(nn.Module):
    """
    --model deepgaitl3 (Muc 3, ~16.5M-18.5M params, 100% ROCm-safe, zero 1x1 conv):
        DeepGaitL3Backbone (2D + 6x P3D + CBAM + DropPath 0.20) -> HorizontalMaxAvgPool(16)
        -> MCM-1D (k=3, k=5) + DyGait DAM -> Adaptive Temporal Router (448->64->3)
        -> PartProjector(448, 16, feat_dim) -> BNNeck -> Dropout(0.35) -> Linear.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.35, drop_path_rate=0.20, grad_ckpt=False):
        super().__init__()
        c = 448
        self.backbone = DeepGaitL3Backbone(in_c=1, drop_path_rate=drop_path_rate, grad_ckpt=grad_ckpt)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.mcm_conv3 = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.mcm_bn3 = nn.BatchNorm1d(c)
        self.mcm_conv5 = nn.Conv1d(c, c, kernel_size=5, padding=2, groups=8, bias=False)
        self.mcm_bn5 = nn.BatchNorm1d(c)
        self.dy_conv = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.dy_bn = nn.BatchNorm1d(c)
        self.router = nn.Sequential(
            nn.Linear(c, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )
        self.part_proj = PartProjector(c, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def set_grad_ckpt(self, enabled=True):
        self.backbone.grad_ckpt = bool(enabled)

    def _encode_parts(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x)                                            # (B*T, 448, 16, 16)
        parts_seq = self.hpp_pool(f)                                    # (B*T, 16, 448)
        P = parts_seq.size(1)
        p_t = parts_seq.view(B, T, P, 448).permute(0, 2, 3, 1).reshape(B * P, 448, T)
        m3 = F.relu(self.mcm_bn3(self.mcm_conv3(p_t)))
        m5 = F.relu(self.mcm_bn5(self.mcm_conv5(p_t)))
        p_dyn_in = p_t - p_t.mean(dim=-1, keepdim=True)
        p_dyn = F.relu(self.dy_bn(self.dy_conv(p_dyn_in)))
        p_out = p_t + 0.5 * (m3 + m5) + 0.5 * p_dyn

        f_max = p_out.amax(dim=-1)
        f_mean = p_out.mean(dim=-1)
        f_dyn = p_dyn.amax(dim=-1)
        w = torch.softmax(self.router(f_mean), dim=-1)
        fused = (
            w[:, 0:1] * f_max
            + w[:, 1:2] * f_mean
            + w[:, 2:3] * f_dyn
        )
        return fused.view(B, P, 448)

    def embed(self, x):
        return self.bn(self.part_proj(self._encode_parts(x)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class DeepGaitMBackbone(nn.Module):
    """
    Backbone co trung (~3.6-4.0M params, ROCm-safe, zero 1x1 conv):
    Stem 2D (1->48, s=2) + Res3x3Block (48->96 @ 32x32)
    + 2x P3D (96->160 s=2, 160->160 @ 16x16) + CBAM(160)
    + 2x P3D (160->256, 256->256 @ 16x16) + CBAM(256) voi DropPath.
    """

    def __init__(self, in_c=1, drop_path_rate=0.12, grad_ckpt=False):
        super().__init__()
        self.grad_ckpt = bool(grad_ckpt)
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 48, 3, stride=2, padding=1, bias=False),    # 32x32
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.stage2 = Res3x3Block(48, 96, stride=1)                     # 32x32
        dp = [drop_path_rate * (i + 1) / 4.0 for i in range(4)]
        self.stage3 = nn.ModuleList([
            _P3DResBlock(96, 160, spatial_stride=2, groups=8, drop_path=dp[0]),   # 16x16
            _P3DResBlock(160, 160, spatial_stride=1, groups=8, drop_path=dp[1]),
        ])
        self.cbam3 = CBAMBlock(160, reduction=8)
        self.stage4 = nn.ModuleList([
            _P3DResBlock(160, 256, spatial_stride=1, groups=8, drop_path=dp[2]),  # 16x16
            _P3DResBlock(256, 256, spatial_stride=1, groups=8, drop_path=dp[3]),
        ])
        self.cbam4 = CBAMBlock(256, reduction=8)

    def _run_stage(self, blocks, x):
        use_ckpt = self.training and self.grad_ckpt
        for blk in blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, x):
        B, T = x.shape[:2]
        f = self.stage2(self.stem(x.flatten(0, 1)))                     # (B*T, 96, 32, 32)
        f5d = f.view(B, T, 96, 32, 32).permute(0, 2, 1, 3, 4).contiguous()
        f5d = self._run_stage(self.stage3, f5d)                         # (B, 160, T, 16, 16)
        f2d = self.cbam3(f5d.permute(0, 2, 1, 3, 4).reshape(B * T, 160, 16, 16))
        f5d = f2d.view(B, T, 160, 16, 16).permute(0, 2, 1, 3, 4).contiguous()
        f5d = self._run_stage(self.stage4, f5d)                         # (B, 256, T, 16, 16)
        return self.cbam4(f5d.permute(0, 2, 1, 3, 4).reshape(B * T, 256, 16, 16))


class DeepGaitMHPP(nn.Module):
    """
    --model deepgaitm (co trung ~4.1M params, 100% ROCm-safe, zero 1x1 conv):
        DeepGaitMBackbone -> HorizontalMaxAvgPool(16)
        -> MCM-1D (k=3, k=5) + DyGait DAM -> Adaptive Temporal Router (256->32->3)
        -> PartProjector(256, 16, feat_dim=1024) -> BNNeck -> Dropout(0.3) -> Linear.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.3, drop_path_rate=0.12, grad_ckpt=False):
        super().__init__()
        c = 256
        self.backbone = DeepGaitMBackbone(in_c=1, drop_path_rate=drop_path_rate, grad_ckpt=grad_ckpt)
        self.hpp_pool = HorizontalMaxAvgPool(num_parts=16)
        self.mcm_conv3 = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.mcm_bn3 = nn.BatchNorm1d(c)
        self.mcm_conv5 = nn.Conv1d(c, c, kernel_size=5, padding=2, groups=8, bias=False)
        self.mcm_bn5 = nn.BatchNorm1d(c)
        self.dy_conv = nn.Conv1d(c, c, kernel_size=3, padding=1, groups=8, bias=False)
        self.dy_bn = nn.BatchNorm1d(c)
        self.router = nn.Sequential(
            nn.Linear(c, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 3),
        )
        self.part_proj = PartProjector(c, num_parts=16, out_dim=feat_dim)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)

    def set_grad_ckpt(self, enabled=True):
        self.backbone.grad_ckpt = bool(enabled)

    def _encode_parts(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x)                                            # (B*T, 256, 16, 16)
        parts_seq = self.hpp_pool(f)                                    # (B*T, 16, 256)
        P = parts_seq.size(1)
        p_t = parts_seq.view(B, T, P, 256).permute(0, 2, 3, 1).reshape(B * P, 256, T)
        m3 = F.relu(self.mcm_bn3(self.mcm_conv3(p_t)))
        m5 = F.relu(self.mcm_bn5(self.mcm_conv5(p_t)))
        p_dyn_in = p_t - p_t.mean(dim=-1, keepdim=True)
        p_dyn = F.relu(self.dy_bn(self.dy_conv(p_dyn_in)))
        p_out = p_t + 0.5 * (m3 + m5) + 0.5 * p_dyn

        f_max = p_out.amax(dim=-1)
        f_mean = p_out.mean(dim=-1)
        f_dyn = p_dyn.amax(dim=-1)
        w = torch.softmax(self.router(f_mean), dim=-1)
        fused = (
            w[:, 0:1] * f_max
            + w[:, 1:2] * f_mean
            + w[:, 2:3] * f_dyn
        )
        return fused.view(B, P, 256)

    def embed(self, x):
        return self.bn(self.part_proj(self._encode_parts(x)))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits


class DeepGaitMPart(DeepGaitMHPP):
    """
    --model deepgaitmpart (co trung ~4.5M params + OpenGait SeparatePartBNNeck, zero 1x1 conv):
        Mac dinh feat_dim=2048 (16 x 128 chieu/part). Ho tro set_grad_ckpt(True).
    """

    def __init__(self, num_classes, feat_dim=2048, dropout=0.3, drop_path_rate=0.12, grad_ckpt=False):
        super().__init__(num_classes, feat_dim=feat_dim, dropout=dropout,
                         drop_path_rate=drop_path_rate, grad_ckpt=grad_ckpt)
        del self.part_proj, self.bn, self.drop, self.head
        self.part_neck = SeparatePartBNNeck(
            256, num_parts=16, out_dim=feat_dim,
            num_classes=num_classes, dropout=dropout,
        )

    def forward_parts(self, x):
        return self.part_neck.forward_parts(self._encode_parts(x))

    def embed(self, x):
        _, _, feat_post = self.forward_parts(x)
        return self.part_neck.embed_from_post(feat_post)

    def forward(self, x, return_embed=False):
        part_logits, _, feat_post = self.forward_parts(x)
        logits = part_logits.mean(dim=1)
        if return_embed:
            return logits, self.part_neck.embed_from_post(feat_post)
        return logits
