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
    from src.models.deepgait_p3d_v2 import SeparatePartBNNeck
    from src.models.resnet_hpp_v2 import BasicResBlock
except ImportError:
    from cnn_model_attention import CBAMBlock
    from deepgait_p3d_v2 import SeparatePartBNNeck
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
        s = self.spatial(x)
        t = self.temp_bn(self.temp_conv(s))
        return self.relu(s + t)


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

    def embed(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                  # (B*T, 192, 16, 16)
        parts_seq = self.hpp_pool(f)                        # (B*T, 16, 192)
        P = parts_seq.size(1)
        p_t = parts_seq.view(B, T, P, 192).permute(0, 2, 3, 1).reshape(B * P, 192, T)
        m3 = F.relu(self.mcm_bn3(self.mcm_conv3(p_t)))
        m5 = F.relu(self.mcm_bn5(self.mcm_conv5(p_t)))
        p_out = p_t + 0.5 * (m3 + m5)
        parts = (0.5 * p_out.amax(dim=-1) + 0.5 * p_out.mean(dim=-1)).view(B, P, 192)
        return self.bn(self.part_proj(parts))

    def forward(self, x, return_embed=False):
        emb = self.embed(x)
        logits = self.head(self.drop(emb))
        return (logits, emb) if return_embed else logits
