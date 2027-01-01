"""
deepgait_p3d_v2.py

Cac kien truc SOTA theo OpenGait (GaitBase / DeepGaitV2-P3D / Part-Based):
    - HorizontalGeMPool  : Ket hop Generalized Mean (GeM) + Max theo chieu ngang W
                           tren tung dai doc co the, bao toan bien chan manh o goc 0/180.
    - SeparatePartBNNeck : SeparateFCs + SeparateBNNecks + Separate Part Classification Heads
                           va chuan hoa L2 TUNG PHAN (per-part L2 norm) truoc khi noi embedding,
                           ngan dai than bi nhieu ao khoac CL lan at dai chan va dau.
    - P3DResBlock        : Pseudo-3D Residual Block (1x3x3 spatial -> 3x1x1 temporal -> 1x3x3 spatial)
                           hoc dong hoc lien frame nhe va hieu qua hon 3D Conv day du.

Ba model ho tro day du giao thuc train_v2.py + Part-Wise Loss:
    - geipart     : ResGaitBackbone + HorizontalGeMPool(16) + SeparatePartBNNeck
    - gaitbase    : ResGaitBackbone + Temporal SetPooling (Max+Mean) + HorizontalGeMPool(16) + SeparatePartBNNeck
    - deepgaitp3d : Stem 2D -> 3 tang P3DResBlock -> Temporal SetPooling + HorizontalGeMPool(16) + SeparatePartBNNeck
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.models.cnn_model_attention import CBAMBlock
    from src.models.resnet_hpp_v2 import ResGaitBackbone
except ImportError:
    from cnn_model_attention import CBAMBlock
    from resnet_hpp_v2 import ResGaitBackbone


class HorizontalGeMPool(nn.Module):
    """
    OpenGait-inspired Horizontal Pooling voi GeM + Max theo chieu ngang W.
    Tinh toan trong FP32 de an toan tuyet doi khi bat --amp FP16.
    """

    def __init__(self, num_parts=16, p_init=3.0, eps=1e-6):
        super().__init__()
        self.num_parts = num_parts
        self.eps = eps
        self.p = nn.Parameter(torch.full((1, 1, num_parts, 1), float(p_init)))

    def forward(self, feat_2d):
        # feat_2d: (B, C, H, W)
        with torch.amp.autocast("cuda", enabled=False):
            x = feat_2d.float()
            if x.size(2) != self.num_parts:
                x = F.adaptive_avg_pool2d(x, (self.num_parts, x.size(3)))
            p = self.p.clamp(1.0, 12.0)
            gem = x.clamp(min=self.eps).pow(p).mean(dim=-1).clamp(min=self.eps).pow(1.0 / p.squeeze(-1))
            mx = x.amax(dim=-1)
            return (0.5 * (gem + mx)).transpose(1, 2)  # (B, P, C)


class SeparatePartBNNeck(nn.Module):
    """
    OpenGait SeparateFCs + SeparateBNNecks + Part Heads.
    Per-part L2 normalization truoc khi noi embedding dam bao moi dai ngang co
    trong so cosine ngang nhau, ngan ao khoac (CL) ap dao dac trung chan.
    """

    def __init__(self, in_channels=256, num_parts=16, out_dim=1024, num_classes=64, dropout=0.2):
        super().__init__()
        assert out_dim % num_parts == 0, f"out_dim ({out_dim}) phai chia het cho num_parts ({num_parts})"
        self.num_parts = num_parts
        self.part_dim = out_dim // num_parts
        self.num_classes = num_classes

        self.part_fc = nn.Parameter(torch.empty(num_parts, in_channels, self.part_dim))
        nn.init.xavier_uniform_(self.part_fc)

        self.bn = nn.BatchNorm1d(out_dim)
        self.drop = nn.Dropout(dropout)

        self.part_head = nn.Parameter(torch.empty(num_parts, self.part_dim, num_classes))
        nn.init.xavier_uniform_(self.part_head)
        self.part_bias = nn.Parameter(torch.zeros(num_parts, num_classes))

    def forward_parts(self, parts_feat):
        # parts_feat: (B, P, C_in)
        B, P, _ = parts_feat.shape
        feat_pre = torch.einsum("bpc,pcd->bpd", parts_feat, self.part_fc)  # (B, P, D)
        feat_post = self.bn(feat_pre.reshape(B, -1)).view(B, P, self.part_dim)
        dropped = self.drop(feat_post)
        part_logits = torch.einsum("bpd,pdc->bpc", dropped, self.part_head) + self.part_bias
        return part_logits, feat_pre, feat_post

    def part_head_weight(self, part_idx):
        """Tra ve weight (num_classes, part_dim) cho arcface_logits tai dai part_idx."""
        return self.part_head[part_idx].t()

    def embed_from_post(self, feat_post):
        """Chuan hoa L2 tung phan truoc khi noi ve (B, P * D)."""
        with torch.amp.autocast("cuda", enabled=False):
            z = F.normalize(feat_post.float(), p=2, dim=-1)
            return z.reshape(feat_post.size(0), self.num_parts * self.part_dim)


def _apply_bn3d_as_2d(y_2d, bn3d):
    """Ap dung nn.BatchNorm3d len tensor 4D (N, C, H, W) voi cung running stats & momentum."""
    if bn3d.training and bn3d.track_running_stats and bn3d.num_batches_tracked is not None:
        bn3d.num_batches_tracked.add_(1)
    if bn3d.momentum is None:
        exp_avg = 0.0 if bn3d.num_batches_tracked is None else 1.0 / float(bn3d.num_batches_tracked)
    else:
        exp_avg = bn3d.momentum
    return F.batch_norm(
        y_2d,
        bn3d.running_mean if (not bn3d.training or bn3d.track_running_stats) else None,
        bn3d.running_var if (not bn3d.training or bn3d.track_running_stats) else None,
        bn3d.weight, bn3d.bias,
        bn3d.training or not bn3d.track_running_stats,
        exp_avg, bn3d.eps,
    )


def spatial_conv3d_bn_as_2d(x_2d, conv3d, bn3d, relu=False):
    """Chay Conv3d(kernel=(1,kH,kW)) + BatchNorm3d duoi dang Conv2d + BN tren (B*T, C, H, W)."""
    w = conv3d.weight.squeeze(2)
    y = F.conv2d(
        x_2d, w, conv3d.bias,
        stride=(conv3d.stride[1], conv3d.stride[2]),
        padding=(conv3d.padding[1], conv3d.padding[2]),
        dilation=(conv3d.dilation[1], conv3d.dilation[2]),
        groups=conv3d.groups,
    )
    y = _apply_bn3d_as_2d(y, bn3d)
    return F.relu(y, inplace=True) if relu else y


def temporal_conv3d_bn_as_2d(x_5d, conv3d, bn3d, relu=False):
    """Chay Conv3d(kernel=(kT,1,1)) + BatchNorm3d duoi dang Conv2d(kT,1) tren (B, C, T, H*W)."""
    B, C, T, H, W = x_5d.shape
    x_c = x_5d if x_5d.is_contiguous() else x_5d.contiguous()
    x_t = x_c.view(B, C, T, H * W)
    w = conv3d.weight.squeeze(-1)
    y = F.conv2d(
        x_t, w, conv3d.bias,
        stride=(conv3d.stride[0], 1),
        padding=(conv3d.padding[0], 0),
        dilation=(conv3d.dilation[0], 1),
        groups=conv3d.groups,
    )
    y = _apply_bn3d_as_2d(y, bn3d)
    if relu:
        y = F.relu(y, inplace=True)
    return y.view(B, -1, T, H, W)


class P3DResBlock(nn.Module):
    """
    Pseudo-3D Residual Block (DeepGaitV2-P3D):
        1x3x3 spatial conv -> 3x1x1 temporal conv -> 1x3x3 spatial conv + residual.
    """

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.fast_p3d = False
        self.spatial1 = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=(1, 3, 3), stride=(1, stride, stride),
                      padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )
        self.temporal = nn.Sequential(
            nn.Conv3d(out_c, out_c, kernel_size=(3, 1, 1), stride=1,
                      padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )
        self.spatial2 = nn.Sequential(
            nn.Conv3d(out_c, out_c, kernel_size=(1, 3, 3), stride=1,
                      padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_c),
        )
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=1, stride=(1, stride, stride), bias=False),
                nn.BatchNorm3d(out_c),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if not self.fast_p3d:
            out = self.spatial1(x)
            out = self.temporal(out)
            out = self.spatial2(out)
            return self.relu(out + self.shortcut(x))
        B, C, T, H, W = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        s1_2d = spatial_conv3d_bn_as_2d(x_2d, self.spatial1[0], self.spatial1[1], relu=True)
        C2, H2, W2 = s1_2d.shape[1], s1_2d.shape[2], s1_2d.shape[3]
        s1_5d = s1_2d.view(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4).contiguous()
        t_5d = temporal_conv3d_bn_as_2d(s1_5d, self.temporal[0], self.temporal[1], relu=True)
        t_2d = t_5d.permute(0, 2, 1, 3, 4).reshape(B * T, C2, H2, W2)
        out_2d = spatial_conv3d_bn_as_2d(t_2d, self.spatial2[0], self.spatial2[1], relu=False)
        out_5d = out_2d.view(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4)
        if isinstance(self.shortcut, nn.Identity):
            sc_5d = x
        else:
            sc_2d = spatial_conv3d_bn_as_2d(x_2d, self.shortcut[0], self.shortcut[1], relu=False)
            sc_5d = sc_2d.view(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4)
        return self.relu(out_5d + sc_5d)


class ResGEIPart(nn.Module):
    """geipart: ResGaitBackbone + HorizontalGeMPool(16) + SeparatePartBNNeck."""

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = ResGaitBackbone(in_c=1)
        self.pool = HorizontalGeMPool(num_parts=16)
        self.part_neck = SeparatePartBNNeck(256, num_parts=16, out_dim=feat_dim,
                                            num_classes=num_classes, dropout=dropout)

    def forward_parts(self, x):
        parts = self.pool(self.backbone(x))
        return self.part_neck.forward_parts(parts)

    def embed(self, x):
        _, _, feat_post = self.forward_parts(x)
        return self.part_neck.embed_from_post(feat_post)

    def forward(self, x, return_embed=False):
        part_logits, _, feat_post = self.forward_parts(x)
        logits = part_logits.mean(dim=1)
        if return_embed:
            return logits, self.part_neck.embed_from_post(feat_post)
        return logits


class GaitBasePart(nn.Module):
    """gaitbase: ResGaitBackbone -> SetPooling(Max+Mean) -> HorizontalGeMPool(16) -> SeparatePartBNNeck."""

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.backbone = ResGaitBackbone(in_c=1)
        self.pool = HorizontalGeMPool(num_parts=16)
        self.part_neck = SeparatePartBNNeck(256, num_parts=16, out_dim=feat_dim,
                                            num_classes=num_classes, dropout=dropout)

    def forward_parts(self, x):
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))
        _, C, H, W = f.shape
        f_seq = f.view(B, T, C, H, W)
        f_tp = 0.5 * f_seq.max(dim=1).values + 0.5 * f_seq.mean(dim=1)
        parts = self.pool(f_tp)
        return self.part_neck.forward_parts(parts)

    def embed(self, x):
        _, _, feat_post = self.forward_parts(x)
        return self.part_neck.embed_from_post(feat_post)

    def forward(self, x, return_embed=False):
        part_logits, _, feat_post = self.forward_parts(x)
        logits = part_logits.mean(dim=1)
        if return_embed:
            return logits, self.part_neck.embed_from_post(feat_post)
        return logits


class DeepGaitP3D(nn.Module):
    """
    deepgaitp3d: Stem 2D (64x64) -> 3 stage P3DResBlock (64->32->16->16)
                 -> SetPooling(Max+Mean theo T) -> HorizontalGeMPool(16) -> SeparatePartBNNeck.
    """

    def __init__(self, num_classes, feat_dim=1024, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.stage2 = P3DResBlock(32, 64, stride=2)    # 64 -> 32
        self.stage3 = P3DResBlock(64, 128, stride=2)   # 32 -> 16
        self.cbam = CBAMBlock(128, reduction=8)
        self.stage4 = P3DResBlock(128, 256, stride=1)  # 16 -> 16
        self.pool = HorizontalGeMPool(num_parts=16)
        self.part_neck = SeparatePartBNNeck(256, num_parts=16, out_dim=feat_dim,
                                            num_classes=num_classes, dropout=dropout)

    def forward_parts(self, x):
        # x: (B, T, 1, S, S) -> (B, 1, T, S, S)
        x3 = x.permute(0, 2, 1, 3, 4)
        f = self.stem(x3)
        f = self.stage2(f)
        f = self.stage3(f)
        # Ap dung CBAM theo tung frame
        B, C, T, H, W = f.shape
        f_2d = self.cbam(f.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W))
        f = f_2d.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        f = self.stage4(f)                             # (B, 256, T, 16, 16)
        f_tp = 0.5 * f.max(dim=2).values + 0.5 * f.mean(dim=2)
        parts = self.pool(f_tp)
        return self.part_neck.forward_parts(parts)

    def embed(self, x):
        _, _, feat_post = self.forward_parts(x)
        return self.part_neck.embed_from_post(feat_post)

    def forward(self, x, return_embed=False):
        part_logits, _, feat_post = self.forward_parts(x)
        logits = part_logits.mean(dim=1)
        if return_embed:
            return logits, self.part_neck.embed_from_post(feat_post)
        return logits
