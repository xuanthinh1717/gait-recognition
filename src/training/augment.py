"""
augment.py

Cac phep Data Augmentation chuyen biet cho anh silhouette dang di (gait recognition),
vectorized hoan toan tren GPU va dam bao NHAT QUAN THEO CHUOI (clip-consistent:
cung tham so ngau nhien ap dung cho toan bo T frame cua moi mau).

Ho tro ca tensor 4D (B, 1, H, W) cho GEI va 5D (B, T, 1, H, W) cho LSTM / Mean.

Cac che do preset (--aug):
    none : khong augment (tai tao ket qua cu 100%)
    base : Spatial Affine nhe + Clip-Consistent Random Erasing (OpenGait / GaitBase)
    flip : base + Random Horizontal Flip
    coat     : base + Morphological Coat-Bulk Dilation/Erosion (GaitSSB, TPAMI 2023)
    coatflip : coat + Random Horizontal Flip (kem dao nhan goc ang -> 180 - ang)
    full     : flip + coat (day du ca 4 phep khong gian)
    coatpart : coat + Random Torso Horizontal Band Drop (buoc model hoc dac trung chan/dau)
    coatpartflip : coatpart + Random Horizontal Flip (kem dao nhan goc ang -> 180 - ang)
    fullpart : full + Random Torso Horizontal Band Drop
"""
import math
import torch
import torch.nn.functional as F

AUG_CHOICES = ("none", "base", "flip", "coat", "coatflip", "coatpartflip", "full", "coatpart", "fullpart")


def _random_hflip(x_5d: torch.Tensor, p: float = 0.5, return_mask: bool = False):
    B = x_5d.size(0)
    mask_1d = torch.rand(B, device=x_5d.device) < p
    if not mask_1d.any():
        return (x_5d, mask_1d) if return_mask else x_5d
    out = torch.where(mask_1d.view(B, 1, 1, 1, 1), torch.flip(x_5d, dims=[-1]), x_5d)
    return (out, mask_1d) if return_mask else out


def _random_affine(
    x_5d: torch.Tensor,
    p: float = 0.5,
    max_deg: float = 6.0,
    scale_range: tuple = (0.92, 1.08),
    tx_px: float = 4.0,
    ty_px: float = 2.0,
) -> torch.Tensor:
    B, T, C, H, W = x_5d.shape
    device, dtype = x_5d.device, x_5d.dtype
    apply = torch.rand(B, device=device) < p
    idx = torch.nonzero(apply, as_tuple=False).squeeze(1)
    if idx.numel() == 0:
        return x_5d

    M = idx.numel()
    # Tinh grid o float32 de tranh sai so khi chay duoi AMP
    ang = (torch.rand(M, device=device) * 2.0 - 1.0) * (max_deg * math.pi / 180.0)
    scale = torch.empty(M, device=device).uniform_(scale_range[0], scale_range[1])
    inv_s = 1.0 / scale
    tx = (torch.rand(M, device=device) * 2.0 - 1.0) * (2.0 * tx_px / max(W, 1))
    ty = (torch.rand(M, device=device) * 2.0 - 1.0) * (2.0 * ty_px / max(H, 1))

    cos_a = torch.cos(ang) * inv_s
    sin_a = torch.sin(ang) * inv_s
    theta = torch.zeros(M, 2, 3, device=device, dtype=torch.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    theta_flat = theta.unsqueeze(1).expand(M, T, 2, 3).reshape(M * T, 2, 3)
    sub = x_5d[idx].reshape(M * T, C, H, W).float()
    grid = F.affine_grid(theta_flat, sub.shape, align_corners=False)
    warped = F.grid_sample(
        sub, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    ).to(dtype)

    out = x_5d.clone()
    out[idx] = warped.view(M, T, C, H, W)
    return out


def _random_coat_morph(
    x_5d: torch.Tensor,
    p_dil: float = 0.35,
    p_ero: float = 0.10,
) -> torch.Tensor:
    """
    GaitSSB-style Region-wise Morphological Dilation / Erosion:
    - Dilation: lam phinh ngang vung than/dui tren (y ~ 10%..85% chieu cao) bang max_pool2d,
      gia lap ao khoac day (CL) ngay tren cac mau NM ma van giu nguyen canh chan duoi.
    - Erosion: thu hep nhe bien silhouette voi xac suat nho de tang da dang do day net.
    """
    B, T, C, H, W = x_5d.shape
    device = x_5d.device
    u = torch.rand(B, device=device)
    dil_idx = torch.nonzero(u < p_dil, as_tuple=False).squeeze(1)
    ero_idx = torch.nonzero((u >= p_dil) & (u < p_dil + p_ero), as_tuple=False).squeeze(1)
    if dil_idx.numel() == 0 and ero_idx.numel() == 0:
        return x_5d

    out = x_5d.clone()
    y_coords = torch.arange(H, device=device).view(1, 1, 1, H, 1)

    if dil_idx.numel() > 0:
        Md = dil_idx.numel()
        sub = out[dil_idx].reshape(Md * T, C, H, W)
        d0 = F.max_pool2d(sub, kernel_size=(1, 3), stride=1, padding=(0, 1)).view(Md, T, C, H, W)
        d1 = F.max_pool2d(sub, kernel_size=(3, 3), stride=1, padding=(1, 1)).view(Md, T, C, H, W)
        d2 = F.max_pool2d(sub, kernel_size=(1, 5), stride=1, padding=(0, 2)).view(Md, T, C, H, W)

        k_choice = torch.randint(0, 3, (Md, 1, 1, 1, 1), device=device)
        dilated = torch.where(k_choice == 0, d0, torch.where(k_choice == 1, d1, d2))

        y0_lo, y0_hi = max(1, int(0.10 * H)), max(2, int(0.32 * H))
        bh_lo, bh_hi = max(4, int(0.28 * H)), max(5, int(0.56 * H))
        y0 = torch.randint(y0_lo, y0_hi + 1, (Md, 1, 1, 1, 1), device=device)
        bh = torch.randint(bh_lo, bh_hi + 1, (Md, 1, 1, 1, 1), device=device)
        y1 = (y0 + bh).clamp(max=max(y0_hi + 1, H - max(4, int(0.08 * H))))
        band = (y_coords >= y0) & (y_coords < y1)
        out[dil_idx] = torch.where(band, dilated, out[dil_idx])

    if ero_idx.numel() > 0:
        Me = ero_idx.numel()
        sub = out[ero_idx].reshape(Me * T, C, H, W)
        eroded = (-F.max_pool2d(-sub, kernel_size=(1, 3), stride=1, padding=(0, 1))).view(Me, T, C, H, W)

        y0_lo, y0_hi = max(1, int(0.10 * H)), max(2, int(0.35 * H))
        bh_lo, bh_hi = max(4, int(0.25 * H)), max(5, int(0.55 * H))
        y0 = torch.randint(y0_lo, y0_hi + 1, (Me, 1, 1, 1, 1), device=device)
        bh = torch.randint(bh_lo, bh_hi + 1, (Me, 1, 1, 1, 1), device=device)
        y1 = (y0 + bh).clamp(max=max(y0_hi + 1, H - max(4, int(0.08 * H))))
        band = (y_coords >= y0) & (y_coords < y1)
        out[ero_idx] = torch.where(band, eroded, out[ero_idx])

    return out


def _random_erasing(
    x_5d: torch.Tensor,
    p: float = 0.5,
    area_range: tuple = (0.05, 0.25),
    ratio_range: tuple = (0.3, 3.3),
) -> torch.Tensor:
    """
    Clip-Consistent Random Erasing:
    Xoa trang (0.0) cung mot vung chu nhat tren suot T frame. Tam vung xoa duoc uu tien
    nam trong vung co the (x in [22%..78%] W, y in [8%..92%] H) de tranh xoa vao nen den.
    """
    B, _, _, H, W = x_5d.shape
    device = x_5d.device
    apply = torch.rand(B, device=device) < p
    if not apply.any():
        return x_5d

    area = (H * W) * torch.empty(B, device=device).uniform_(area_range[0], area_range[1])
    log_lo, log_hi = math.log(ratio_range[0]), math.log(ratio_range[1])
    ratio = torch.exp(torch.empty(B, device=device).uniform_(log_lo, log_hi))

    eh = torch.sqrt(area * ratio).round().long().clamp(4, max(4, int(0.65 * H)))
    ew = torch.sqrt(area / ratio).round().long().clamp(4, max(4, int(0.65 * W)))

    cy_lo, cy_hi = max(0, int(0.08 * H)), max(1, int(0.92 * H))
    cx_lo, cx_hi = max(0, int(0.22 * W)), max(1, int(0.78 * W))
    cy = torch.randint(cy_lo, cy_hi + 1, (B,), device=device)
    cx = torch.randint(cx_lo, cx_hi + 1, (B,), device=device)

    y1 = (cy - eh // 2).clamp(0, H - 1)
    y2 = (y1 + eh).clamp(1, H)
    x1 = (cx - ew // 2).clamp(0, W - 1)
    x2 = (x1 + ew).clamp(1, W)

    ys = torch.arange(H, device=device).view(1, 1, 1, H, 1)
    xs = torch.arange(W, device=device).view(1, 1, 1, 1, W)
    erase_mask = (
        apply.view(B, 1, 1, 1, 1)
        & (ys >= y1.view(B, 1, 1, 1, 1))
        & (ys < y2.view(B, 1, 1, 1, 1))
        & (xs >= x1.view(B, 1, 1, 1, 1))
        & (xs < x2.view(B, 1, 1, 1, 1))
    )
    return x_5d.masked_fill(erase_mask, 0.0)


def _random_torso_band_drop(
    x_5d: torch.Tensor,
    p: float = 0.25,
) -> torch.Tensor:
    """
    Xoa ngau nhien mot dai ngang vung than/ao khoac (y in [0.18H .. 0.65H], cao 15%-30% H)
    dong nhat tren toan bo T frame, buoc cac dai chan va dau hoc dac trung doc lap.
    """
    B, _, _, H, _ = x_5d.shape
    device = x_5d.device
    apply = torch.rand(B, device=device) < p
    if not apply.any():
        return x_5d

    y0_lo, y0_hi = max(1, int(0.18 * H)), max(2, int(0.45 * H))
    bh_lo, bh_hi = max(3, int(0.15 * H)), max(4, int(0.30 * H))
    y0 = torch.randint(y0_lo, y0_hi + 1, (B,), device=device)
    bh = torch.randint(bh_lo, bh_hi + 1, (B,), device=device)
    y1 = (y0 + bh).clamp(max=max(y0_hi + 1, int(0.68 * H)))

    ys = torch.arange(H, device=device).view(1, 1, 1, H, 1)
    band_mask = (
        apply.view(B, 1, 1, 1, 1)
        & (ys >= y0.view(B, 1, 1, 1, 1))
        & (ys < y1.view(B, 1, 1, 1, 1))
    )
    return x_5d.masked_fill(band_mask, 0.0)


@torch.no_grad()
def augment_gait_batch(x: torch.Tensor, mode: str = "none", ang: torch.Tensor = None):
    """
    Ap dung Spatial Gait Augmentation tren batch tensor [0, 1].
    Ho tro 4D (B, C, H, W) va 5D (B, T, C, H, W).
    Neu ang != None: dao nhan goc ang -> 180 - ang cho cac mau bi flip ngang (0..180)
    va tra ve (out_x, ang_out); nguoc lai tra ve out_x de tuong thich nguoc 100%.
    """
    if mode == "none" or not mode:
        return (x, ang) if ang is not None else x
    if mode not in AUG_CHOICES:
        raise ValueError(f"Che do aug khong hop le: {mode!r}. Chon trong {AUG_CHOICES}")

    is_seq = (x.dim() == 5)
    if is_seq:
        x_5d = x
    elif x.dim() == 4:
        x_5d = x.unsqueeze(1)
    else:
        raise ValueError(f"augment_gait_batch chi ho tro tensor 4D hoac 5D, nhan {tuple(x.shape)}")

    ang_out = ang
    if mode in ("flip", "full", "fullpart", "coatflip", "coatpartflip"):
        x_5d, flip_mask = _random_hflip(x_5d, p=0.5, return_mask=True)
        if ang_out is not None and flip_mask.any():
            valid_a = flip_mask & (ang_out >= 0) & (ang_out <= 180)
            ang_out = torch.where(valid_a, 180 - ang_out, ang_out)
    if mode in ("base", "flip", "coat", "coatflip", "coatpartflip", "full", "coatpart", "fullpart"):
        x_5d = _random_affine(x_5d, p=0.5, max_deg=6.0, scale_range=(0.92, 1.08), tx_px=4.0, ty_px=2.0)
    if mode in ("coat", "coatflip", "coatpartflip", "full", "coatpart", "fullpart"):
        x_5d = _random_coat_morph(x_5d, p_dil=0.35, p_ero=0.10)
    if mode in ("coatpart", "coatpartflip", "fullpart"):
        x_5d = _random_torso_band_drop(x_5d, p=0.25)
    if mode in ("base", "flip", "coat", "coatflip", "coatpartflip", "full", "coatpart", "fullpart"):
        x_5d = _random_erasing(x_5d, p=0.5, area_range=(0.05, 0.25), ratio_range=(0.3, 3.3))

    x_5d = x_5d.clamp(0.0, 1.0)
    out = x_5d if is_seq else x_5d.squeeze(1)
    return (out, ang_out) if ang is not None else out
