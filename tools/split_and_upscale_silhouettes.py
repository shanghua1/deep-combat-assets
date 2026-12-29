"""Reusable Deep Combat Silhouette Splitter & 8x Real-ESRGAN Super-Resolution Tool.

Usage:
  1) Verify all crops cleanly on a 12x6 QC sheet:
       D:\\python\\python.exe split_and_upscale_silhouettes.py --qc
  2) Run full 8x Real-ESRGAN (RTX GPU) super-resolution + export Transparent & Dark PNGs:
       D:\\python\\python.exe split_and_upscale_silhouettes.py --export
  3) Split & super-resolve ANY single new 3x2 6-pack concept sheet in the future:
       D:\\python\\python.exe split_and_upscale_silhouettes.py --sheet path\\to\\new_sheet.jpg --outdir path\\to\\out --prefix ITEM-14
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw

LIB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(LIB_DIR, "05_可搜索摸金物品_完整原图")
SCRATCH_DIR = os.path.join(LIB_DIR, "_scratch")
SIL_ROOT = os.path.join(LIB_DIR, "06_物品独立超分剪影")
TRANS_ROOT = os.path.join(SIL_ROOT, "01_透明底_PNG")
DARK_ROOT = os.path.join(SIL_ROOT, "02_暗底展示_PNG")

# Target uniform dark studio canvas color for 02_暗底展示_PNG (RGB)
STUDIO_BG_RGB = (24, 28, 35)
OUT_SIZE = 1024

LOOT_SHEETS = [
    ("ITEM-02", "01_工具", "ITEM-02_工具_工业胶带耗材6件套.jpg", [
        "02_01_透明封箱胶带", "02_02_防水丁基强力胶带", "02_03_防静电ESD聚酰亚胺胶带",
        "02_04_蓝色绝缘电工胶带", "02_05_橄榄战术布基胶带", "02_06_白色生料密封带",
    ]),
    ("ITEM-03", "01_工具", "ITEM-03_工具_维修五金手工具6件套.jpg", [
        "03_01_工程羊角锤", "03_02_精密十字螺丝刀", "03_03_绝缘尖嘴钳",
        "03_04_铬钒钢活动扳手", "03_05_重型金属美工刀", "03_06_工业防摔卷尺",
    ]),
    ("ITEM-05", "01_工具", "ITEM-05_工具_进阶电动与精密检修工具6件套.jpg", [
        "05_01_紧凑无绳电钻", "05_02_数字便携万用表", "05_03_温控精密电烙铁",
        "05_04_重型钢制断线钳", "05_05_棘轮套筒收纳盒", "05_06_战术防爆手电筒",
    ]),
    ("ITEM-06", "02_收藏品", "ITEM-06_收藏品_高价值保险柜大金6件套.jpg", [
        "06_01_纯金MC方块趴姿小猫雕像", "06_02_镂空陀飞轮怀表", "06_03_999.9纯金金条",
        "06_04_黄铜烤瓷复古六分仪", "06_05_红宝石袖扣丝绒礼盒", "06_06_研究所创始人纪念徽章",
    ]),
    ("ITEM-07", "03_医疗", "ITEM-07_医疗_医疗针剂与急救注射6件套.jpg", [
        "07_01_战术肾上腺素注射笔", "07_02_带刻度医用注射器针管", "07_03_低温生物血清安瓿瓶",
        "07_04_战术CAT急救止血带", "07_05_无菌注射液西林瓶", "07_06_野战手术缝合包",
    ]),
    ("ITEM-08", "03_医疗", "ITEM-08_医疗_急救包与医院常规耗材6件套.jpg", [
        "08_01_战术IFAK急救包", "08_02_弹性加压急救绷带", "08_03_军用快速止血粉袋",
        "08_04_75%医用酒精消毒喷雾", "08_05_铝塑止痛药板", "08_06_便携指夹血氧仪",
    ]),
    ("ITEM-04", "04_电子", "ITEM-04_电子_电脑与办公常规电子件6件套.jpg", [
        "04_01_加密金属U盘", "04_02_2.5寸SATA固态硬盘", "04_03_M.2_NVMe固态硬盘条",
        "04_04_DDR5散热马甲内存条", "04_05_战术数显移动电源", "04_06_加密存储卡收纳盒",
    ]),
    ("ITEM-09", "04_电子", "ITEM-09_电子_高价值硬件与军规电子6件套.jpg", [
        "09_01_旗舰三风扇独立显卡GPU", "09_02_台式处理器芯片CPU", "09_03_军规加密电路主板PCB",
        "09_04_战术加密对讲机", "09_05_激光光学镜头模块", "09_06_工业高速散热风扇",
    ]),
    ("ITEM-10", "05_能源", "ITEM-10_能源_电池燃料与能源耗材6件套.jpg", [
        "10_01_战术高密度锂电池组", "10_02_工业AA与9V干电池组", "10_03_金属便携汽油桶",
        "10_04_高压丙烷燃料气罐", "10_05_军用固态燃料电池芯", "10_06_工业高压超级电容",
    ]),
    ("ITEM-11", "06_家居", "ITEM-11_家居_家居日化与办公杂物6件套.jpg", [
        "11_01_浓缩清洁漂白剂", "11_02_拉丝金属翻盖打火机", "11_03_防毒呼吸过滤滤罐",
        "11_04_不锈钢真空保温杯", "11_05_盒装清洁消毒湿巾", "11_06_牙膏与香皂洗漱套",
    ]),
    ("ITEM-12", "07_食物", "ITEM-12_食物_食品罐头与战地口粮6件套.jpg", [
        "12_01_单兵自热口粮袋MRE", "12_02_经典拉环红烧牛肉罐头", "12_03_高热量巧克力能量棒",
        "12_04_真空压缩饼干砖", "12_05_复古金属薄荷糖盒", "12_06_研究所自热便当盒",
    ]),
    ("ITEM-13", "08_饮料", "ITEM-13_饮料_饮品与战术功能饮料6件套.jpg", [
        "13_01_便携纯净矿泉水瓶", "13_02_战术功能能量饮料罐", "13_03_冰镇罐装黑咖啡",
        "13_04_利乐砖装柑橘果汁盒", "13_05_电解质等渗运动饮料", "13_06_皮革不锈钢随身酒壶",
    ]),
]


def detect_cell_bounds(img_bgr):
    """Detect exact 3x2 frame borders using 1D high-pass line-peak detection
    (immune to bright 3D props inside cells)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # High-pass line response along vertical & horizontal axes
    # A thin bright grid border spikes sharply relative to its +/-3px neighbors!
    v_med = np.median(gray[int(h * 0.14):int(h * 0.94), :], axis=0)
    h_med = np.median(gray[:, int(w * 0.04):int(w * 0.96)], axis=1)

    def line_score(prof):
        smooth = cv2.GaussianBlur(prof.reshape(1, -1), (11, 1), 0).ravel()
        return prof - smooth

    vs = line_score(v_med)
    hs = line_score(h_med)

    def pick(score, target, rad=10):
        lo = max(0, int(target - rad))
        hi = min(len(score), int(target + rad + 1))
        return lo + int(np.argmax(score[lo:hi]))

    # Scale targets proportionally to image resolution (calibrated for 1344x756)
    sx, sy = w / 1344.0, h / 756.0
    x_l0 = pick(vs, 18 * sx, 10)
    x_r0 = pick(vs, 444 * sx, 10)
    x_l1 = pick(vs, 456 * sx, 10)
    x_r1 = pick(vs, 886 * sx, 10)
    x_l2 = pick(vs, 898 * sx, 10)
    x_r2 = pick(vs, 1326 * sx, 10)

    y_t0 = pick(hs, 76 * sy, 10)
    y_b0 = pick(hs, 401 * sy, 10)
    y_t1 = pick(hs, 413 * sy, 10)
    y_b1 = pick(hs, 737 * sy, 10)

    return [(x_l0, x_r0), (x_l1, x_r1), (x_l2, x_r2)], [(y_t0, y_b0), (y_t1, y_b1)]


def estimate_local_studio_bg(roi_bgr):
    """Robustly estimate clean neutral dark-slate studio background inside the lower-right ROI.
    Uses only low-saturation, low-gradient studio floor pixels so glowing 3D props never distort it."""
    rh, rw = roi_bgr.shape[:2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    # Studio dark slate floor is strictly neutral (sat < 42), dark-mid (gray 20..56), low edge (grad < 18)
    valid = (sat < 42) & (gray >= 18) & (gray <= 56) & (grad < 18)
    bg_bgr = np.zeros((rh, rw, 3), dtype=np.float32)

    pts_y, pts_x = np.where(valid)
    if len(pts_x) > 150:
        # Clean linear plane (never crazy quadratic overshoot!)
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        A = np.column_stack([pts_x.astype(np.float32), pts_y.astype(np.float32), np.ones(len(pts_x), dtype=np.float32)])
        for c in range(3):
            vals = roi_bgr[pts_y, pts_x, c].astype(np.float32)
            # Robust trim around median
            med = np.median(vals)
            keep = np.abs(vals - med) < 18
            if keep.sum() > 80:
                coef, _, _, _ = np.linalg.lstsq(A[keep], vals[keep], rcond=None)
                plane = coef[0] * xx + coef[1] * yy + coef[2]
                bg_bgr[:, :, c] = np.clip(plane, 16, 68)
            else:
                bg_bgr[:, :, c] = med
    else:
        for c in range(3):
            bg_bgr[:, :, c] = float(np.percentile(roi_bgr[:, :, c], 35))
    return bg_bgr


def strip_decorative_frame_box(sil_mask, roi_bgr, bg_bgr):
    """Remove thin 1-3px rectangular decorative box frame drawn around silhouettes (e.g., ITEM-05)."""
    h, w = sil_mask.shape
    ys, xs = np.where(sil_mask > 0)
    if len(xs) < 40:
        return sil_mask, roi_bgr
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw < 40 or bh < 35:
        return sil_mask, roi_bgr

    top_cov = (sil_mask[y0:min(h, y0 + 3), x0:x1 + 1] > 0).any(axis=0).mean()
    bot_cov = (sil_mask[max(0, y1 - 2):y1 + 1, x0:x1 + 1] > 0).any(axis=0).mean()
    left_cov = (sil_mask[y0:y1 + 1, x0:min(w, x0 + 3)] > 0).any(axis=1).mean()
    right_cov = (sil_mask[y0:y1 + 1, max(0, x1 - 2):x1 + 1] > 0).any(axis=1).mean()

    if top_cov > 0.72 and left_cov > 0.72 and (bot_cov > 0.40 or right_cov > 0.40):
        inner_top = (sil_mask[min(h - 1, y0 + 4):min(h, y0 + 7), x0 + 4:max(x0 + 5, x1 - 3)] > 0).mean()
        inner_left = (sil_mask[y0 + 4:max(y0 + 5, y1 - 3), min(w - 1, x0 + 4):min(w, x0 + 7)] > 0).mean()
        # Only strip if there is a real solid icon floating INSIDE the outer frame (protects hollow wireframe icons like ITEM-04-6!)
        core = sil_mask[min(h - 1, y0 + 8):max(y0 + 9, y1 - 7), min(w - 1, x0 + 8):max(x0 + 9, x1 - 7)]
        core_fill = (core > 0).mean() if core.size > 0 else 0.0
        if inner_top < 0.30 and inner_left < 0.30 and core_fill > 0.14:
            out_mask = sil_mask.copy()
            out_bgr = roi_bgr.copy()
            ring = np.zeros_like(sil_mask)
            ring[y0:min(h, y0 + 5), x0:x1 + 1] = 255
            ring[max(0, y1 - 4):y1 + 1, x0:x1 + 1] = 255
            ring[y0:y1 + 1, x0:min(w, x0 + 5)] = 255
            ring[y0:y1 + 1, max(0, x1 - 4):x1 + 1] = 255
            out_mask[ring > 0] = 0
            out_bgr[ring > 0] = np.clip(bg_bgr[ring > 0], 0, 255).astype(np.uint8)
            return out_mask, out_bgr
    return sil_mask, roi_bgr


# Optional tight (width, height) ROI caps from bottom-right cell corner for items where the
# 3D hero prop's loose cables/shadows or background grid lines sit very close to the silhouette.
TIGHT_ROI_HINTS = {
    "ITEM-02-3": (122, 86),
    "ITEM-05-2": (105, 102),
    "ITEM-05-3": (148, 72),
    "ITEM-05-5": (118, 86),
    "ITEM-06-1": (118, 74),
    "ITEM-07-3": (140, 72),
    "ITEM-08-6": (105, 72),
    "ITEM-09-1": (162, 68),
    "ITEM-09-6": (92, 90),
    "ITEM-10-2": (112, 92),
    "ITEM-12-2": (86, 102),
    "ITEM-12-4": (136, 74),
    "ITEM-13-3": (86, 94),
    "ITEM-13-4": (94, 112),
    "ITEM-13-6": (94, 102),
}


def extract_silhouette_v3(img_bgr, cell_box, item_key=None):
    """Surgical lower-right silhouette extractor:
    - Searches a generous 238x152 bottom-right ROI (or tight hint if specified) inset 4px inside cell border.
    - Robustly removes faint decorative background grid lines (like ITEM-02 & ITEM-13).
    - Separates silhouette cleanly from any 3D hero prop touching top/left edge of the ROI.
    - Preserves multi-piece silhouettes (tape pairs, batteries, toothpaste+soap, syringe ruler ticks).
    """
    x0, y0, x1, y1 = cell_box
    # Strict 4px inset clears the 2px outer cell frame without clipping any silhouette!
    rx1 = x1 - (10 if item_key == "ITEM-12-2" else 4)
    ry1 = y1 - 4
    roi_w, roi_h = TIGHT_ROI_HINTS.get(item_key, (238, 152))
    rx0 = max(x0 + 16, rx1 - roi_w)
    ry0 = max(y0 + 44, ry1 - roi_h)

    roi = img_bgr[ry0:ry1, rx0:rx1].copy()
    rh, rw = roi.shape[:2]

    bg_bgr = estimate_local_studio_bg(roi)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_bg = cv2.cvtColor(np.clip(bg_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

    signed = gray - gray_bg
    diff_color = np.linalg.norm(roi.astype(np.float32) - bg_bgr, axis=2)

    # Crisp edges for dark ink outlines
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx * gx + gy * gy)

    # Suppress darker floor vignette & blurry cast shadows!
    # Silhouettes are ALWAYS brighter than the local dark studio floor (signed > 16)
    # OR vividly colored (chroma diff > 24 while not deep dark shadow) OR crisp local ink edge!
    # NEVER allow darker studio vignette corners (signed < -6) to become foreground!
    roi_f = roi.astype(np.float32)
    # Chromatic difference (immune to luminance vignette!)
    roi_zero = roi_f - roi_f.mean(axis=2, keepdims=True)
    bg_zero = bg_bgr - bg_bgr.mean(axis=2, keepdims=True)
    chroma_diff = np.linalg.norm(roi_zero - bg_zero, axis=2)

    fg = (signed > 16.5) | ((chroma_diff > 18.0) & (signed > -8.0)) | ((edge_mag > 48.0) & (signed > 4.0))
    fg_u8 = fg.astype(np.uint8) * 255

    # Suppress strictly full-span 1-2px decorative background grid lines (>72% of ROI span)
    # so fine wireframe icons (ITEM-04-6) and measurement rulers (ITEM-07) stay 100% intact!
    for y in range(2, rh - 2):
        thin_h = (fg_u8[y, :] > 0) & (fg_u8[y - 2, :] == 0) & (fg_u8[y + 2, :] == 0)
        if thin_h.sum() > rw * 0.72:
            fg_u8[y, thin_h] = 0
    for x in range(2, rw - 2):
        thin_v = (fg_u8[:, x] > 0) & (fg_u8[:, x - 2] == 0) & (fg_u8[:, x + 2] == 0)
        if thin_v.sum() > rh * 0.72:
            fg_u8[thin_v, x] = 0

    # Also on tight hints (like ITEM-13-3/4/6), remove 2px wide faint vertical grid lines with low brightness
    if item_key and item_key.startswith("ITEM-13"):
        fg_u8 = ((signed > 26.0).astype(np.uint8) * 255)
        # Also remove the bottom-right corner tiny '+' cross tick on ITEM-13
        fg_u8[rh - 14:rh, :] = np.where(fg_u8[rh - 14:rh, :] > 0, fg_u8[rh - 14:rh, :], 0)

    fg_u8[-2:, :] = 0
    fg_u8[:, -2:] = 0

    # Slight 3x3 close to bridge 1px wireframe/outline breaks inside a single icon
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_conn = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k3)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_conn, connectivity=8)

    hero_mask = np.zeros((rh, rw), dtype=np.uint8)
    cands = []

    for lab in range(1, num_labels):
        lx, ly, lw, lh, area = stats[lab]
        cx, cy = centroids[lab]
        if area < 5:
            continue
        # Reject decorative corner L-bracket / crosshair ticks strictly hugging the bottom-right 16x16 corner
        if area < 80 and (lx >= rw - 18 and ly >= rh - 18) and (lx + lw >= rw - 5 or ly + lh >= rh - 5):
            continue
        # Reject tiny '+' crosshair marks on ITEM-13 (area < 30, size <= 11x11, near bottom/left edge)
        if area < 35 and lw <= 12 and lh <= 12 and (ly >= rh - 16 or lx <= 16):
            continue
        # Reject faint long full-span grid lines & stray vertical border whiskers near far right edge
        if (lw > rw * 0.78 and lh <= 4) or (lh > rh * 0.78 and lw <= 4):
            continue
        if lw <= 3 and lh >= 38 and (lx + lw >= rw - 14):
            continue

        # Any component touching the TOP (ly <= 2) or LEFT (lx <= 2) edge of this generous 238x152 ROI
        # is part of the 3D hero prop! (We verified on tricky_16_inspect.png that EVERY silhouette is
        # strictly detached from the top and left edges of this 238x152 box!)
        touches_top = (ly <= 2)
        touches_left = (lx <= 2)
        if touches_top or touches_left:
            hero_mask[labels == lab] = 255
        else:
            cands.append((lab, lx, ly, lw, lh, area, cx, cy))

    kept_mask = np.zeros((rh, rw), dtype=np.uint8)
    if cands:
        # Primary anchor: largest component in the right/bottom portion of the ROI
        # Prefer components whose centroid is inside right 75% and bottom 75%
        br_cands = [c for c in cands if c[6] > rw * 0.25 and c[7] > rh * 0.25]
        if not br_cands:
            br_cands = cands
        anchor = max(br_cands, key=lambda c: c[5])
        ax0, ay0, ax1, ay1 = anchor[1], anchor[2], anchor[1] + anchor[3], anchor[2] + anchor[4]
        kept_mask[labels == anchor[0]] = 255

        # Attach companion parts belonging to the same silhouette (e.g., tape circle + side bar,
        # USB top + side, AA + 9V batteries, toothpaste + soap, syringe + ruler ticks)
        changed = True
        while changed:
            changed = False
            for c in cands:
                lab, lx, ly, lw, lh, area, cx, cy = c
                ys_l, xs_l = np.where(labels == lab)
                if kept_mask[ys_l[0], xs_l[0]] > 0:
                    continue
                dx = max(0, max(ax0 - (lx + lw), lx - ax1))
                dy = max(0, max(ay0 - (ly + lh), ly - ay1))
                # Companion parts sit within <= 36px horizontally & <= 18px vertically
                if dx <= 36 and dy <= 18:
                    # Reject tiny disconnected dust far from icon
                    if area < 10 and (dx > 12 or dy > 12):
                        continue
                    # Reject upper-left floating hero fragments sitting well above the anchor
                    if (ly + lh) < ay0 - 6 and area > 25:
                        continue
                    kept_mask[labels == lab] = 255
                    ax0 = min(ax0, lx)
                    ay0 = min(ay0, ly)
                    ax1 = max(ax1, lx + lw)
                    ay1 = max(ay1, ly + lh)
                    changed = True

    # Strip thin rectangular outer decorative box (ITEM-05)
    kept_mask, roi = strip_decorative_frame_box(kept_mask, roi, bg_bgr)

    # Also remove any tiny leftover border-box fragments or corner ticks strictly outside the main body
    ys, xs = np.where(kept_mask > 0)
    if len(xs) == 0:
        bx0, by0, bx1, by1 = max(0, rw - 100), max(0, rh - 100), rw - 2, rh - 2
    else:
        pad = 10
        bx0 = max(0, int(xs.min()) - pad)
        by0 = max(0, int(ys.min()) - pad)
        bx1 = min(rw, int(xs.max()) + pad + 1)
        by1 = min(rh, int(ys.max()) + pad + 1)

    # Build clean isolated image with uniform smooth dark studio floor around the silhouette
    # Dilate kept_mask by 4px to preserve 100% of original anti-aliased strokes & fine dark outlines!
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    safe_halo = cv2.dilate(kept_mask, k9, iterations=1)
    hero_dil = cv2.dilate(hero_mask, k7, iterations=1)

    # Flat uniform studio background matching the median of bg_bgr (super clean for Real-ESRGAN!)
    flat_bg = np.median(bg_bgr.reshape(-1, 3), axis=0)
    # Gently shift pixels inside safe_halo so local background matches flat_bg seamlessly
    shift = flat_bg.reshape(1, 1, 3) - bg_bgr
    roi_norm = np.clip(roi.astype(np.float32) + shift, 0, 255).astype(np.uint8)

    # Smooth feather mask around safe_halo so transition to flat_bg is silky smooth
    feather = cv2.GaussianBlur(safe_halo.astype(np.float32) / 255.0, (5, 5), 0)
    feather[hero_dil > 0] = 0.0
    feather = feather[:, :, None]

    clean_roi = (roi_norm.astype(np.float32) * feather + flat_bg.reshape(1, 1, 3) * (1.0 - feather))
    clean_roi = np.clip(clean_roi, 0, 255).astype(np.uint8)

    crop_bgr = clean_roi[by0:by1, bx0:bx1]
    return crop_bgr, flat_bg, (rx0 + bx0, ry0 + by0, rx0 + bx1, ry0 + by1)


def make_transparent_and_dark_1024(up_rgb, flat_bg_rgb):
    """Given an 8x Real-ESRGAN super-resolved RGB icon on uniform flat_bg_rgb:
    1) Cleanly compute subpixel anti-aliased RGBA alpha matte (flood-filled from exterior
       AND cleanly punching enclosed background holes like inside tape rings / watch rings / pliers,
       while STRICTLY protecting dark icon ink outlines!).
    2) Center cleanly onto 1024x1024 transparent RGBA PNG and 1024x1024 uniform dark studio PNG.
    """
    h, w = up_rgb.shape[:2]
    # Re-estimate exact background RGB from the 8px outer border of the upscaled image
    border = np.concatenate([
        up_rgb[:6, :, :].reshape(-1, 3),
        up_rgb[-6:, :, :].reshape(-1, 3),
        up_rgb[:, :6, :].reshape(-1, 3),
        up_rgb[:, -6:, :].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(border, axis=0).astype(np.float32)

    # Color distance from exact upscaled uniform studio backdrop
    diff = np.linalg.norm(up_rgb.astype(np.float32) - bg_rgb.reshape(1, 1, 3), axis=2)

    # Identify pixels very close to the exact backdrop color (exterior + interior holes like tape core!)
    # Note: dark ink outlines are DARKER than studio gray (~5..18 vs studio ~35..44 -> diff >= 18..28!),
    # while light fills are BRIGHTER (diff >= 35..160!). So diff < 12.5 cleanly selects PURE backdrop!
    bg_cand = (diff < 12.5).astype(np.uint8)

    # Remove tiny isolated specks inside dark fills (holes must be >= 60px at 8x res OR touching outer border)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bg_cand, connectivity=4)
    true_bg = np.zeros((h, w), dtype=np.uint8)
    for lab in range(1, num_l):
        lx, ly, lw, lh, area = stats[lab]
        touches_border = (lx == 0 or ly == 0 or lx + lw >= w or ly + lh >= h)
        # Keep exterior background + genuine interior cutouts (like tape center hole, scissor/pliers rings, watch loop)
        if touches_border or area >= 220:
            true_bg[labels == lab] = 255

    # Compute smooth anti-aliased alpha along the 1-2px boundary between true_bg and icon
    # Distance transform from foreground into true_bg and soft color-distance ramp along boundary
    fg_bin = (true_bg == 0).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    boundary_band = cv2.dilate(fg_bin, k3, iterations=1) & (1 - cv2.erode(fg_bin, k3, iterations=1))

    alpha = fg_bin.astype(np.float32)
    # Soft subpixel ramp on boundary band using color distance [6.0 .. 18.0] -> [0.0 .. 1.0]
    ramp = np.clip((diff - 6.0) / 12.0, 0.0, 1.0)
    alpha = np.where(boundary_band > 0, ramp, alpha)
    # Ultra-light 3x3 Gaussian polish on alpha edges for silky smoothness
    alpha_soft = cv2.GaussianBlur(alpha, (3, 3), 0.6)
    alpha = np.where(boundary_band > 0, alpha_soft, alpha)
    alpha_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    # Decontaminate edge RGB slightly where semi-transparent so no dark halo appears on light UI backgrounds
    fg_rgb = up_rgb.astype(np.float32)
    a_safe = np.maximum(alpha, 0.15)[:, :, None]
    decon = (fg_rgb - bg_rgb.reshape(1, 1, 3) * (1.0 - alpha[:, :, None])) / a_safe
    out_rgb = np.where((alpha[:, :, None] > 0.05) & (alpha[:, :, None] < 0.95), np.clip(decon, 0, 255), fg_rgb).astype(np.uint8)

    rgba = np.dstack([out_rgb, alpha_u8])

    # Tightly crop to actual non-transparent content bounding box
    ys, xs = np.where(alpha_u8 > 12)
    if len(xs) > 0:
        rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Fit cleanly centered inside 1024x1024 with generous ~11% margin (max content span = 800px)
    pil_rgba = Image.fromarray(rgba, mode="RGBA")
    max_span = int(OUT_SIZE * 0.78)  # 798px inside 1024x1024
    scale = min(max_span / max(1, pil_rgba.width), max_span / max(1, pil_rgba.height))
    new_w = max(1, int(round(pil_rgba.width * scale)))
    new_h = max(1, int(round(pil_rgba.height * scale)))
    pil_resized = pil_rgba.resize((new_w, new_h), Image.LANCZOS)

    canvas_trans = Image.new("RGBA", (OUT_SIZE, OUT_SIZE), (0, 0, 0, 0))
    ox = (OUT_SIZE - new_w) // 2
    oy = (OUT_SIZE - new_h) // 2
    canvas_trans.paste(pil_resized, (ox, oy), pil_resized)

    canvas_dark = Image.new("RGBA", (OUT_SIZE, OUT_SIZE), STUDIO_BG_RGB + (255,))
    canvas_dark.alpha_composite(canvas_trans)
    return canvas_trans, canvas_dark.convert("RGB")


def run_qc():
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    cell_w, cell_h = 220, 140
    mosaic = Image.new("RGB", (6 * cell_w, 12 * cell_h), (12, 15, 20))
    draw = ImageDraw.Draw(mosaic)

    for r_idx, (sheet_id, cat_dir, fname, item_names) in enumerate(LOOT_SHEETS):
        path = os.path.join(SRC_DIR, fname)
        img_bgr = cv2.imread(path)
        cols, rows = detect_cell_bounds(img_bgr)
        for c_idx in range(6):
            col, row = c_idx % 3, c_idx // 3
            cx0, cx1 = cols[col]
            cy0, cy1 = rows[row]
            crop_bgr, _, _ = extract_silhouette_v3(img_bgr, (cx0, cy0, cx1, cy1), item_key=f"{sheet_id}-{c_idx+1}")
            pil_crop = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            thumb = pil_crop.copy()
            thumb.thumbnail((cell_w - 16, cell_h - 24), Image.LANCZOS)
            ox = c_idx * cell_w + (cell_w - thumb.width) // 2
            oy = r_idx * cell_h + 18 + (cell_h - 20 - thumb.height) // 2
            mosaic.paste(thumb, (ox, oy))
            draw.rectangle([c_idx * cell_w + 1, r_idx * cell_h + 1, (c_idx + 1) * cell_w - 2, (r_idx + 1) * cell_h - 2], outline=(55, 65, 80))
            draw.text((c_idx * cell_w + 6, r_idx * cell_h + 3), f"{sheet_id}-{c_idx+1} ({pil_crop.width}x{pil_crop.height})", fill=(210, 220, 235))

    qc_path = os.path.join(SCRATCH_DIR, "qc_72_silhouettes_raw_v3.png")
    mosaic.save(qc_path)
    print(f"Saved V3 72-icon QC sheet: {qc_path}")


def run_export():
    from realesrgan_ncnn_py import Realesrgan
    print("Loading Real-ESRGAN models on RTX GPU (x4plus-anime + animevideov3-x2, TTA=True)...")
    up4 = Realesrgan(gpuid=0, tta_mode=True, model=3)  # realesrgan-x4plus-anime (4x)
    up2 = Realesrgan(gpuid=0, tta_mode=True, model=0)  # realesr-animevideov3-x2 (2x -> 8x total!)

    os.makedirs(TRANS_ROOT, exist_ok=True)
    os.makedirs(DARK_ROOT, exist_ok=True)

    # Also build a crisp high-res 72-item showcase grid (12x6 cells of 260x260)
    cell_sz = 260
    showcase = Image.new("RGB", (6 * cell_sz, 12 * cell_sz), STUDIO_BG_RGB)
    draw = ImageDraw.Draw(showcase)

    count = 0
    for r_idx, (sheet_id, cat_dir, fname, item_names) in enumerate(LOOT_SHEETS):
        path = os.path.join(SRC_DIR, fname)
        img_bgr = cv2.imread(path)
        cols, rows = detect_cell_bounds(img_bgr)

        t_dir = os.path.join(TRANS_ROOT, cat_dir)
        d_dir = os.path.join(DARK_ROOT, cat_dir)
        os.makedirs(t_dir, exist_ok=True)
        os.makedirs(d_dir, exist_ok=True)

        for c_idx in range(6):
            col, row = c_idx % 3, c_idx // 3
            cx0, cx1 = cols[col]
            cy0, cy1 = rows[row]
            crop_bgr, flat_bg_bgr, _ = extract_silhouette_v3(img_bgr, (cx0, cy0, cx1, cy1), item_key=f"{sheet_id}-{c_idx+1}")

            # Add clean 12px uniform margin before Real-ESRGAN so neural net never sees border artifacts
            pad = 12
            bg_u8 = np.clip(flat_bg_bgr, 0, 255).astype(np.uint8)
            padded = cv2.copyMakeBorder(crop_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=tuple(int(v) for v in bg_u8))
            pil_in = Image.fromarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))

            # Two-stage neural 8x super-resolution!
            pil_4x = up4.process_pil(pil_in)
            pil_8x = up2.process_pil(pil_4x)

            up_rgb = np.array(pil_8x)
            flat_bg_rgb = (float(bg_u8[2]), float(bg_u8[1]), float(bg_u8[0]))
            im_trans, im_dark = make_transparent_and_dark_1024(up_rgb, flat_bg_rgb)

            base_name = item_names[c_idx]
            im_trans.save(os.path.join(t_dir, f"{base_name}_剪影_透明底.png"), compress_level=6)
            im_dark.save(os.path.join(d_dir, f"{base_name}_剪影_暗底.png"), compress_level=6)

            # Paste into master showcase
            thumb = im_dark.resize((cell_sz - 12, cell_sz - 24), Image.LANCZOS)
            showcase.paste(thumb, (c_idx * cell_sz + 6, r_idx * cell_sz + 20))
            draw.rectangle([c_idx * cell_sz, r_idx * cell_sz, (c_idx + 1) * cell_sz - 1, (r_idx + 1) * cell_sz - 1], outline=(50, 58, 72))
            draw.text((c_idx * cell_sz + 8, r_idx * cell_sz + 4), f"{sheet_id}-{c_idx+1}", fill=(190, 202, 220))
            count += 1
        print(f"Completed {sheet_id} ({count}/72)")

    showcase_path = os.path.join(SIL_ROOT, "剪影总览图_72件合集.png")
    showcase.save(showcase_path, compress_level=6)
    # Also copy showcase to artifact dir so we can visually inspect & embed it if needed!
    showcase.save(os.path.join(SCRATCH_DIR, "showcase_72_upscaled.png"), compress_level=6)
    print(f"ALL {count}/72 super-resolved silhouettes exported to: {SIL_ROOT}")


def run_single_sheet(sheet_path, out_dir, prefix="ITEM"):
    """Reusable helper for future 3x2 6-pack concept sheets."""
    from realesrgan_ncnn_py import Realesrgan
    up4 = Realesrgan(gpuid=0, tta_mode=True, model=3)
    up2 = Realesrgan(gpuid=0, tta_mode=True, model=0)
    img_bgr = cv2.imread(sheet_path)
    cols, rows = detect_cell_bounds(img_bgr)
    t_dir = os.path.join(out_dir, "透明底_PNG")
    d_dir = os.path.join(out_dir, "暗底展示_PNG")
    os.makedirs(t_dir, exist_ok=True)
    os.makedirs(d_dir, exist_ok=True)
    for c_idx in range(6):
        col, row = c_idx % 3, c_idx // 3
        crop_bgr, flat_bg_bgr, _ = extract_silhouette_v3(img_bgr, (cols[col][0], rows[row][0], cols[col][1], rows[row][1]))
        bg_u8 = np.clip(flat_bg_bgr, 0, 255).astype(np.uint8)
        padded = cv2.copyMakeBorder(crop_bgr, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=tuple(int(v) for v in bg_u8))
        pil_8x = up2.process_pil(up4.process_pil(Image.fromarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))))
        im_trans, im_dark = make_transparent_and_dark_1024(np.array(pil_8x), (float(bg_u8[2]), float(bg_u8[1]), float(bg_u8[0])))
        im_trans.save(os.path.join(t_dir, f"{prefix}_{c_idx+1:02d}_剪影_透明底.png"))
        im_dark.save(os.path.join(d_dir, f"{prefix}_{c_idx+1:02d}_剪影_暗底.png"))
    print(f"Exported 6 super-resolved silhouettes to: {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--sheet", type=str, default=None)
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--prefix", type=str, default="ITEM")
    args = ap.parse_args()
    if args.sheet:
        run_single_sheet(args.sheet, args.outdir or os.path.dirname(args.sheet), args.prefix)
    elif args.export:
        run_export()
    else:
        run_qc()
