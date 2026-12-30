import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_labpbr_36_library import (
    ARTIFACT_DIR,
    REPO_DIR,
    OUT_PACK_DIR,
    value_noise_periodic,
    fbm_periodic,
    anisotropic_brush,
    voronoi_periodic,
    height_to_labpbr_normal,
    pack_rgba,
    make_coords,
    audit_pair,
    render_shader_ball_thumbnail,
)


def build_arch_36(size: int = 256):
    u, v = make_coords(size)
    n1 = fbm_periodic(u, v, 4, 4, seed=3101)
    n2 = fbm_periodic(u, v, 8, 4, seed=3202)
    n3 = fbm_periodic(u, v, 16, 3, seed=3303)
    n_hi = value_noise_periodic(u, v, 64, seed=3404)
    brush_h = anisotropic_brush(u, v, 3, 112, seed=3505)
    brush_v = anisotropic_brush(v, u, 3, 112, seed=3606)
    seam = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    seam_x = np.minimum(u, 1.0 - u)
    bevel = np.clip(seam / 0.024, 0.0, 1.0)

    results = []

    def add_mat(cat_folder, mat_id, zh_name, en_name, albedo, height, n_str, ao_str, s_r, s_g, s_b, s_a=None, summary=""):
        if np.isscalar(s_r):
            s_r = np.full_like(u, float(s_r))
        if np.isscalar(s_g):
            s_g = np.full_like(u, float(s_g))
        if np.isscalar(s_b):
            s_b = np.full_like(u, float(s_b))
        if s_a is None:
            s_a = np.full_like(u, 255.0)
        elif np.isscalar(s_a):
            s_a = np.full_like(u, float(s_a))

        if float(s_r.max() - s_r.min()) < 6.0:
            s_r = np.clip(s_r + (n3 - 0.5) * 8.0, 2.0, 254.0)

        # Scale normal gradient relative to 256 baseline so multi-res exports keep identical slope!
        res_scale = float(size) / 256.0
        n_map = height_to_labpbr_normal(height, strength=n_str * res_scale, ao_strength=ao_str)
        s_map = pack_rgba(s_r, s_g, s_b, s_a)
        results.append(
            {
                "folder": cat_folder,
                "id": mat_id,
                "zh": zh_name,
                "en": en_name,
                "albedo": albedo,
                "normal": n_map,
                "specular": s_map,
                "summary": summary,
            }
        )

    # --------------------------------------------------------------------------
    # SERIES 13: CORRIDOR WAINSCOTING, SECTOR BANDS & SERVICE WALLS
    # --------------------------------------------------------------------------
    cat13 = "13_研究所建筑V_走廊墙裙与功能墙"

    # ARC-25: Cleanroom Dual-Bumper Wainscot Corridor Wall
    rail = (v > 0.48) & (v < 0.62)
    skirt = v > 0.86
    v_joint = seam_x < 0.012
    h = np.where(rail, 0.94 + 0.04 * brush_h, np.where(skirt, 0.72, 0.84 - 0.18 * v_joint + 0.04 * n3))
    r25 = np.where(rail, 198.0 + 16 * (brush_h - 0.5), np.where(skirt, 68.0, 241.0 + 5 * (n2 - 0.5) - 34 * v_joint))
    g25 = np.where(rail, 204.0 + 16 * (brush_h - 0.5), np.where(skirt, 73.0, 243.0 + 5 * (n2 - 0.5) - 34 * v_joint))
    b25 = np.where(rail, 210.0 + 16 * (brush_h - 0.5), np.where(skirt, 82.0, 246.0 + 5 * (n2 - 0.5) - 34 * v_joint))
    sr25 = np.where(rail, 206.0 + 12 * (brush_h - 0.5), np.where(skirt, 178.0, 168.0 + 10 * (n3 - 0.5)))
    sg25 = np.where(rail, 230.0, np.where(skirt, 232.0, 11.0))
    add_mat(cat13, "arc_25_corridor_wainscot_wall", "洁净走廊不锈钢防撞护板踢脚墙块", "Cleanroom Wainscot Crash-Rail Wall", pack_rgba(r25, g25, b25), h, 3.0, 0.38, sr25, sg25, 16, summary="横向无限无缝走廊墙 | 丝光白墙 + 中腰316L防撞护板(G:230) + 内凹深灰铝踢脚(G:232)")

    # ARC-26: Bio-Hazard Amber Sector-Band Cleanroom Wall
    band_b = (v > 0.56) & (v < 0.71)
    trim_b = np.abs(np.abs(v - 0.635) - 0.082) < 0.009
    h = 0.86 - 0.10 * band_b + 0.06 * trim_b - 0.16 * v_joint + 0.04 * brush_h * band_b
    r26 = np.where(trim_b, 202.0, np.where(band_b, 232.0 + 16 * (brush_h - 0.5), 241.0 + 5 * (n2 - 0.5)))
    g26 = np.where(trim_b, 206.0, np.where(band_b, 158.0 + 14 * (brush_h - 0.5), 243.0 + 5 * (n2 - 0.5)))
    b26 = np.where(trim_b, 212.0, np.where(band_b, 32.0 + 8 * (brush_h - 0.5), 246.0 + 5 * (n2 - 0.5)))
    sr26 = np.where(trim_b, 210.0, np.where(band_b, 198.0 + 12 * (brush_h - 0.5), 168.0 + 10 * (n3 - 0.5)))
    sg26 = np.where(trim_b, 230.0, np.where(band_b, 255.0, 11.0))
    add_mat(cat13, "arc_26_amber_biosector_wall", "生化实验 B 区琥珀金阳极铝导视白墙", "Bio-Hazard Amber Sector Cleanroom Wall", pack_rgba(r26, g26, b26), h, 2.7, 0.32, sr26, sg26, 16, summary="B区高危生化扇区 | 丝光白墙 + 内凹琥珀金阳极氧化铝导视腰线(R:198/G:255)")

    # ARC-27: Restricted Core Crimson Sector-Band Cleanroom Wall
    r27 = np.where(trim_b, 64.0, np.where(band_b, 202.0 + 18 * (brush_h - 0.5), 241.0 + 5 * (n2 - 0.5)))
    g27 = np.where(trim_b, 68.0, np.where(band_b, 30.0 + 10 * (brush_h - 0.5), 243.0 + 5 * (n2 - 0.5)))
    b27 = np.where(trim_b, 76.0, np.where(band_b, 54.0 + 10 * (brush_h - 0.5), 246.0 + 5 * (n2 - 0.5)))
    sr27 = np.where(trim_b, 184.0, np.where(band_b, 200.0 + 12 * (brush_h - 0.5), 168.0 + 10 * (n3 - 0.5)))
    sg27 = np.where(trim_b, 230.0, np.where(band_b, 255.0, 11.0))
    add_mat(cat13, "arc_27_crimson_coresector_wall", "核心禁区 C 区绯红阳极铝警示白墙", "Restricted Core Crimson Sector Wall", pack_rgba(r27, g27, b27), h, 2.7, 0.32, sr27, sg27, 16, summary="C区核心机密扇区 | 丝光白墙 + 内凹阳极氧化绯红铝禁区腰线(R:200/G:255)")

    # ARC-28: Vertical Fluted Architectural White Composite Wall ('白色长城板')
    fl_x = (u * 12.0) % 1.0
    rib_w = ((fl_x > 0.18) & (fl_x < 0.82)).astype(np.float32)
    smooth_rib = np.clip((0.34 - np.abs(fl_x - 0.5)) / 0.12, 0.0, 1.0)
    h28 = 0.45 + 0.45 * smooth_rib + 0.04 * n3
    c28 = 232.0 + 14.0 * smooth_rib + 5.0 * (n2 - 0.5)
    sr28 = 174.0 + 12.0 * smooth_rib + 8.0 * (n3 - 0.5)
    add_mat(cat13, "arc_28_vertical_fluted_white_wall", "现代竖向凹凸长城板格栅纯白背景墙", "Vertical Fluted White Architectural Wall", pack_rgba(c28, c28 + 2, c28 + 4), h28, 3.8, 0.48, sr28, 11, 22, summary="门厅/电梯厅格栅白墙 | 靠法线与POM高度直接在平面默认方块上凹出立体长城板阴影!")

    # ARC-29: Hygienic Coved LED Wall-Washer Crown Wall Block
    cove_led = v < 0.11
    cove_lip = (v >= 0.11) & (v < 0.15)
    bot_cove = v > 0.90
    h29 = np.where(cove_led, 0.45, np.where(cove_lip, 0.95, np.where(bot_cove, 0.92, 0.84 - 0.14 * v_joint + 0.04 * n3)))
    r29 = np.where(cove_led, 246.0, np.where(cove_lip | bot_cove, 208.0, 241.0 + 5 * (n2 - 0.5)))
    g29 = np.where(cove_led, 250.0, np.where(cove_lip | bot_cove, 213.0, 243.0 + 5 * (n2 - 0.5)))
    b29 = np.where(cove_led, 255.0, np.where(cove_lip | bot_cove, 220.0, 246.0 + 5 * (n2 - 0.5)))
    sr29 = np.where(cove_led, 224.0, np.where(cove_lip | bot_cove, 198.0, 168.0 + 10 * (n3 - 0.5)))
    sg29 = np.where(cove_lip | bot_cove, 232.0, 11.0)
    sa29 = np.where(cove_led, 218.0, 255.0)
    add_mat(cat13, "arc_29_coved_led_crown_wall", "顶槽隐藏洗墙灯带与圆弧阴角洁净墙块", "Coved LED Wall-Washer Crown Wall", pack_rgba(r29, g29, b29), h29, 3.2, 0.36, sr29, sg29, 18, s_a=sa29, summary="天花交界墙块 | 顶部内凹隐藏5500K冷白洗墙灯槽(A:218自发光) + 铝收边条")

    # ARC-30: Flush Magnetic Service-Hatch Cleanroom Wall Block
    hatch_box = (np.abs(np.maximum(np.abs(u - 0.5), np.abs(v - 0.52)) - 0.32) < 0.012)
    latch = (((u - 0.74) ** 2 + (v - 0.44) ** 2 < 0.0009) | ((u - 0.74) ** 2 + (v - 0.60) ** 2 < 0.0009))
    h30 = 0.86 - 0.28 * hatch_box - 0.20 * latch - 0.14 * (seam < 0.012) + 0.04 * n3
    c30 = np.where(latch, 186.0, np.where(hatch_box, 164.0, 241.0 + 5 * (n2 - 0.5)))
    sr30 = np.where(latch, 210.0, np.where(hatch_box, 90.0, 168.0 + 10 * (n3 - 0.5)))
    sg30 = np.where(latch, 230.0, 11.0)
    add_mat(cat13, "arc_30_service_hatch_cleanroom_wall", "嵌入式磁吸暗门检修口模块化白墙块", "Flush Service-Hatch Cleanroom Wall", pack_rgba(c30, c30 + 2, c30 + 4), h30, 3.0, 0.40, sr30, sg30, 18, summary="大片白墙破单调神器 | 平齐暗藏磁吸检修门细缝 + 双不锈钢内六角微锁扣(G:230)")

    # --------------------------------------------------------------------------
    # SERIES 14: WAYFINDING FLOORS, DRAINS & STAIR TREADS
    # --------------------------------------------------------------------------
    cat14 = "14_研究所建筑VI_导视地面与楼梯踏步"

    # ARC-31: White Glazed Floor with Recessed Ice-Cyan LED Guide
    led_strip = np.abs(u - 0.5) < 0.055
    alu_lip = (np.abs(u - 0.5) >= 0.055) & (np.abs(u - 0.5) < 0.072)
    h31 = np.where(led_strip, 0.82, np.where(alu_lip, 0.90, 0.88 - 0.12 * (seam < 0.012) + 0.03 * n1))
    r31 = np.where(led_strip, 172.0, np.where(alu_lip, 202.0, 240.0 + 7 * (n1 - 0.5)))
    g31 = np.where(led_strip, 242.0, np.where(alu_lip, 208.0, 242.0 + 7 * (n1 - 0.5)))
    b31 = np.where(led_strip, 255.0, np.where(alu_lip, 214.0, 246.0 + 7 * (n1 - 0.5)))
    sr31 = np.where(led_strip, 214.0, np.where(alu_lip, 200.0, 232.0 + 6 * (n2 - 0.5)))
    sg31 = np.where(alu_lip, 232.0, 13.0)
    sa31 = np.where(led_strip, 210.0, 255.0)
    add_mat(cat14, "arc_31_led_guide_white_floor", "内嵌冰青发光导流线超白透亮地砖", "White Glazed Floor with Ice-Cyan LED Guide", pack_rgba(r31, g31, b31), h31, 2.2, 0.26, sr31, sg31, 74, s_a=sa31, summary="撤离动线指引地砖 | 超白釉面砖(R:232) + 平齐磨砂亚克力冰青导光带(A:210自发光)")

    # ARC-32: Airlock Recessed Hazard-Chevron Threshold Floor
    in_band = (v > 0.30) & (v < 0.70)
    chev_stripe = (((u + v) * 6.0) % 1.0) < 0.5
    band_trim = np.abs(np.abs(v - 0.5) - 0.21) < 0.014
    h32 = np.where(band_trim, 0.90, np.where(in_band, 0.82 + 0.04 * brush_h, 0.86 - 0.12 * (seam < 0.012) + 0.03 * n2))
    r32 = np.where(band_trim, 196.0, np.where(in_band, np.where(chev_stripe, 224.0, 48.0), 226.0 + 6 * (n1 - 0.5)))
    g32 = np.where(band_trim, 202.0, np.where(in_band, np.where(chev_stripe, 168.0, 52.0), 231.0 + 6 * (n1 - 0.5)))
    b32 = np.where(band_trim, 210.0, np.where(in_band, np.where(chev_stripe, 44.0, 58.0), 236.0 + 6 * (n1 - 0.5)))
    sr32 = np.where(band_trim, 204.0, np.where(in_band, np.where(chev_stripe, 196.0, 148.0), 218.0 + 8 * (n2 - 0.5)))
    sg32 = np.where(band_trim, 230.0, np.where(in_band & chev_stripe, 231.0, 13.0))
    add_mat(cat14, "arc_32_airlock_chevron_threshold", "气闸门嵌平黄铜黑炭精密斜纹警戒地砖", "Airlock Hazard-Chevron Threshold Floor", pack_rgba(r32, g32, b32), h32, 2.5, 0.28, sr32, sg32, 20, summary="气闸门/升降梯缓冲砖 | 冰灰瓷砖内嵌拉丝黄铜金(G:231)与深炭哑光精密警戒斜纹(高级不破旧!)")

    # ARC-33: Modular White Quartz Stair-Tread with Brushed Steel Nosing
    nosing = v < 0.22
    anti_slip = (v > 0.05) & (v < 0.17) & ((((v * 40.0) % 1.0) < 0.45))
    h33 = np.where(anti_slip, 0.72, np.where(nosing, 0.92 + 0.04 * brush_h, 0.86 + 0.05 * n2))
    r33 = np.where(nosing, np.where(anti_slip, 92.0, 202.0 + 14 * (brush_h - 0.5)), 237.0 + 8 * (n2 - 0.5))
    g33 = np.where(nosing, np.where(anti_slip, 96.0, 207.0 + 14 * (brush_h - 0.5)), 239.0 + 8 * (n2 - 0.5))
    b33 = np.where(nosing, np.where(anti_slip, 104.0, 214.0 + 14 * (brush_h - 0.5)), 243.0 + 8 * (n2 - 0.5))
    sr33 = np.where(nosing, np.where(anti_slip, 88.0, 206.0), 218.0 + 10 * (n2 - 0.5))
    sg33 = np.where(nosing & (~anti_slip), 230.0, 14.0)
    add_mat(cat14, "arc_33_quartz_stair_steel_nosing", "无极截断白石英楼梯踏步（嵌拉丝钢防滑沿）", "White Quartz Stair-Tread with Steel Nosing", pack_rgba(r33, g33, b33), h33, 3.0, 0.34, sr33, sg33, 64, summary="专为原版1×1楼梯/半砖设计 | 白石英踏面(R:218) + 前沿双防滑槽316L拉丝不锈钢护角条(G:230)")

    # ARC-34: Decontamination Linear Slot-Drain Porcelain Floor
    grate = (np.abs(v - 0.5) < 0.085)
    slot = (np.abs(np.abs(v - 0.5) - 0.036) < 0.015) & (((u * 12.0) % 1.0) > 0.08)
    h34 = np.where(slot, 0.16, np.where(grate, 0.84 + 0.04 * brush_h, 0.88 - 0.10 * (seam < 0.012) + 0.03 * n1))
    c34 = np.where(slot, 38.0, np.where(grate, 198.0 + 14 * (brush_h - 0.5), 240.0 + 6 * (n1 - 0.5)))
    sr34 = np.where(slot, 32.0, np.where(grate, 204.0, 234.0 + 6 * (n2 - 0.5)))
    sg34 = np.where(grate & (~slot), 230.0, 13.0)
    add_mat(cat14, "arc_34_linear_slot_drain_floor", "洗消间超白瓷砖嵌 316L 线性缝隙排水槽", "Linear Slot-Drain Cleanroom Porcelain Floor", pack_rgba(c34, c34 + 2, c34 + 5), h34, 3.6, 0.48, sr34, sg34, 52, summary="洗消淋浴/生化台地面 | 超白耐酸瓷砖(R:234) + 平齐拉丝不锈钢双缝暗排水槽(G:230)")

    # ARC-35: Mainframe Space-Gray ESD Conductive Vinyl Floor
    speck_hi = (n_hi > 0.78).astype(np.float32)
    speck_lo = (n_hi < 0.18).astype(np.float32)
    weld = seam < 0.012
    h35 = 0.84 - 0.10 * weld + 0.08 * n3
    c35 = np.where(weld, 96.0, 138.0 + 26 * speck_hi - 34 * speck_lo + 8 * (n2 - 0.5))
    sr35 = np.where(weld, 132.0, 172.0 + 14 * (n3 - 0.5))
    add_mat(cat14, "arc_35_spacegray_esd_vinyl_floor", "核心机房深空灰防静电导电微斑地板", "Space-Gray ESD Conductive Vinyl Floor", pack_rgba(c35, c35 + 4, c35 + 9), h35, 2.0, 0.24, sr35, 12, 16, summary="监控中心/AI主机房 | 冷静深空灰导电微斑PVC同质透心地板(R:172, G:12)")

    # ARC-36: Tactile Brushed-Steel Stud Wayfinding White Floor
    sx36 = ((u * 6.0) % 1.0) - 0.5
    sy36 = ((v * 6.0) % 1.0) - 0.5
    stud_r = np.sqrt(sx36 * sx36 + sy36 * sy36)
    stud = (stud_r < 0.20) & (seam > 0.06)
    h36 = np.where(stud, 0.96 - 0.15 * (stud_r / 0.20), 0.84 - 0.10 * (seam < 0.012) + 0.03 * n1)
    c36 = np.where(stud, 204.0 + 16 * (brush_h - 0.5), 240.0 + 6 * (n1 - 0.5))
    sr36 = np.where(stud, 214.0 + 10 * (brush_h - 0.5), 232.0 + 6 * (n2 - 0.5))
    sg36 = np.where(stud, 230.0, 13.0)
    add_mat(cat14, "arc_36_tactile_steel_stud_floor", "电梯厅/楼梯口不锈钢触感定位钉白地砖", "Tactile Brushed-Steel Stud White Floor", pack_rgba(c36, c36 + 2, c36 + 5), h36, 3.4, 0.36, sr36, sg36, 40, summary="电梯口/楼梯口细节砖 | 透亮白瓷大板(R:232)镶嵌6×6阵列316L拉丝钢微凸防滑触感圆钉(G:230)")

    # --------------------------------------------------------------------------
    # SERIES 15: CLEANROOM CEILINGS, SKYLIGHTS, HVAC & HALO LIGHTS
    # --------------------------------------------------------------------------
    cat15 = "15_研究所建筑VII_模块化吊顶与风口照明"

    # ARC-37: ISO-5 Cleanroom HEPA Laminar-Airflow Ceiling Block
    t_grid = seam < 0.055
    mesh_hole = ((((u * 40.0) % 1.0 - 0.5) ** 2 + ((v * 40.0) % 1.0 - 0.5) ** 2) < 0.09) & (~t_grid)
    h37 = np.where(t_grid, 0.94, np.where(mesh_hole, 0.38, 0.82 + 0.04 * brush_h))
    c37 = np.where(t_grid, 240.0, np.where(mesh_hole, 118.0, 208.0 + 10 * (brush_h - 0.5)))
    sr37 = np.where(t_grid, 176.0, np.where(mesh_hole, 64.0, 194.0 + 10 * (brush_h - 0.5)))
    sg37 = np.where(t_grid, 12.0, np.where(mesh_hole, 12.0, 230.0))
    add_mat(cat15, "arc_37_hepa_laminar_ceiling", "百级超净室 HEPA 层流均流孔板送风吊顶", "ISO-5 HEPA Laminar-Airflow Ceiling", pack_rgba(c37, c37 + 2, c37 + 5), h37, 3.2, 0.42, sr37, sg37, 16, summary="核心实验室天花板 | 白铝龙骨外框 + 316L不锈钢微孔层流送风均流网板(G:230)")

    # ARC-38: Linear Slot-Diffuser HVAC & White Ceiling Panel
    slot_vent = ((np.abs(v - 0.24) < 0.048) | (np.abs(v - 0.76) < 0.048)) & (seam_x > 0.08)
    vane = slot_vent & (np.abs(np.abs(v - 0.24) - 0.0) < 0.011) | (slot_vent & (np.abs(v - 0.76) < 0.011))
    h38 = np.where(vane, 0.82, np.where(slot_vent, 0.18, 0.88 - 0.14 * (seam < 0.015) + 0.04 * n3))
    c38 = np.where(vane, 198.0, np.where(slot_vent, 34.0, 240.0 + 5 * (n2 - 0.5)))
    sr38 = np.where(vane, 204.0, np.where(slot_vent, 28.0, 166.0 + 10 * (n3 - 0.5)))
    sg38 = np.where(vane, 232.0, 12.0)
    add_mat(cat15, "arc_38_linear_hvac_slot_ceiling", "条形狭缝空调风口与丝光白铝板集成吊顶", "Linear Slot-Diffuser HVAC Ceiling", pack_rgba(c38, c38 + 2, c38 + 4), h38, 3.6, 0.48, sr38, sg38, 18, summary="走廊/办公区天花 | 丝光纯白铝扣板 + 双道消光黑线性空调风口与银铝导流叶(G:232)")

    # ARC-39: Bio-Lab Halo Ring-Light Illuminated Ceiling Block
    rad_c = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    halo = (rad_c > 0.24) & (rad_c < 0.36)
    halo_bezel = (np.abs(rad_c - 0.24) < 0.014) | (np.abs(rad_c - 0.36) < 0.014)
    h39 = np.where(halo_bezel, 0.92, np.where(halo, 0.80, 0.86 - 0.12 * (seam < 0.015) + 0.04 * n3))
    r39 = np.where(halo, 248.0, np.where(halo_bezel, 204.0, 239.0 + 5 * (n2 - 0.5)))
    g39 = np.where(halo, 252.0, np.where(halo_bezel, 209.0, 241.0 + 5 * (n2 - 0.5)))
    b39 = np.where(halo, 255.0, np.where(halo_bezel, 216.0, 244.0 + 5 * (n2 - 0.5)))
    sr39 = np.where(halo, 228.0, np.where(halo_bezel, 202.0, 168.0 + 10 * (n3 - 0.5)))
    sg39 = np.where(halo_bezel, 232.0, 12.0)
    sa39 = np.where(halo, 236.0, 255.0)
    add_mat(cat15, "arc_39_halo_ringlight_ceiling", "实验台上方无影环形发光照明吊顶块", "Bio-Lab Halo Ring-Light Ceiling", pack_rgba(r39, g39, b39), h39, 2.8, 0.30, sr39, sg39, 80, s_a=sa39, summary="解剖台/核心实验台正上方顶块 | 丝光白顶板内嵌5500K无影环形LED发光灯圈(A:236)")

    # ARC-40: Atrium Coffered Daylight Skylight Louver Block
    baffle = ((u * 4.0 % 1.0) < 0.18) | ((v * 4.0 % 1.0) < 0.18) | (seam < 0.05)
    h40 = np.where(baffle, 0.96, 0.42)
    r40 = np.where(baffle, 234.0 + 6 * (n2 - 0.5), 242.0)
    g40 = np.where(baffle, 237.0 + 6 * (n2 - 0.5), 249.0)
    b40 = np.where(baffle, 241.0 + 6 * (n2 - 0.5), 255.0)
    sr40 = np.where(baffle, 168.0 + 10 * (n3 - 0.5), 226.0)
    sa40 = np.where(baffle, 255.0, 222.0)
    add_mat(cat15, "arc_40_coffered_skylight_ceiling", "挑高大堂井字深腔遮阳天窗漫射采光顶块", "Atrium Coffered Daylight Skylight Block", pack_rgba(r40, g40, b40), h40, 4.0, 0.50, sr40, 12, 120, s_a=sa40, summary="中庭大堂天窗顶 | 纯白深腔井字遮阳格栅(高AO) + 漫射自然天光玻璃顶芯(A:222柔光)")

    # ARC-41: Cleanroom White Conduit & Cable-Tray Service Ceiling
    pipe1 = np.abs(u - 0.24) < 0.07
    pipe2 = np.abs(u - 0.44) < 0.055
    tray = (u > 0.58) & (u < 0.86)
    clamp_bar = np.abs(v - 0.5) < 0.045
    h41 = np.where(clamp_bar & (pipe1 | pipe2 | tray), 0.96, np.where(pipe1 | pipe2, 0.84, np.where(tray, 0.76, 0.34)))
    c41 = np.where(clamp_bar, 196.0, np.where(pipe1, 212.0, np.where(pipe2, 38.0 + 95 * brush_v, np.where(tray, 238.0, 162.0))))
    r41 = np.where(pipe2 & (~clamp_bar), 192.0, c41)
    g41 = np.where(pipe2 & (~clamp_bar), 210.0, c41 + 2)
    b41 = np.where(pipe2 & (~clamp_bar), 228.0, c41 + 5)
    sr41 = np.where(pipe1 | pipe2 | clamp_bar, 206.0 + 12 * (brush_v - 0.5), np.where(tray, 174.0, 128.0))
    sg41 = np.where(pipe1 | pipe2 | clamp_bar, 232.0, 12.0)
    add_mat(cat15, "arc_41_conduit_cabletray_ceiling", "整洁管线走廊纯白桥架与银铝冷媒管顶块", "Cleanroom Conduit & Cable-Tray Ceiling", pack_rgba(r41, g41, b41), h41, 4.0, 0.52, sr41, sg41, 12, summary="地下科研层/设备走廊顶面 | 纯白静电喷涂线槽 + 阳极银铝冷媒管卡整齐排布(干净高科技工业风!)")

    # ARC-42: Integrated Sensor & Standby-LED Cleanroom Ceiling
    puck = rad_c < 0.14
    led_dot = (rad_c > 0.085) & (rad_c < 0.108)
    h42 = np.where(puck, 0.93, 0.85 - 0.14 * (seam < 0.015) + 0.04 * n3)
    r42 = np.where(led_dot, 120.0, np.where(puck, 246.0, 240.0 + 5 * (n2 - 0.5)))
    g42 = np.where(led_dot, 228.0, np.where(puck, 248.0, 242.0 + 5 * (n2 - 0.5)))
    b42 = np.where(led_dot, 255.0, np.where(puck, 251.0, 245.0 + 5 * (n2 - 0.5)))
    sr42 = np.where(puck, 196.0, 166.0 + 10 * (n3 - 0.5))
    sa42 = np.where(led_dot, 214.0, 255.0)
    add_mat(cat15, "arc_42_sensor_strobe_ceiling", "集成扁平烟感探测器与冰蓝待机灯吊顶块", "Integrated Sensor Cleanroom Ceiling Tile", pack_rgba(r42, g42, b42), h42, 2.8, 0.34, sr42, 12, 18, s_a=sa42, summary="天花真实细节扣板 | 丝光白铝吊顶中心集成极简圆盘空气传感器与冰蓝微光待机环(A:214)")

    # --------------------------------------------------------------------------
    # SERIES 16: EXTERIOR FACADES, CAMPUS PLAZA & HELIPAD
    # --------------------------------------------------------------------------
    cat16 = "16_研究所建筑VIII_建筑外墙园区广场与停机坪"

    # ARC-43: Architectural White Fair-Faced Concrete Wall
    tie_hole = (((u - 0.22) ** 2 + (v - 0.5) ** 2 < 0.0014) | ((u - 0.78) ** 2 + (v - 0.5) ** 2 < 0.0014))
    conc_tex = 0.6 * fbm_periodic(u, v, 4, 4, seed=4301) + 0.4 * n3
    h43 = 0.84 - 0.45 * tie_hole - 0.18 * (seam < 0.012) + 0.12 * conc_tex
    c43 = np.where(tie_hole, 118.0, 218.0 + 16 * (conc_tex - 0.5) - 28 * (seam < 0.012))
    sr43 = np.where(tie_hole, 54.0, 132.0 + 18 * (conc_tex - 0.5))
    add_mat(cat16, "arc_43_white_fairfaced_concrete", "安藤风美术馆级超白清水混凝土模板外墙", "Architectural White Fair-Faced Concrete", pack_rgba(c43, c43 + 2, c43 + 4), h43, 3.2, 0.44, sr43, 11, 26, summary="现代研究所外墙/围墙 | R:132 浅冷白丝滑清水混凝土 + 规整禅孔与模板蝉缝 | B:26 孔隙吸湿")

    # ARC-44: Flamed Sesame-White Granite Exterior Plaza Paver
    mica_sp = (n_hi > 0.82).astype(np.float32)
    dark_sp = (value_noise_periodic(u, v, 48, seed=4409) < 0.20).astype(np.float32)
    paver_j = (seam < 0.015) | (np.abs(v - 0.5) < 0.010)
    h44 = 0.78 - 0.30 * paver_j + 0.22 * n_hi
    c44 = np.where(paver_j, 112.0, 202.0 + 36 * mica_sp - 56 * dark_sp + 12 * (n2 - 0.5))
    sr44 = np.where(paver_j, 62.0, 118.0 + 106 * mica_sp + 14 * (n3 - 0.5))
    add_mat(cat16, "arc_44_flamed_white_granite_paver", "户外园区芝麻白火烧面防滑花岗岩广场砖", "Flamed Sesame-White Granite Plaza Paver", pack_rgba(c44, c44 + 2, c44 + 4), h44, 3.6, 0.44, sr44, 14, 38, summary="研究所户外广场步道 | R:118 火烧面防滑粗糙石材 + 局部云母石英闪光点(R:224) | B:38 雨天变深")

    # ARC-45: Rooftop Helipad Anti-Slip Deck & Luminous Marking
    mark_line = (v > 0.34) & (v < 0.56)
    hel_light = ((u - 0.5) ** 2 + (v - 0.16) ** 2) < 0.0028
    grit = value_noise_periodic(u, v, 96, seed=4507)
    h45 = np.where(hel_light, 0.92, 0.72 + 0.20 * grit + 0.04 * mark_line)
    r45 = np.where(hel_light, 86.0, np.where(mark_line, 238.0 + 10 * (grit - 0.5), 62.0 + 14 * (grit - 0.5)))
    g45 = np.where(hel_light, 246.0, np.where(mark_line, 188.0 + 10 * (grit - 0.5), 68.0 + 14 * (grit - 0.5)))
    b45 = np.where(hel_light, 142.0, np.where(mark_line, 38.0 + 8 * (grit - 0.5), 78.0 + 14 * (grit - 0.5)))
    sr45 = np.where(hel_light, 236.0, np.where(mark_line, 176.0 + 24 * grit, 108.0 + 18 * (grit - 0.5)))
    sa45 = np.where(hel_light, 224.0, 255.0)
    add_mat(cat16, "arc_45_helipad_antislip_deck", "屋顶撤离停机坪石英砂防滑甲板与助航标线", "Rooftop Helipad Anti-Slip Deck & Marking", pack_rgba(r45, g45, b45), h45, 3.3, 0.36, sr45, 13, 24, s_a=sa45, summary="屋顶撤离点停机坪 | 深石板防滑石英砂地坪(R:108) + 航空黄反光标线 + 内嵌绿助航灯(A:224)")

    # ARC-46: Exterior Anodized Aluminum Sun-Louver Facade Block
    lv_y = (v * 8.0) % 1.0
    blade = lv_y > 0.24
    h46 = np.where(seam_x < 0.035, 0.96, np.where(blade, 0.45 + 0.48 * ((lv_y - 0.24) / 0.76), 0.14))
    c46 = np.where(blade | (seam_x < 0.035), 202.0 + 18 * ((lv_y - 0.24)) + 12 * (brush_h - 0.5), 52.0)
    sr46 = np.where(blade | (seam_x < 0.035), 194.0 + 14 * (brush_h - 0.5), 44.0)
    sg46 = np.where(blade | (seam_x < 0.035), 232.0, 12.0)
    add_mat(cat16, "arc_46_aluminum_sunlouver_facade", "建筑外立面阳极银铝防雨通风百叶幕墙块", "Exterior Anodized Aluminum Louver Facade", pack_rgba(c46, c46 + 3, c46 + 7), h46, 4.2, 0.55, sr46, sg46, 0, summary="设备层外墙百叶 | 倾角阳极氧化银铝百叶叶片(R:194/G:232) + 深阴影百叶缝(高AO/POM)")

    # ARC-47: Split-Ribbed Dark Basalt Architectural Plinth Stone
    rib47 = np.abs(np.sin(u * math.pi * 16.0))
    h47 = 0.45 + 0.42 * rib47 + 0.14 * n3 - 0.16 * (np.abs(v - 0.5) < 0.012)
    c47 = 58.0 + 18.0 * rib47 + 12.0 * (n3 - 0.5)
    sr47 = 114.0 + 18.0 * (n3 - 0.5) + 10.0 * rib47
    add_mat(cat16, "arc_47_ribbed_dark_basalt_plinth", "大楼底层竖向机切槽纹深灰玄武岩基座外墙", "Split-Ribbed Dark Basalt Plinth Stone", pack_rgba(c47, c47 + 2, c47 + 5), h47, 4.0, 0.48, sr47, 13, 32, summary="研究所白色大楼稳重深色底座 | 机切竖向槽纹玄武岩石材(R:114, G:13, 孔隙B:32)")

    # ARC-48: Fine Pervious Campus Asphalt & Glass-Bead Road Line
    road_line = (u > 0.72) & (u < 0.88)
    agg = value_noise_periodic(u, v, 80, seed=4811)
    bead_glint = road_line & (agg > 0.72)
    h48 = 0.62 + 0.28 * agg + 0.08 * road_line
    c48 = np.where(road_line, 236.0 + 14 * (agg - 0.5), 48.0 + 22 * (agg - 0.5))
    sr48 = np.where(bead_glint, 240.0, np.where(road_line, 182.0, 96.0 + 22 * (agg - 0.5)))
    sg48 = np.where(road_line, 22.0, 11.0)
    add_mat(cat16, "arc_48_campus_asphalt_road_stripe", "园区细粒透水沥青公路与玻璃微珠反光标线", "Campus Fine Asphalt & Glass-Bead Stripe", pack_rgba(c48, c48 + 1, c48 + 3), h48, 3.4, 0.42, sr48, sg48, 42, summary="研究所货运道/公路撤离点 | 现代细粒黑灰沥青(R:96/B:42) + 逆反射玻璃微珠白标线(G:22)")

    # --------------------------------------------------------------------------
    # SERIES 17: UNDERGROUND REACTOR, VAULT, ANECHOIC & SUBWAY WING
    # --------------------------------------------------------------------------
    cat17 = "17_研究所建筑IX_地下高能舱金库与地铁站"

    # ARC-49: High-Density Baryte Radiation-Shielding Concrete
    st_channel = (np.abs(u - 0.5) < 0.028) | (seam_x < 0.016)
    h49 = np.where(st_channel, 0.90 + 0.04 * brush_v, 0.82 - 0.14 * (np.abs(v - 0.5) < 0.01) + 0.12 * n2)
    c49 = np.where(st_channel, 188.0 + 14 * (brush_v - 0.5), 132.0 + 14 * (n2 - 0.5))
    sr49 = np.where(st_channel, 204.0, 134.0 + 14 * (n3 - 0.5))
    sg49 = np.where(st_channel, 230.0, 13.0)
    add_mat(cat17, "arc_49_baryte_radiation_concrete", "地下高能舱重晶石防辐射铅灰屏蔽混凝土墙", "Baryte Radiation-Shielding Concrete", pack_rgba(c49, c49 + 3, c49 + 7), h49, 2.8, 0.36, sr49, sg49, 22, summary="地下B3加速器/核反应翼 | 致密冷铅灰重晶石防辐射混凝土(R:134) + 嵌入式不锈钢屏蔽压条(G:230)")

    # ARC-50: Heavy Containment Titanium-Steel Dot-Tread Deck
    dx50 = ((u * 8.0) % 1.0) - 0.5
    dy50 = ((v * 8.0) % 1.0) - 0.5
    dot50 = (dx50 * dx50 + dy50 * dy50 < 0.055) & (seam > 0.04)
    h50 = 0.74 * bevel + 0.20 * dot50 + 0.08 * n_hi
    c50 = 136.0 + 26.0 * dot50 + 12.0 * (n_hi - 0.5)
    sr50 = 182.0 + 24.0 * dot50 + 12.0 * (n_hi - 0.5)
    add_mat(cat17, "arc_50_titanium_steel_deck_plate", "地下重型防爆气闸室灰钛合金圆点装甲地坪", "Containment Titanium-Steel Deck Plate", pack_rgba(c50, c50 + 3, c50 + 7), h50, 3.4, 0.38, sr50, 230, 0, summary="重型气闸/升降货梯地坪 | 干净现代灰钛装甲钢板 + 阵列防滑微凸亮圆钉(R:182..206/G:230)")

    # ARC-51: Modular Vault Brushed Stainless Security Wall
    pin = (
        ((u - 0.12) ** 2 + (v - 0.12) ** 2 < 0.0012)
        | ((u - 0.88) ** 2 + (v - 0.12) ** 2 < 0.0012)
        | ((u - 0.12) ** 2 + (v - 0.88) ** 2 < 0.0012)
        | ((u - 0.88) ** 2 + (v - 0.88) ** 2 < 0.0012)
    )
    h51 = 0.84 * bevel - 0.18 * pin + 0.14 * brush_h
    c51 = np.where(pin, 156.0, 204.0 + 18 * (brush_h - 0.5))
    sr51 = np.where(pin, 222.0, 208.0 + 16 * (brush_h - 0.5))
    add_mat(cat17, "arc_51_vault_stainless_armor_wall", "核心金库/样本库厚重 316L 拉丝不锈钢保险墙", "Modular Vault Brushed Stainless Wall", pack_rgba(c51, c51 + 4, c51 + 9), h51, 3.0, 0.34, sr51, 230, 0, summary="高价值大金保险库内壁 | 精密倒角316L厚重拉丝不锈钢墙块 + 四角防钻合金销钉(G:230)")

    # ARC-52: Anechoic Chamber Pyramid Acoustic Foam Wall Block
    ax52 = (u * 4.0)
    ay52 = (v * 4.0)
    ix52 = np.floor(ax52).astype(np.int32)
    iy52 = np.floor(ay52).astype(np.int32)
    fx52 = np.abs((ax52 - ix52) - 0.5) * 2.0
    fy52 = np.abs((ay52 - iy52) - 0.5) * 2.0
    alt = ((ix52 + iy52) % 2) == 0
    wedge_h = np.where(alt, 1.0 - np.maximum(fx52, fy52 * 0.35), 1.0 - np.maximum(fy52, fx52 * 0.35))
    h52 = 0.15 + 0.80 * wedge_h + 0.05 * n_hi
    c52 = 34.0 + 26.0 * wedge_h + 6.0 * (n_hi - 0.5)
    sr52 = 36.0 + 18.0 * wedge_h + 8.0 * (n_hi - 0.5)
    add_mat(cat17, "arc_52_anechoic_pyramid_foam_wall", "声学测试靶场正交金字塔尖劈消声吸音墙块", "Anechoic Chamber Pyramid Foam Wall", pack_rgba(c52, c52 + 2, c52 + 5), h52, 4.6, 0.58, sr52, 8, 56, summary="消音武器测试室/声学实验室 | 极具视觉冲击力的正交交替吸音尖劈法线与深度POM阴影!")

    # ARC-53: Cryo-Magnet Finned Cupronickel Heatsink Wall
    fin53 = np.abs(np.sin(u * math.pi * 24.0))
    cross_bar = np.abs(v - 0.5) < 0.04
    h53 = np.where(cross_bar, 0.94, 0.32 + 0.58 * fin53)
    sh53 = 178.0 + 36.0 * fin53 + 10.0 * (brush_v - 0.5)
    alb53 = pack_rgba(sh53 + 6, sh53 + 3, sh53 - 2)
    sr53 = 204.0 + 18.0 * fin53
    add_mat(cat17, "arc_53_cupronickel_heatsink_wall", "量子/超导磁体舱香槟银铜镍散热鳍片屏蔽墙", "Cryo-Magnet Finned Cupronickel Wall", alb53, h53, 4.2, 0.52, sr53, 255, 0, summary="量子主机/超导实验舱 | 密集竖向CNC铜镍合金金属散热鳍片墙(R:204/G:255)")

    # ARC-54: Subway Extraction Platform Quartz & Tactile Yellow Edge
    y_edge = v < 0.28
    y_rib = y_edge & ((((u * 16.0) % 1.0) > 0.22) & (((u * 16.0) % 1.0) < 0.78)) & (v > 0.04) & (v < 0.24)
    h54 = np.where(y_rib, 0.96, np.where(y_edge, 0.84, 0.86 - 0.12 * (seam < 0.012) + 0.05 * n2))
    r54 = np.where(y_edge, 236.0 + 10 * y_rib, 198.0 + 12 * (n2 - 0.5))
    g54 = np.where(y_edge, 186.0 + 10 * y_rib, 202.0 + 12 * (n2 - 0.5))
    b54 = np.where(y_edge, 28.0, 208.0 + 12 * (n2 - 0.5))
    sr54 = np.where(y_edge, 168.0 + 14 * y_rib, 212.0 + 10 * (n2 - 0.5))
    add_mat(cat17, "arc_54_subway_platform_safety_edge", "地下秘密地铁站台石英砖与盲道安全黄线块", "Subway Platform Quartz & Yellow Tactile Edge", pack_rgba(r54, g54, b54), h54, 3.3, 0.36, sr54, 13, 24, summary="地下轨道撤离站台 | 抛光灰白花岗石英砖(R:212) + 立体条纹黄色防滑盲道警戒沿(R:168)")

    # --------------------------------------------------------------------------
    # SERIES 18: INTERIOR FIT-OUT: ELEVATOR DOORS, LAB CABINETS, WHITEBOARD & BLIND-GLASS
    # --------------------------------------------------------------------------
    cat18 = "18_研究所建筑X_电梯门实验柜白板与百叶窗"

    # ARC-55: Brushed Champagne-Silver Elevator Double-Door Block
    center_seam = np.abs(u - 0.5) < 0.010
    outer_frame = seam_x < 0.032
    h55 = np.where(center_seam, 0.25, np.where(outer_frame, 0.94, 0.86 + 0.10 * brush_v))
    sh55 = (brush_v - 0.5) * 20.0
    r55 = np.where(center_seam, 36.0, np.where(outer_frame, 182.0, 212.0 + sh55))
    g55 = np.where(center_seam, 38.0, np.where(outer_frame, 186.0, 208.0 + sh55))
    b55 = np.where(center_seam, 44.0, np.where(outer_frame, 194.0, 200.0 + sh55))
    sr55 = np.where(center_seam, 40.0, 212.0 + (brush_v - 0.5) * 16.0)
    sg55 = np.where(center_seam, 12.0, 255.0)
    add_mat(cat18, "arc_55_champagne_elevator_door", "高速电梯拉丝香槟银双开层门拼装块", "Brushed Champagne-Silver Elevator Door", pack_rgba(r55, g55, b55), h55, 3.0, 0.36, sr55, sg55, 0, summary="叠摆2×3格即成现代电梯门 | 细腻竖向拉丝香槟银不锈钢(R:212/G:255) + 中央3mm分门缝")

    # ARC-56: Modular Lab White Phenolic Cabinet Door Block
    pull_slot = (v > 0.12) & (v < 0.21) & (seam_x > 0.06)
    cab_gap = seam < 0.018
    h56 = np.where(cab_gap, 0.32, np.where(pull_slot, 0.48 + 0.06 * brush_h, 0.88 + 0.04 * n3))
    c56 = np.where(cab_gap, 118.0, np.where(pull_slot, 192.0 + 12 * (brush_h - 0.5), 240.0 + 5 * (n2 - 0.5)))
    sr56 = np.where(cab_gap, 60.0, np.where(pull_slot, 202.0, 178.0 + 10 * (n3 - 0.5)))
    sg56 = np.where(pull_slot, 232.0, 12.0)
    add_mat(cat18, "arc_56_lab_phenolic_cabinet_door", "实验室抗倍特白理化板试剂柜门（带铝暗拉手）", "Modular Lab White Cabinet Door Block", pack_rgba(c56, c56 + 2, c56 + 5), h56, 3.2, 0.40, sr56, sg56, 16, summary="零建模排摆即成实验台底柜! | 耐酸纯白抗倍特门板(R:178) + 一体式内凹阳极银铝一字暗拉手(G:232)")

    # ARC-57: Magnetic Ultra-White Back-Painted Glass Whiteboard
    tray_lip = v > 0.93
    alu_edge = (seam < 0.020) & (~tray_lip)
    faint_grid = (((np.abs((u * 12.0) % 1.0 - 0.5) > 0.47) | (np.abs((v * 12.0) % 1.0 - 0.5) > 0.47)) & (~tray_lip) & (~alu_edge))
    h57 = np.where(tray_lip, 0.96, np.where(alu_edge, 0.92, 0.86 + 0.02 * n1))
    c57 = np.where(tray_lip | alu_edge, 204.0 + 10 * (brush_h - 0.5), 247.0 - 6.0 * faint_grid)
    sr57 = np.where(tray_lip | alu_edge, 200.0, 248.0 - 4 * n2)
    sg57 = np.where(tray_lip | alu_edge, 232.0, 13.0)
    add_mat(cat18, "arc_57_magnetic_glass_whiteboard", "科研讨论室超白背漆磁性钢化书写玻璃白板墙", "Magnetic Ultra-White Glass Whiteboard", pack_rgba(c57, c57 + 2, c57 + 4), h57, 2.2, 0.22, sr57, sg57, 55, summary="会议简报室白板墙 | 镜面级背漆超白书写钢化玻璃(R:248/G:13) + 底部银铝马克笔槽边(G:232)")

    # ARC-58: Executive Lounge Pale-Taupe Microfiber Wall Panel
    gold_inlay = seam < 0.018
    cushion = np.clip(seam / 0.12, 0.0, 1.0)
    suede = 0.55 * n_hi + 0.45 * n2
    h58 = np.where(gold_inlay, 0.88, 0.55 + 0.32 * cushion + 0.10 * suede)
    r58 = np.where(gold_inlay, 224.0, 208.0 + 12 * (suede - 0.5) - 18 * (1.0 - cushion))
    g58 = np.where(gold_inlay, 192.0, 199.0 + 11 * (suede - 0.5) - 18 * (1.0 - cushion))
    b58 = np.where(gold_inlay, 126.0, 188.0 + 10 * (suede - 0.5) - 18 * (1.0 - cushion))
    sr58 = np.where(gold_inlay, 218.0, 88.0 + 18 * (suede - 0.5))
    sg58 = np.where(gold_inlay, 231.0, 9.0)
    add_mat(cat18, "arc_58_executive_microfiber_wall", "院长室/VIP厅浅米灰超纤软包嵌香槟金吸音墙", "Executive Pale-Taupe Microfiber Wall", pack_rgba(r58, g58, b58), h58, 3.0, 0.36, sr58, sg58, 48, summary="院长室高级软装墙 | 温暖浅米灰超纤绒感硬包(R:88/G:9/B:48) + 极细拉丝香槟金压边条(G:231)")

    # ARC-59: Decontamination Ice-White Crystal Glass Mosaic Tile
    mx = (u * 8.0) % 1.0
    my = (v * 8.0) % 1.0
    m_grout = (mx < 0.09) | (mx > 0.91) | (my < 0.09) | (my > 0.91)
    cell_tint = hash2d_unit(np.floor(u * 8.0).astype(np.int32), np.floor(v * 8.0).astype(np.int32))
    h59 = np.where(m_grout, 0.52, 0.88 + 0.04 * n2)
    r59 = np.where(m_grout, 232.0, 214.0 + 28 * cell_tint)
    g59 = np.where(m_grout, 236.0, 236.0 + 16 * cell_tint)
    b59 = np.where(m_grout, 240.0, 245.0 + 9 * cell_tint)
    sr59 = np.where(m_grout, 148.0, 244.0 + 6 * (n2 - 0.5))
    add_mat(cat18, "arc_59_icewhite_crystal_mosaic", "洗消淋浴间冰白浅蓝微晶玻璃马赛克方砖墙", "Ice-White Crystal Glass Mosaic Tile", pack_rgba(r59, g59, b59), h59, 3.2, 0.38, sr59, 13, 125, summary="洗消间/实验水槽墙 | 8×8冰白与浅冰青渐变水晶玻璃马赛克(R:244/SSS B:125) + 环氧白美缝")

    # ARC-60: Double-Glazed Cleanroom Window with Integrated Blinds (Translucent!)
    w_frame = seam < 0.036
    slat_b = (((v * 18.0) % 1.0) < 0.56) & (~w_frame)
    h60 = np.where(w_frame, 0.96, 0.82 + 0.03 * slat_b)
    r60 = np.where(w_frame, 206.0, np.where(slat_b, 234.0, 210.0))
    g60 = np.where(w_frame, 212.0, np.where(slat_b, 239.0, 232.0))
    b60 = np.where(w_frame, 218.0, np.where(slat_b, 244.0, 240.0))
    a60 = np.where(w_frame, 255.0, np.where(slat_b, 212.0, 66.0))
    sr60 = np.where(w_frame, 202.0, 250.0 - 4 * n2)
    sg60 = np.where(w_frame, 232.0, 11.0)
    add_mat(cat18, "arc_60_doubleglazed_blind_window", "走廊双层中空内置微百叶洁净观察窗玻璃板", "Double-Glazed Window with Micro-Blinds", pack_rgba(r60, g60, b60, a60), h60, 2.2, 0.24, sr60, sg60, 80, summary="实验室走廊标准隔断玻璃板! | 双层高透玻璃面(R:250/G:11)内封免落灰百叶条(百叶Alpha:212/透缝Alpha:66)")

    return results


def hash2d_unit(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + 918273) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFFFF).astype(np.float32) / 4294967295.0


def export_multires_and_2x2_demos(arch_mats):
    """
    Demonstrate BOTH:
      1. Lossless arbitrary resolution scaling (64x64, 128x128, 512x512)
      2. Standard 2x2 Multi-Tile BlockState splitting (4 seamless 1x1 sub-blocks forming a 2x2m large slab!)
    """
    pbr_root = REPO_DIR / "07_LabPBR光影材质库"

    # 1. Multi-resolution lossless demo on representative corridor wall & stair tread (64x, 128x, 512x)
    scale_dir = pbr_root / "03_多尺寸无损缩放与2x2大板切分示例" / "多分辨率无损缩放示例_64x_128x_512x"
    scale_dir.mkdir(parents=True, exist_ok=True)
    for res in (64, 128, 512):
        sample_batch = build_arch_36(size=res)
        # Save first two flagship architectural blocks at 64x, 128x, 512x to prove crisp native procedural scaling!
        for m in sample_batch[:2]:
            stem = f"{m['id']}_{res}x"
            Image.fromarray(m["albedo"], mode="RGBA").save(scale_dir / f"{stem}.png")
            Image.fromarray(m["normal"], mode="RGBA").save(scale_dir / f"{stem}_n.png")
            Image.fromarray(m["specular"], mode="RGBA").save(scale_dir / f"{stem}_s.png")

    # 2. 2x2 Multi-Tile Large Floor Slab Splitter Demo (Bake at 512x512 -> split into 4 x 256x256 seamless quadrant blocks: _x0_z0, _x1_z0, _x0_z1, _x1_z1!)
    split_dir = pbr_root / "03_多尺寸无损缩放与2x2大板切分示例" / "2x2大板地砖四格切分子方块示例"
    split_dir.mkdir(parents=True, exist_ok=True)
    hi_512 = build_arch_36(size=512)[6]  # arc_31_led_guide_white_floor at 512x512
    for qz in range(2):
        for qx in range(2):
            y0, y1 = qz * 256, (qz + 1) * 256
            x0, x1 = qx * 256, (qx + 1) * 256
            q_stem = f"{hi_512['id']}_2x2_x{qx}_z{qz}"
            Image.fromarray(hi_512["albedo"][y0:y1, x0:x1], mode="RGBA").save(split_dir / f"{q_stem}.png")
            Image.fromarray(hi_512["normal"][y0:y1, x0:x1], mode="RGBA").save(split_dir / f"{q_stem}_n.png")
            Image.fromarray(hi_512["specular"][y0:y1, x0:x1], mode="RGBA").save(split_dir / f"{q_stem}_s.png")


def main():
    parser = argparse.ArgumentParser(description="Bake 36 Architectural LabPBR 1.3 Blocks at any resolution (16..1024)")
    parser.add_argument("--size", type=int, default=256, help="Output texture resolution (e.g. 64, 128, 256, 512, 1024)")
    args = parser.parse_args()

    OUT_PACK_DIR.mkdir(parents=True, exist_ok=True)
    mats = build_arch_36(size=args.size)
    print(f"Built {len(mats)} pure architectural blocks at {args.size}x{args.size}. Saving 108 PNGs & auditing...")

    m72_path = REPO_DIR / "07_LabPBR光影材质库" / "labpbr_72_materials_manifest.json"
    base_manifest = json.loads(m72_path.read_text(encoding="utf-8")) if m72_path.exists() else []
    base_manifest = [x for x in base_manifest if x["index"] <= 72]

    arch_manifest = []
    for offset, m in enumerate(mats, 1):
        idx = 72 + offset
        cat_dir = OUT_PACK_DIR / m["folder"]
        cat_dir.mkdir(parents=True, exist_ok=True)
        stem = m["id"]
        Image.fromarray(m["albedo"], mode="RGBA").save(cat_dir / f"{stem}.png")
        Image.fromarray(m["normal"], mode="RGBA").save(cat_dir / f"{stem}_n.png")
        Image.fromarray(m["specular"], mode="RGBA").save(cat_dir / f"{stem}_s.png")

        if not audit_pair(m["normal"], m["specular"]):
            raise RuntimeError(f"LabPBR audit failed on {stem}!")

        s_arr = m["specular"]
        arch_manifest.append(
            {
                "index": idx,
                "folder": m["folder"],
                "id": stem,
                "zh": m["zh"],
                "en": m["en"],
                "summary": m["summary"],
                "R_smooth_median": int(np.median(s_arr[:, :, 0])),
                "G_f0_hcm_mode": int(np.bincount(s_arr[:, :, 1].ravel()).argmax()),
                "B_porosity_sss_median": int(np.median(s_arr[:, :, 2])),
                "A_emissive_min": int(s_arr[:, :, 3].min()),
            }
        )

    full_108 = base_manifest + arch_manifest
    m108_path = REPO_DIR / "07_LabPBR光影材质库" / "labpbr_108_materials_manifest.json"
    m108_path.write_text(json.dumps(full_108, ensure_ascii=False, indent=2), encoding="utf-8")

    export_multires_and_2x2_demos(mats)

    # Render Architectural 36-Block Matrix Poster (No.73..108)
    cols, rows = 6, 6
    cell_w, cell_h = 340, 250
    head_h = 74
    poster = Image.new("RGB", (cols * cell_w + 24, rows * cell_h + head_h + 24), (18, 22, 29))
    draw = ImageDraw.Draw(poster)
    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 26)
        font_label = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 14)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 12)
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    draw.text((24, 22), "《深度作战 · Deep Combat》研究所纯建筑方块 LabPBR 1.3 总览 III (No.73–108)", fill=(238, 243, 250), font=font_title)

    for i, m in enumerate(mats):
        r_idx = i // cols
        c_idx = i % cols
        x0 = 12 + c_idx * cell_w
        y0 = head_h + r_idx * cell_h
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 6, y0 + cell_h - 6], fill=(24, 28, 36), outline=(52, 60, 74), width=1)

        ball = render_shader_ball_thumbnail(m, size=176)
        poster.paste(ball, (x0 + 14, y0 + 36))

        for k, (arr, tag) in enumerate([(m["albedo"], "ALB"), (m["normal"], "_n"), (m["specular"], "_s")]):
            chip = Image.fromarray(arr[:, :, :3], mode="RGB").resize((52, 52), Image.Resampling.BILINEAR)
            cx0 = x0 + 206
            cy0 = y0 + 40 + k * 60
            poster.paste(chip, (cx0, cy0))
            draw.rectangle([cx0, cy0, cx0 + 52, cy0 + 52], outline=(90, 102, 120), width=1)
            draw.text((cx0 + 58, cy0 + 18), tag, fill=(172, 184, 202), font=font_sub)

        info = arch_manifest[i]
        short_zh = m["zh"].split("（")[0]
        draw.text((x0 + 14, y0 + 12), f"{info['index']:03d} {short_zh}", fill=(235, 240, 248), font=font_label)
        spec_txt = f"R:{info['R_smooth_median']} G:{info['G_f0_hcm_mode']} B:{info['B_porosity_sss_median']} A:{info['A_emissive_min']}"
        draw.text((x0 + 14, y0 + 220), spec_txt, fill=(120, 196, 255), font=font_sub)

    poster_art = ARTIFACT_DIR / "labpbr_arch_36_matrix_overview.png"
    poster_repo = REPO_DIR / "07_LabPBR光影材质库" / "LabPBR13_研究所建筑36款贴图实测总览图_73至108.png"
    poster.save(poster_art)
    poster.save(poster_repo)
    print(f"ARCH EXPANSION AUDIT PASSED: 36/36 new pairs (total {len(full_108)} materials = 324 PNGs + multi-res & 2x2 demos)!")


if __name__ == "__main__":
    main()
