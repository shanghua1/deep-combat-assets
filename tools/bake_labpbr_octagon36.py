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


def build_octagon_36(size: int = 256):
    u, v = make_coords(size)
    n1 = fbm_periodic(u, v, 4, 4, seed=6101)
    n2 = fbm_periodic(u, v, 8, 4, seed=6202)
    n3 = fbm_periodic(u, v, 16, 3, seed=6303)
    n_hi = value_noise_periodic(u, v, 64, seed=6404)
    brush_h = anisotropic_brush(u, v, 3, 112, seed=6505)
    brush_v = anisotropic_brush(v, u, 3, 112, seed=6606)
    seam = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    seam_x = np.minimum(u, 1.0 - u)
    seam_y = np.minimum(v, 1.0 - v)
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
    # SERIES 19: OCTAGONAL FACADE SPANDRELS, 135° MULLIONS & ROOF PARAPETS
    # --------------------------------------------------------------------------
    cat19 = "19_正八边形建筑XI_外立面层间腰线与135度转角柱"

    # ARC-61: Octagon Inter-Floor White Porcelain Spandrel
    drip = seam_y < 0.055
    v_j = seam_x < 0.012
    h61 = np.where(drip, 0.93 + 0.03 * brush_h, 0.86 - 0.16 * v_j + 0.03 * n1)
    c61 = np.where(drip, 204.0 + 12 * (brush_h - 0.5), 243.0 + 5 * (n1 - 0.5) - 34 * v_j)
    sr61 = np.where(drip, 202.0 + 10 * (brush_h - 0.5), 236.0 + 6 * (n2 - 0.5))
    sg61 = np.where(drip, 232.0, 14.0)
    add_mat(cat19, "arc_61_octagon_white_spandrel", "正八边形楼层间白烤瓷铝边水平腰线块", "Octagon Inter-Floor White Spandrel", pack_rgba(c61, c61 + 2, c61 + 5), h61, 2.6, 0.30, sr61, sg61, 78, summary="区分1F-4F水平楼层线主力块 | 高光白烤瓷幕墙带(R:236) + 上下阳极银铝滴水压条(G:232)")

    # ARC-62: 135-Degree Octagon Corner Anodized Mullion Block
    ch1 = np.abs(u - 0.5) < 0.08
    ch2 = (np.abs(u - 0.24) < 0.025) | (np.abs(u - 0.76) < 0.025)
    h62 = np.where(ch1, 0.72 + 0.05 * brush_v, np.where(ch2, 0.52, 0.92 + 0.06 * brush_v))
    c62 = np.where(ch1, 142.0 + 14 * (brush_v - 0.5), np.where(ch2, 64.0, 206.0 + 16 * (brush_v - 0.5)))
    sr62 = np.where(ch2, 80.0, 202.0 + 14 * (brush_v - 0.5))
    sg62 = np.where(ch2, 12.0, 232.0)
    add_mat(cat19, "arc_62_octagon_135deg_mullion", "正八边形 135° 斜墙转角幕墙阳极铝龙骨柱", "135-Degree Octagon Corner Mullion", pack_rgba(c62, c62 + 3, c62 + 7), h62, 3.4, 0.40, sr62, sg62, 0, summary="正八边形45°斜墙与正交墙交界收边神器! | 阳极银铝与钛灰双色竖向幕墙结构立柱(G:232)")

    # ARC-63: Double-Skin Curtain-Wall Breathing Louver Band
    vent_band = (v > 0.24) & (v < 0.76) & (seam_x > 0.05)
    slot63 = vent_band & (((v * 24.0) % 1.0) < 0.42) & (((u * 6.0) % 1.0) > 0.08)
    h63 = np.where(slot63, 0.28, np.where(vent_band, 0.86 + 0.04 * brush_h, 0.90))
    c63 = np.where(slot63, 52.0, np.where(vent_band, 204.0 + 12 * (brush_h - 0.5), 241.0 + 4 * (n2 - 0.5)))
    sr63 = np.where(slot63, 45.0, np.where(vent_band, 198.0, 234.0 + 6 * (n2 - 0.5)))
    sg63 = np.where(vent_band & (~slot63), 232.0, 13.0)
    add_mat(cat19, "arc_63_curtain_breathing_louver", "双层呼吸式玻璃幕墙层间微百叶换气带", "Double-Skin Curtain Breathing Louver", pack_rgba(c63, c63 + 2, c63 + 5), h63, 3.5, 0.44, sr63, sg63, 20, summary="层间设备换气幕墙带 | 白釉背板(R:234) + 精密微缝银铝新风换气百叶格栅(G:232)")

    # ARC-64: Architectural White Terracotta Baguette Sunscreen
    rod_y = (v * 10.0) % 1.0
    is_rod = rod_y > 0.22
    rod_arch = np.sin(np.clip((rod_y - 0.22) / 0.78, 0.0, 1.0) * math.pi)
    v_clip = seam_x < 0.032
    h64 = np.where(v_clip, 0.95, np.where(is_rod, 0.48 + 0.44 * rod_arch, 0.18))
    c64 = np.where(v_clip, 196.0, np.where(is_rod, 236.0 + 12 * rod_arch + 4 * (n2 - 0.5), 74.0))
    sr64 = np.where(v_clip, 200.0, np.where(is_rod, 234.0 + 6 * (n2 - 0.5), 48.0))
    sg64 = np.where(v_clip, 232.0, 14.0)
    add_mat(cat19, "arc_64_white_terracotta_baguette", "现代科研院所白釉陶棍水平遮阳格栅幕墙", "White Glazed Terracotta Sunscreen", pack_rgba(c64, c64 + 1, c64 + 2), h64, 4.0, 0.50, sr64, sg64, 65, summary="现代高科技公建标志外墙 | 高光白釉陶土百叶棍(R:234/G:14) + 银铝竖卡件(G:232)")

    # ARC-65: Rooftop Parapet Coping & Drip-Flashing Block
    cap = v < 0.28
    drip_line = (v >= 0.28) & (v < 0.31)
    h65 = np.where(cap, 0.94 + 0.04 * brush_h, np.where(drip_line, 0.55, 0.84 - 0.14 * v_j + 0.04 * n3))
    c65 = np.where(cap, 206.0 + 14 * (brush_h - 0.5), np.where(drip_line, 92.0, 239.0 + 5 * (n2 - 0.5)))
    sr65 = np.where(cap, 206.0 + 12 * (brush_h - 0.5), 172.0 + 10 * (n3 - 0.5))
    sg65 = np.where(cap, 230.0, 12.0)
    add_mat(cat19, "arc_65_rooftop_parapet_coping", "3F/4F 屋顶女儿墙 316L 不锈钢压顶收口块", "Rooftop Parapet Stainless Coping Block", pack_rgba(c65, c65 + 2, c65 + 5), h65, 3.0, 0.36, sr65, sg65, 18, summary="八角大楼3F/4F屋顶封边必用 | 下部洁净外墙白板 + 顶部包边316L拉丝不锈钢滴水压顶(G:230)")

    # ARC-66: Entrance Canopy Honeycomb Silver Soffit Panel
    cross_s = (seam < 0.014) | (np.abs(u - 0.5) < 0.007) | (np.abs(v - 0.5) < 0.007)
    downlight = ((u - 0.5) ** 2 + (v - 0.5) ** 2) < 0.006
    h66 = np.where(downlight, 0.80, 0.90 - 0.24 * cross_s + 0.04 * n_hi)
    c66 = np.where(downlight, 250.0, np.where(cross_s, 122.0, 218.0 + 10 * (n_hi - 0.5)))
    sr66 = np.where(downlight, 230.0, np.where(cross_s, 72.0, 192.0 + 12 * (n_hi - 0.5)))
    sg66 = np.where(downlight | cross_s, 12.0, 232.0)
    sa66 = np.where(downlight, 226.0, 255.0)
    add_mat(cat19, "arc_66_canopy_silver_soffit", "一层挑高入口雨棚珠光银铝吊顶（嵌筒灯）", "Entrance Canopy Silver Aluminum Soffit", pack_rgba(c66, c66 + 3, c66 + 6), h66, 2.8, 0.34, sr66, sg66, 0, s_a=sa66, summary="大门挑高雨棚/连廊底板 | 珠光阳极银铝板(G:232) + 十字细缝 + 中心嵌入式筒灯(A:226)")

    # --------------------------------------------------------------------------
    # SERIES 20: ELEVATED SKYBRIDGES & TRIANGULAR COURTYARD LANDSCAPE
    # --------------------------------------------------------------------------
    cat20 = "20_正八边形建筑XII_高空连廊与三角中庭景观"

    # ARC-67: Skybridge White Structural Steel Truss Cladding
    diag_t = (np.abs(u - v) < 0.075) | (np.abs(u + v - 1.0) < 0.075) | (seam < 0.05)
    pin67 = ((u - 0.5) ** 2 + (v - 0.5) ** 2) < 0.004
    h67 = np.where(pin67, 0.96, np.where(diag_t, 0.88 + 0.04 * n3, 0.64 + 0.04 * n3))
    c67 = np.where(pin67, 198.0, np.where(diag_t, 240.0 + 5 * (n2 - 0.5), 216.0 + 5 * (n2 - 0.5)))
    sr67 = np.where(pin67, 210.0, 176.0 + 10 * (n3 - 0.5))
    sg67 = np.where(pin67, 230.0, 13.0)
    add_mat(cat20, "arc_67_skybridge_white_steel_truss", "高空连廊外侧氟碳白钢结构斜桁架覆面板", "Skybridge White Steel Truss Cladding", pack_rgba(c67, c67 + 2, c67 + 5), h67, 3.4, 0.42, sr67, sg67, 14, summary="高空连廊外侧大梁方块 | 氟碳白X型钢桁架浮雕层(R:176) + 中心不锈钢销轴盖(G:230)")

    # ARC-68: Skybridge Seismic Aluminum Expansion-Joint Floor
    ej = np.abs(u - 0.5) < 0.14
    ej_rib = ej & ((((u * 32.0) % 1.0) < 0.55))
    h68 = np.where(ej, np.where(ej_rib, 0.90 + 0.04 * brush_v, 0.55), 0.88 - 0.10 * (seam < 0.012) + 0.03 * n1)
    c68 = np.where(ej, np.where(ej_rib, 202.0 + 12 * (brush_v - 0.5), 54.0), 240.0 + 6 * (n1 - 0.5))
    sr68 = np.where(ej, np.where(ej_rib, 202.0, 82.0), 232.0 + 6 * (n2 - 0.5))
    sg68 = np.where(ej & ej_rib, 232.0, 13.0)
    add_mat(cat20, "arc_68_skybridge_expansion_joint", "连廊与八角塔楼交接处抗震铝合金伸缩缝地砖", "Skybridge Seismic Expansion-Joint Floor", pack_rgba(c68, c68 + 2, c68 + 5), h68, 3.2, 0.38, sr68, sg68, 45, summary="连廊交接处真实细节! | 超白走廊砖 + 多肋条阳极铝与EPDM橡胶抗震变形缝盖板(G:232)")

    # ARC-69: Skybridge Frameless Laminated Balustrade Glass Pane (Translucent!)
    top_rail = v < 0.085
    bot_shoe = v > 0.93
    h69 = np.where(top_rail | bot_shoe, 0.96 + 0.03 * brush_h, 0.80)
    r69 = np.where(top_rail | bot_shoe, 206.0 + 12 * (brush_h - 0.5), 212.0)
    g69 = np.where(top_rail | bot_shoe, 212.0 + 12 * (brush_h - 0.5), 236.0)
    b69 = np.where(top_rail | bot_shoe, 218.0 + 12 * (brush_h - 0.5), 242.0)
    a69 = np.where(top_rail | bot_shoe, 255.0, 58.0)
    sr69 = np.where(top_rail | bot_shoe, 208.0, 252.0 - 4 * n2)
    sg69 = np.where(top_rail | bot_shoe, 230.0, 11.0)
    add_mat(cat20, "arc_69_skybridge_balustrade_glass", "高空连廊与中庭拉丝钢顶扶手无框玻璃护栏板", "Skybridge Balustrade Glass Pane", pack_rgba(r69, g69, b69, a69), h69, 2.4, 0.24, sr69, sg69, 0, summary="1.1m玻璃栏杆薄板 | 顶部316L拉丝不锈钢扶手管(G:230/不透明) + 下部超白高透夹胶玻璃(Alpha:58)")

    # ARC-70: Triangular Plaza Washed White Quartz-Pebble Paver
    f1_p, _, cid_p = voronoi_periodic(u, v, cells=16, seed=7001)
    peb = np.clip(1.0 - f1_p / 0.045, 0.0, 1.0)
    p_j = seam < 0.015
    h70 = np.where(p_j, 0.35, 0.58 + 0.34 * peb + 0.06 * n_hi)
    c70 = np.where(p_j, 128.0, 196.0 + 44.0 * cid_p + 10 * (n_hi - 0.5))
    sr70 = np.where(p_j, 68.0, 178.0 + 36.0 * cid_p)
    add_mat(cat20, "arc_70_courtyard_washed_quartz_paver", "中心三角庭院白银石英水洗石生态透水铺装", "Triangular Plaza Washed Quartz Paver", pack_rgba(c70, c70 + 2, c70 + 4), h70, 3.6, 0.44, sr70, 15, 36, summary="中心三角中庭地面 | 清澈树脂胶结白银天然圆润石英鹅卵石颗粒(R:178..214, 透水孔隙B:36)")

    # ARC-71: Reflective Water-Court Dark Glazed Basalt Tile
    t_g = ((u * 2.0 % 1.0) < 0.025) | ((v * 2.0 % 1.0) < 0.025)
    rip71 = 0.5 + 0.5 * np.sin((u * 3.0 + v * 2.0 + 0.3 * n1) * math.pi * 2.0)
    h71 = np.where(t_g, 0.62, 0.90 + 0.05 * rip71)
    r71 = np.where(t_g, 18.0, 26.0 + 10 * n1)
    g71 = np.where(t_g, 24.0, 36.0 + 12 * n1)
    b71 = np.where(t_g, 32.0, 48.0 + 14 * n1)
    sr71 = np.where(t_g, 160.0, 248.0 - 4 * n2)
    add_mat(cat20, "arc_71_watercourt_glazed_basalt", "三角中庭镜面浅水池底黑曜青釉石砖", "Water-Court Mirror-Glazed Basalt Tile", pack_rgba(r71, g71, b71), h71, 1.9, 0.24, sr71, 15, 10, summary="中庭镜面水景池底 | R:248 湿润镜面深青黑玄武釉砖，在光影下完美映出三座白色八角楼倒影!")

    # ARC-72: Courtyard Precast White Terrazzo Planter & Bench
    f1_72, _, cid_72 = voronoi_periodic(u, v, cells=12, seed=7207)
    agg72 = f1_72 < 0.026
    drip72 = np.abs(v - 0.18) < 0.014
    h72 = 0.86 * bevel - 0.22 * drip72 + 0.06 * agg72 + 0.06 * n3
    c72 = np.where(drip72, 168.0, np.where(agg72, 212.0 + 34 * cid_72, 236.0 + 6 * (n2 - 0.5)))
    sr72 = np.where(drip72, 92.0, 164.0 + 32 * agg72 + 10 * (n3 - 0.5))
    add_mat(cat20, "arc_72_precast_terrazzo_bench", "中庭景观预制暖白磨石花坛与坐凳方块", "Courtyard Precast White Terrazzo Block", pack_rgba(c72 + 2, c72 + 1, c72 - 2), h72, 2.5, 0.30, sr72, 13, 30, summary="中庭树池/休闲坐凳 | 柔哑预制暖白水磨石混凝土(R:164..196) + 精密滴水凹线")

    # --------------------------------------------------------------------------
    # SERIES 21: CLEANROOM PASS-BOX, GAS MANIFOLD & LAB UTILITY WALL BLOCKS
    # --------------------------------------------------------------------------
    cat21 = "21_正八边形建筑XIII_传递窗气路与实验室功能墙"

    # ARC-73: Lab Specialty Gas-Manifold & Gauge Wall Block
    recess73 = (u > 0.14) & (u < 0.86) & (v > 0.20) & (v < 0.80)
    pipe_o2 = recess73 & (np.abs(u - 0.30) < 0.026)
    pipe_n2 = recess73 & (np.abs(u - 0.50) < 0.026)
    pipe_ar = recess73 & (np.abs(u - 0.70) < 0.026)
    gauge = (((u - 0.30) ** 2 + (v - 0.42) ** 2 < 0.0045) | ((u - 0.50) ** 2 + (v - 0.42) ** 2 < 0.0045) | ((u - 0.70) ** 2 + (v - 0.42) ** 2 < 0.0045))
    h73 = np.where(gauge, 0.95, np.where(pipe_o2 | pipe_n2 | pipe_ar, 0.86, np.where(recess73, 0.58 + 0.04 * brush_h, 0.90)))
    r73 = np.where(gauge, 245.0, np.where(pipe_o2, 36.0, np.where(pipe_n2, 46.0, np.where(pipe_ar, 204.0, np.where(recess73, 196.0, 241.0)))))
    g73 = np.where(gauge, 248.0, np.where(pipe_o2, 118.0, np.where(pipe_n2, 50.0, np.where(pipe_ar, 210.0, np.where(recess73, 202.0, 243.0)))))
    b73 = np.where(gauge, 252.0, np.where(pipe_o2, 224.0, np.where(pipe_n2, 58.0, np.where(pipe_ar, 218.0, np.where(recess73, 208.0, 246.0)))))
    sr73 = np.where(gauge, 244.0, np.where(recess73, 204.0 + 10 * (brush_h - 0.5), 168.0 + 8 * (n3 - 0.5)))
    sg73 = np.where(gauge, 13.0, np.where(pipe_ar | (recess73 & (~pipe_o2) & (~pipe_n2)), 230.0, 14.0))
    add_mat(cat21, "arc_73_lab_gas_manifold_wall", "实验室高纯特气汇流排与压力表嵌入式墙块", "Lab Gas-Manifold & Gauge Wall Block", pack_rgba(r73, g73, b73), h73, 3.6, 0.44, sr73, sg73, 12, summary="免建模贴墙即成专业实验室! | 白墙内凹316L拉丝钢气路盒 + 氧蓝/氮黑/氩银三路管阀与玻璃表盘")

    # ARC-74: Cleanroom Stainless Pass-Box Transfer Window Wall
    pb_outer = (np.abs(u - 0.5) < 0.36) & (np.abs(v - 0.5) < 0.36)
    pb_glass = (np.abs(u - 0.5) < 0.22) & (np.abs(v - 0.5) < 0.22)
    pb_led = ((u - 0.78) ** 2 + (v - 0.22) ** 2) < 0.0008
    h74 = np.where(pb_glass, 0.72, np.where(pb_outer, 0.94 + 0.04 * brush_h, 0.86 - 0.12 * (seam < 0.012) + 0.03 * n3))
    r74 = np.where(pb_led, 42.0, np.where(pb_glass, 168.0, np.where(pb_outer, 202.0 + 14 * (brush_h - 0.5), 241.0 + 5 * (n2 - 0.5))))
    g74 = np.where(pb_led, 248.0, np.where(pb_glass, 198.0, np.where(pb_outer, 208.0 + 14 * (brush_h - 0.5), 243.0 + 5 * (n2 - 0.5))))
    b74 = np.where(pb_led, 132.0, np.where(pb_glass, 212.0, np.where(pb_outer, 215.0 + 14 * (brush_h - 0.5), 246.0 + 5 * (n2 - 0.5))))
    sr74 = np.where(pb_glass, 250.0, np.where(pb_outer, 208.0 + 10 * (brush_h - 0.5), 168.0 + 8 * (n3 - 0.5)))
    sg74 = np.where(pb_outer & (~pb_glass) & (~pb_led), 230.0, 12.0)
    sa74 = np.where(pb_led, 228.0, 255.0)
    add_mat(cat21, "arc_74_cleanroom_passbox_wall", "无菌室 316L 不锈钢互锁传递窗(Pass-Box)墙块", "Cleanroom Stainless Pass-Box Wall", pack_rgba(r74, g74, b74), h74, 3.2, 0.38, sr74, sg74, 14, s_a=sa74, summary="走廊与实验室隔墙标志构件! | 丝光白墙平齐镶嵌316L不锈钢传递窗框(G:230) + 观察窗 + 绿互锁灯")

    # ARC-75: Emergency Safety-Shower & Eyewash Wall Panel
    ew_box = (u > 0.20) & (u < 0.80) & (v > 0.14) & (v < 0.86)
    sign_top = ew_box & (v < 0.36)
    cross_w = sign_top & (((np.abs(u - 0.5) < 0.04) & (np.abs(v - 0.25) < 0.075)) | ((np.abs(u - 0.5) < 0.085) & (np.abs(v - 0.25) < 0.032)))
    basin = ew_box & (v >= 0.38) & (np.abs(u - 0.5) < 0.24) & (v < 0.80)
    h75 = np.where(basin, 0.54 + 0.04 * brush_h, np.where(ew_box, 0.92, 0.86 + 0.03 * n3))
    r75 = np.where(cross_w, 248.0, np.where(sign_top, 22.0, np.where(ew_box, 202.0 + 12 * (brush_h - 0.5), 241.0)))
    g75 = np.where(cross_w, 252.0, np.where(sign_top, 168.0, np.where(ew_box, 208.0 + 12 * (brush_h - 0.5), 243.0)))
    b75 = np.where(cross_w, 250.0, np.where(sign_top, 96.0, np.where(ew_box, 215.0 + 12 * (brush_h - 0.5), 246.0)))
    sr75 = np.where(sign_top, 216.0, np.where(ew_box, 206.0, 168.0 + 10 * (n3 - 0.5)))
    sg75 = np.where(ew_box & (~sign_top), 230.0, 13.0)
    sa75 = np.where(sign_top, 195.0, 255.0)
    add_mat(cat21, "arc_75_emergency_eyewash_wall", "生化室嵌入式紧急冲淋洗眼器与绿十字标墙块", "Emergency Eyewash Station Wall Block", pack_rgba(r75, g75, b75), h75, 3.4, 0.42, sr75, sg75, 16, s_a=sa75, summary="生化实验室门口必放安全块 | 发光翠绿白十字急救标识(A:195) + 内凹316L不锈钢洗眼盆龛(G:230)")

    # ARC-76: Fume-Hood Slotted Chemical Baffle Back-Wall
    fh_slot = ((np.abs(v - 0.22) < 0.032) | (np.abs(v - 0.52) < 0.032) | (np.abs(v - 0.82) < 0.032)) & (seam_x > 0.10)
    h76 = np.where(fh_slot, 0.20, 0.88 - 0.14 * (seam_x < 0.02) + 0.04 * n3)
    c76 = np.where(fh_slot, 48.0, 240.0 + 5 * (n2 - 0.5))
    sr76 = np.where(fh_slot, 35.0, 192.0 + 10 * (n3 - 0.5))
    add_mat(cat21, "arc_76_fumehood_baffle_wall", "化学通风橱耐强酸三段导流抽风背板墙块", "Fume-Hood Slotted Baffle Back-Wall", pack_rgba(c76, c76 + 2, c76 + 5), h76, 3.6, 0.48, sr76, 13, 28, summary="实验台后方一贴即成通风橱! | 耐酸纯白PP/陶瓷导流背板(R:192) + 上中下三道负压抽风狭缝")

    # ARC-77: Flush Built-In +4C Glass Reagent Refrigerator Wall
    fr_bezel = (seam < 0.09) & (seam > 0.015)
    fr_glass = seam >= 0.09
    shelf_led = fr_glass & ((np.abs(v - 0.36) < 0.016) | (np.abs(v - 0.66) < 0.016))
    h77 = np.where(fr_bezel, 0.94 + 0.04 * brush_v, np.where(fr_glass, 0.78, 0.45))
    r77 = np.where(shelf_led, 212.0, np.where(fr_glass, 148.0 + 14 * n1, 204.0 + 14 * (brush_v - 0.5)))
    g77 = np.where(shelf_led, 242.0, np.where(fr_glass, 182.0 + 14 * n1, 210.0 + 14 * (brush_v - 0.5)))
    b77 = np.where(shelf_led, 255.0, np.where(fr_glass, 202.0 + 14 * n1, 218.0 + 14 * (brush_v - 0.5)))
    sr77 = np.where(fr_glass, 248.0 - 4 * n2, 206.0 + 10 * (brush_v - 0.5))
    sg77 = np.where(fr_bezel, 230.0, 12.0)
    sa77 = np.where(shelf_led, 216.0, 255.0)
    add_mat(cat21, "arc_77_builtin_reagent_fridge_wall", "嵌入式 +4°C 防雾玻璃门医用试剂冷藏柜墙块", "Built-In Glass Reagent Fridge Wall", pack_rgba(r77, g77, b77), h77, 3.0, 0.34, sr77, sg77, 40, s_a=sa77, summary="竖叠两格即成嵌入式试剂冷柜墙! | 316L拉丝钢门框(G:230) + 防雾玻璃门与内部冷白层架灯条(A:216)")

    # ARC-78: Cleanroom Room-Pressure OLED & RFID Access Wall
    pad = (u > 0.30) & (u < 0.70) & (v > 0.24) & (v < 0.76)
    oled_bar = (u > 0.35) & (u < 0.65) & ((np.abs(v - 0.36) < 0.028) | (np.abs(v - 0.44) < 0.015))
    rfid_ring = np.abs(np.sqrt((u - 0.5) ** 2 + (v - 0.62) ** 2) - 0.065) < 0.011
    h78 = np.where(pad, 0.92, 0.86 - 0.12 * (seam < 0.012) + 0.03 * n3)
    r78 = np.where(oled_bar | rfid_ring, 112.0, np.where(pad, 20.0, 241.0 + 5 * (n2 - 0.5)))
    g78 = np.where(oled_bar | rfid_ring, 236.0, np.where(pad, 26.0, 243.0 + 5 * (n2 - 0.5)))
    b78 = np.where(oled_bar | rfid_ring, 255.0, np.where(pad, 36.0, 246.0 + 5 * (n2 - 0.5)))
    sr78 = np.where(pad, 244.0, 168.0 + 10 * (n3 - 0.5))
    sa78 = np.where(oled_bar | rfid_ring, 224.0, 255.0)
    add_mat(cat21, "arc_78_pressure_oled_rfid_wall", "洁净室门旁微压差 OLED 数显与门禁刷卡墙块", "Cleanroom Pressure OLED & RFID Wall", pack_rgba(r78, g78, b78), h78, 2.5, 0.28, sr78, 12, 16, s_a=sa78, summary="每间实验室门旁点睛之笔! | 丝光白墙嵌黑晶玻璃微压差显示屏与冰青感应刷卡光环(A:224)")

    # --------------------------------------------------------------------------
    # SERIES 22: TRESPA LAB WORKTOPS, POWER RACEWAYS & OPTICAL TABLES
    # --------------------------------------------------------------------------
    cat22 = "22_正八边形建筑XIV_理化实验台面插座槽与光学平台"

    # ARC-79: Trespa Matte-Black Phenolic Chemical Worktop
    core_line = (seam < 0.016)
    h79 = 0.88 * bevel + 0.08 * n3
    c79 = np.where(core_line, 86.0, 32.0 + 7 * (n3 - 0.5))
    sr79 = np.where(core_line, 118.0, 158.0 + 12 * (n3 - 0.5))
    add_mat(cat22, "arc_79_trespa_black_lab_worktop", "黑色实芯理化板(Trespa)耐强酸实验台面块", "Trespa Matte-Black Lab Worktop", pack_rgba(c79, c79 + 2, c79 + 5), h79, 2.0, 0.26, sr79, 13, 12, summary="真实生化实验室最经典黑台面! | R:158 丝滑微哑抗强酸实芯理化板 + 浅炭倒角芯线(搭配白底柜绝配)")

    # ARC-80: Pale Glacier-Blue Epoxy Resin Wet-Lab Worktop
    rim80 = (seam >= 0.015) & (seam < 0.042)
    h80 = 0.84 * bevel + 0.10 * rim80 + 0.04 * n2
    r80 = 198.0 + 6 * (n2 - 0.5) + 5 * rim80
    g80 = 216.0 + 6 * (n2 - 0.5) + 5 * rim80
    b80 = 228.0 + 6 * (n2 - 0.5) + 5 * rim80
    sr80 = 208.0 + 8 * (n2 - 0.5)
    add_mat(cat22, "arc_80_glacier_blue_epoxy_worktop", "浅冰蓝浇铸环氧树脂耐高温防溢实验台面", "Pale Glacier-Blue Epoxy Lab Worktop", pack_rgba(r80, g80, b80), h80, 2.2, 0.24, sr80, 13, 54, summary="精密仪器/分析化学台面 | 清爽浅冰蓝浇铸环氧树脂(R:208, G:13) + 防液体滑落微凸止水边")

    # ARC-81: Integrated White Ceramic Lab Sink & Drain Block
    basin81 = (np.abs(u - 0.5) < 0.34) & (np.abs(v - 0.5) < 0.28)
    drain81 = ((u - 0.5) ** 2 + (v - 0.5) ** 2) < 0.008
    drain_hole = ((u - 0.5) ** 2 + (v - 0.5) ** 2) < 0.0025
    h81 = np.where(drain_hole, 0.15, np.where(drain81, 0.52, np.where(basin81, 0.48, 0.90)))
    c81 = np.where(drain_hole, 38.0, np.where(drain81, 196.0, np.where(basin81, 228.0 + 5 * n2, 243.0 + 4 * n1)))
    sr81 = np.where(drain_hole, 30.0, np.where(drain81, 206.0, 236.0 + 6 * (n2 - 0.5)))
    sg81 = np.where(drain81 & (~drain_hole), 230.0, 14.0)
    add_mat(cat22, "arc_81_ceramic_labsink_block", "一体成型纯白耐酸陶瓷实验水槽与不锈钢滤网块", "Integrated White Ceramic Lab Sink", pack_rgba(c81, c81 + 2, c81 + 5), h81, 3.8, 0.48, sr81, sg81, 60, summary="实验台尽头直接放一块即成水槽! | 厚釉白瓷水盆凹腔(R:236) + 中心316L不锈钢排水滤圈(G:230)")

    # ARC-82: Lab Bench Power-Socket & RJ45 Data Raceway Wall
    trunk = (v > 0.38) & (v < 0.64)
    socket_box = trunk & (((np.abs(u - 0.26) < 0.09) | (np.abs(u - 0.74) < 0.09)) & (np.abs(v - 0.51) < 0.085))
    rj45_blue = trunk & (np.abs(u - 0.47) < 0.035) & (np.abs(v - 0.51) < 0.045)
    rj45_amb = trunk & (np.abs(u - 0.55) < 0.035) & (np.abs(v - 0.51) < 0.045)
    pin_hole = socket_box & (np.abs(v - 0.51) < 0.022) & ((np.abs(np.abs(u - 0.26) - 0.032) < 0.012) | (np.abs(np.abs(u - 0.74) - 0.032) < 0.012))
    h82 = np.where(pin_hole, 0.25, np.where(socket_box | rj45_blue | rj45_amb, 0.94, np.where(trunk, 0.90 + 0.04 * brush_h, 0.84 + 0.03 * n3)))
    r82 = np.where(pin_hole, 36.0, np.where(rj45_blue, 34.0, np.where(rj45_amb, 232.0, np.where(socket_box, 245.0, np.where(trunk, 204.0 + 12 * (brush_h - 0.5), 241.0)))))
    g82 = np.where(pin_hole, 38.0, np.where(rj45_blue, 108.0, np.where(rj45_amb, 158.0, np.where(socket_box, 247.0, np.where(trunk, 209.0 + 12 * (brush_h - 0.5), 243.0)))))
    b82 = np.where(pin_hole, 42.0, np.where(rj45_blue, 218.0, np.where(rj45_amb, 36.0, np.where(socket_box, 250.0, np.where(trunk, 216.0 + 12 * (brush_h - 0.5), 246.0)))))
    sr82 = np.where(trunk & (~socket_box) & (~pin_hole), 202.0, 174.0 + 10 * (n3 - 0.5))
    sg82 = np.where(trunk & (~socket_box) & (~rj45_blue) & (~rj45_amb) & (~pin_hole), 232.0, 12.0)
    add_mat(cat22, "arc_82_bench_power_data_raceway", "实验台上方阳极铝电源插座与科研网口线槽墙", "Lab Bench Power & RJ45 Data Raceway", pack_rgba(r82, g82, b82), h82, 3.3, 0.40, sr82, sg82, 16, summary="实验台背墙真实细节拉满! | 丝光白墙横向贯通阳极银铝电气桥架(G:232) + 五孔防溅插座与蓝黄网口")

    # ARC-83: Biosafety Cabinet Perforated 316L Laminar Deck
    slot83 = ((seam_y < 0.14) & (seam_y > 0.04) & (((u * 24.0) % 1.0) < 0.55) & (seam_x > 0.08))
    h83 = np.where(slot83, 0.20, 0.86 * bevel + 0.12 * brush_h)
    c83 = np.where(slot83, 44.0, 204.0 + 18 * (brush_h - 0.5))
    sr83 = np.where(slot83, 35.0, 212.0 + 14 * (brush_h - 0.5))
    sg83 = np.where(slot83, 12.0, 230.0)
    add_mat(cat22, "arc_83_biosafety_316l_laminar_deck", "无菌生物安全柜 316L 不锈钢负压抽风台面块", "Biosafety Cabinet 316L Laminar Deck", pack_rgba(c83, c83 + 4, c83 + 9), h83, 3.4, 0.44, sr83, sg83, 0, summary="生物安全操作台面 | 高洁净镜面拉丝316L不锈钢(R:212/G:230) + 前后沿负压风幕吸风栅孔")

    # ARC-84: M6 Tapped Stainless Optical Laser Breadboard
    ox = ((u * 16.0) % 1.0) - 0.5
    oy = ((v * 16.0) % 1.0) - 0.5
    m6_hole = (ox * ox + oy * oy < 0.048) & (seam > 0.04)
    chamf84 = (ox * ox + oy * oy < 0.085) & (~m6_hole) & (seam > 0.04)
    h84 = np.where(m6_hole, 0.18, np.where(chamf84, 0.72, 0.90 + 0.08 * brush_h))
    c84 = np.where(m6_hole, 46.0, 188.0 + 18 * (brush_h - 0.5) + 12 * chamf84)
    sr84 = np.where(m6_hole, 36.0, 208.0 + 14 * (brush_h - 0.5))
    sg84 = np.where(m6_hole, 12.0, 230.0)
    add_mat(cat22, "arc_84_optical_laser_breadboard", "激光物理实验室 M6 阵列螺纹孔不锈钢光学平台", "M6 Tapped Stainless Optical Breadboard", pack_rgba(c84, c84 + 3, c84 + 7), h84, 3.6, 0.48, sr84, sg84, 0, summary="光学/激光八角实验室灵魂台面! | 精磨导磁不锈钢平面(G:230) + 16×16精密倒角M6螺纹安装孔阵")

    # --------------------------------------------------------------------------
    # SERIES 23: 4F APEX COMMAND: AI SERVER RACKS, VIDEO-WALL & HERRINGBONE OAK
    # --------------------------------------------------------------------------
    cat23 = "23_正八边形建筑XV_四楼核心中枢AI机柜与人字拼木地板"

    # ARC-85: Flush AI Server-Rack Hex-Mesh Door & Cyan LED
    rk_frame = seam_x < 0.08
    led_bar85 = (u > 0.09) & (u < 0.125) & (v > 0.08) & (v < 0.92)
    hx85 = ((u * 32.0) % 1.0 - 0.5) ** 2 + ((v * 32.0) % 1.0 - 0.5) ** 2 < 0.11
    in_mesh = (~rk_frame) & (~led_bar85)
    h85 = np.where(rk_frame, 0.94, np.where(led_bar85, 0.88, np.where(in_mesh & hx85, 0.24, 0.78)))
    r85 = np.where(led_bar85, 96.0, np.where(rk_frame, 44.0 + 8 * brush_v, np.where(hx85, 18.0, 52.0)))
    g85 = np.where(led_bar85, 232.0, np.where(rk_frame, 48.0 + 8 * brush_v, np.where(hx85, 22.0, 56.0)))
    b85 = np.where(led_bar85, 255.0, np.where(rk_frame, 56.0 + 8 * brush_v, np.where(hx85, 28.0, 64.0)))
    sr85 = np.where(led_bar85, 236.0, np.where(rk_frame, 182.0, np.where(hx85, 32.0, 168.0)))
    sg85 = np.where(rk_frame | (in_mesh & (~hx85)), 230.0, 12.0)
    sa85 = np.where(led_bar85, 226.0, 255.0)
    add_mat(cat23, "arc_85_ai_server_rack_mesh_door", "四楼中枢黑铝蜂窝网孔 AI 服务器机柜门(带冰青灯条)", "AI Server-Rack Hex-Mesh Door Block", pack_rgba(r85, g85, b85), h85, 3.8, 0.48, sr85, sg85, 0, s_a=sa85, summary="四楼核心机房叠摆即成超算机柜阵列! | 黑阳极金属网孔门(G:230) + 竖向冰青呼吸状态灯条(A:226)")

    # ARC-86: Fiber-Optic Patch-Panel Smoked Glass Rack Block
    sm_frame = seam < 0.065
    u_blade = (((v * 8.0) % 1.0) > 0.16) & (~sm_frame)
    port_dot = u_blade & ((((u * 24.0) % 1.0) < 0.35)) & ((((v * 8.0) % 1.0) > 0.42) & (((v * 8.0) % 1.0) < 0.68)) & (u > 0.14) & (u < 0.86)
    is_amb = (((np.floor(u * 24.0) + np.floor(v * 8.0)) % 5) == 0) & port_dot
    h86 = np.where(sm_frame, 0.94, 0.82)
    r86 = np.where(is_amb, 250.0, np.where(port_dot, 48.0, np.where(sm_frame, 48.0, 24.0 + 12 * u_blade)))
    g86 = np.where(is_amb, 178.0, np.where(port_dot, 246.0, np.where(sm_frame, 52.0, 28.0 + 14 * u_blade)))
    b86 = np.where(is_amb, 38.0, np.where(port_dot, 152.0, np.where(sm_frame, 60.0, 36.0 + 16 * u_blade)))
    sr86 = np.where(sm_frame, 184.0, 246.0 - 4 * n2)
    sg86 = np.where(sm_frame, 230.0, 13.0)
    sa86 = np.where(port_dot, 224.0, 255.0)
    add_mat(cat23, "arc_86_fiber_patch_smoked_rack", "烟熏钢化玻璃门光纤交换机柜(带翠绿琥珀状态灯阵)", "Fiber-Optic Smoked-Glass Server Rack", pack_rgba(r86, g86, b86), h86, 2.4, 0.28, sr86, sg86, 0, s_a=sa86, summary="机房高颜值细节块 | 高反烟熏黑玻璃柜门(R:246)透出内部8层刀片服务器翠绿/琥珀光纤指示灯阵(A:224)")

    # ARC-87: 4F Command Room Deep-Navy Acoustic Fabric Wall
    weave87 = 0.5 + 0.25 * np.sin(u * math.pi * 96.0) + 0.25 * np.sin(v * math.pi * 96.0)
    alu_div = seam < 0.018
    h87 = np.where(alu_div, 0.90, 0.62 + 0.22 * weave87 + 0.08 * n2)
    r87 = np.where(alu_div, 196.0, 26.0 + 12 * weave87 + 6 * (n2 - 0.5))
    g87 = np.where(alu_div, 202.0, 44.0 + 16 * weave87 + 6 * (n2 - 0.5))
    b87 = np.where(alu_div, 210.0, 82.0 + 24 * weave87 + 8 * (n2 - 0.5))
    sr87 = np.where(alu_div, 204.0, 64.0 + 16 * weave87)
    sg87 = np.where(alu_div, 232.0, 9.0)
    add_mat(cat23, "arc_87_command_navy_acoustic_wall", "四楼指挥大厅深海蓝经纬吸音软包嵌银铝墙块", "4F Command Deep-Navy Acoustic Wall", pack_rgba(r87, g87, b87), h87, 3.0, 0.36, sr87, sg87, 52, summary="四楼核心指挥室墙面 | AS深海蓝精密编织吸音布面(R:64/孔隙B:52) + 极细拉丝银铝嵌缝(G:232)")

    # ARC-88: Bezel-Less Command Video-Wall Telemetry Screen
    bez88 = seam < 0.008
    grid88 = ((np.abs((u * 8.0) % 1.0 - 0.5) > 0.465) | (np.abs((v * 8.0) % 1.0 - 0.5) > 0.465)) & (~bez88)
    wave_y = 0.52 + 0.14 * np.sin(u * math.pi * 4.0) * np.cos(u * math.pi * 10.0)
    wave_line = (np.abs(v - wave_y) < 0.016) & (~bez88)
    ring88 = (np.abs(np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2) - 0.26) < 0.010)
    em88 = np.clip(wave_line * 1.0 + ring88 * 0.85 + grid88 * 0.35, 0.0, 1.0)
    h88 = np.where(bez88, 0.72, 0.90)
    r88 = 12.0 + 148.0 * em88
    g88 = 18.0 + 224.0 * em88
    b88 = 28.0 + 227.0 * em88
    sr88 = np.where(bez88, 80.0, 248.0 - 4 * n2)
    sa88 = np.where(em88 > 0.18, np.clip(226.0 * em88, 90.0, 236.0), 255.0)
    add_mat(cat23, "arc_88_command_videowall_screen", "四楼指挥室极窄边无缝拼接监控遥测大屏墙块", "Bezel-Less Command Video-Wall Block", pack_rgba(r88, g88, b88), h88, 1.6, 0.18, sr88, 13, 0, s_a=sa88, summary="拼成3×2即成指挥中心巨幕墙! | 1mm极窄缝高反OLED黑晶屏(R:248) + 冰青科研波形与环网遥测发光线")

    # ARC-89: Executive Scandinavian Pale-Oak Herringbone Floor
    # Seamless herringbone parquet pattern
    col_idx = np.floor(u * 8.0).astype(np.int32)
    dir_sign = np.where((col_idx % 2) == 0, 1.0, -1.0)
    plank_coord = (v * 8.0 + dir_sign * (u * 8.0 % 1.0))
    plank_id = np.floor(plank_coord).astype(np.int32)
    p_edge = ((plank_coord % 1.0) < 0.055) | (((u * 8.0) % 1.0) < 0.055)
    p_rand = ((col_idx * 37 + plank_id * 91) & 15).astype(np.float32) / 15.0
    oak_g = 0.5 + 0.5 * np.sin(((v + dir_sign * u) * 40.0 + 0.6 * n2) * math.pi * 2.0)
    h89 = np.where(p_edge, 0.62, 0.86 + 0.06 * oak_g)
    r89 = np.where(p_edge, 146.0, 214.0 + 18 * (p_rand - 0.5) + 12 * (oak_g - 0.5))
    g89 = np.where(p_edge, 128.0, 192.0 + 16 * (p_rand - 0.5) + 11 * (oak_g - 0.5))
    b89 = np.where(p_edge, 102.0, 158.0 + 14 * (p_rand - 0.5) + 9 * (oak_g - 0.5))
    sr89 = np.where(p_edge, 96.0, 182.0 + 12 * (oak_g - 0.5) + 8 * (p_rand - 0.5))
    add_mat(cat23, "arc_89_pale_oak_herringbone_floor", "四楼行政高管区北欧暖白橡木人字拼清漆地板", "Scandinavian Pale-Oak Herringbone Floor", pack_rgba(r89, g89, b89), h89, 2.6, 0.30, sr89, 12, 26, summary="4F院长层专属温润地面 | 天然浅白橡木人字拼木纹 + R:182 丝缎半哑木蜡清漆光泽")

    # ARC-90: 4F Panoramic Anti-Glare Tilt-Mullion Curtain Glass (Translucent!)
    sil_edge = seam < 0.026
    ar_tint = 0.5 + 0.5 * np.sin((u * 2.0 - v) * math.pi * 2.0)
    h90 = np.where(sil_edge, 0.94, 0.82)
    r90 = np.where(sil_edge, 206.0, 194.0 + 10 * ar_tint)
    g90 = np.where(sil_edge, 204.0, 224.0 + 8 * ar_tint)
    b90 = np.where(sil_edge, 198.0, 240.0 + 6 * ar_tint)
    a90 = np.where(sil_edge, 255.0, 60.0)
    sr90 = np.where(sil_edge, 208.0, 252.0 - 4 * n2)
    sg90 = np.where(sil_edge, 255.0, 10.0)
    add_mat(cat23, "arc_90_panoramic_antiglare_glass", "四楼八角观景廊香槟银窄边防眩光全景玻璃幕墙", "4F Panoramic Anti-Glare Curtain Glass", pack_rgba(r90, g90, b90, a90), h90, 2.1, 0.22, sr90, sg90, 0, summary="四楼环绕全景落地窗薄板(Alpha:60) | 极窄香槟银结构边(G:255) + 防眩增透微蓝钢化玻璃(G:10)")

    # --------------------------------------------------------------------------
    # SERIES 24: STAIRWELLS, FIRE CABINETS & 3F/4F ROOFTOP TPO / SOLAR SYSTEMS
    # --------------------------------------------------------------------------
    cat24 = "24_正八边形建筑XVI_楼梯间机电与3F4F屋顶光伏系统"

    # ARC-91: Stairwell Anti-Slip Quartz-Epoxy Landing Floor
    margin91 = (seam > 0.06) & (seam < 0.095)
    q_grit = value_noise_periodic(u, v, 96, seed=9101)
    h91 = 0.76 + 0.18 * q_grit + 0.03 * margin91
    c91 = np.where(margin91, 238.0, 188.0 + 18 * (q_grit - 0.5))
    sr91 = np.where(margin91, 186.0, 146.0 + 20 * (q_grit - 0.5))
    add_mat(cat24, "arc_91_stairwell_quartz_epoxy_floor", "疏散楼梯间珍珠灰石英砂防滑环氧休息平台地坪", "Stairwell Anti-Slip Quartz-Epoxy Floor", pack_rgba(c91, c91 + 3, c91 + 6), h91, 2.8, 0.30, sr91, 12, 18, summary="八角楼疏散楼梯间平台 | 耐磨珍珠灰播撒石英砂微粗防滑环氧地坪(R:146) + 洁白安全边界线")

    # ARC-92: Recessed Stainless Fire-Hydrant Cabinet Wall
    fh_door = (u > 0.22) & (u < 0.78) & (v > 0.10) & (v < 0.90)
    fh_win = (u > 0.58) & (u < 0.70) & (v > 0.20) & (v < 0.80)
    fh_red = fh_door & (v > 0.46) & (v < 0.53) & (~fh_win)
    fh_gap = (np.abs(np.abs(u - 0.5) - 0.28) < 0.009) & (v > 0.10) & (v < 0.90)
    h92 = np.where(fh_gap, 0.35, np.where(fh_win, 0.74, np.where(fh_door, 0.92 + 0.04 * brush_v, 0.86 + 0.03 * n3)))
    r92 = np.where(fh_red, 206.0, np.where(fh_win, 142.0, np.where(fh_door, 204.0 + 14 * (brush_v - 0.5), 241.0 + 5 * (n2 - 0.5))))
    g92 = np.where(fh_red, 34.0, np.where(fh_win, 48.0, np.where(fh_door, 209.0 + 14 * (brush_v - 0.5), 243.0 + 5 * (n2 - 0.5))))
    b92 = np.where(fh_red, 48.0, np.where(fh_win, 54.0, np.where(fh_door, 216.0 + 14 * (brush_v - 0.5), 246.0 + 5 * (n2 - 0.5))))
    sr92 = np.where(fh_win, 248.0, np.where(fh_door, 206.0, 168.0 + 10 * (n3 - 0.5)))
    sg92 = np.where(fh_door & (~fh_win) & (~fh_red), 230.0, 12.0)
    add_mat(cat24, "arc_92_fire_hydrant_cabinet_wall", "走廊/楼梯间嵌入式拉丝不锈钢消火栓暗门墙块", "Recessed Stainless Fire-Hydrant Wall", pack_rgba(r92, g92, b92), h92, 3.0, 0.36, sr92, sg92, 16, summary="公建走廊真实感标配! | 丝光白墙平齐内嵌316L拉丝钢消火栓门(G:230) + 竖条玻璃视窗 + 绯红警示带")

    # ARC-93: Flush Cleanroom Electrical Breaker-Cabinet Wall
    ep_door = (u > 0.20) & (u < 0.80) & (v > 0.16) & (v < 0.84)
    ep_latch = (np.abs(u - 0.72) < 0.025) & (np.abs(v - 0.50) < 0.065)
    ep_led = ((u - 0.30) ** 2 + (v - 0.26) ** 2) < 0.0007
    h93 = np.where(ep_latch, 0.96, np.where(ep_door, 0.90 - 0.22 * ((np.abs(u - 0.20) < 0.01) | (np.abs(u - 0.80) < 0.01)), 0.86 + 0.03 * n3))
    r93 = np.where(ep_led, 46.0, np.where(ep_latch, 198.0, np.where(ep_door, 212.0 + 6 * (n3 - 0.5), 241.0)))
    g93 = np.where(ep_led, 244.0, np.where(ep_latch, 204.0, np.where(ep_door, 217.0 + 6 * (n3 - 0.5), 243.0)))
    b93 = np.where(ep_led, 128.0, np.where(ep_latch, 212.0, np.where(ep_door, 224.0 + 6 * (n3 - 0.5), 246.0)))
    sr93 = np.where(ep_latch, 210.0, np.where(ep_door, 162.0 + 10 * (n3 - 0.5), 168.0 + 8 * (n3 - 0.5)))
    sg93 = np.where(ep_latch, 230.0, 12.0)
    sa93 = np.where(ep_led, 226.0, 255.0)
    add_mat(cat24, "arc_93_electrical_breaker_wall", "洁净区平齐嵌入式冷灰强弱电配电柜门墙块", "Flush Electrical Breaker-Cabinet Wall", pack_rgba(r93, g93, b93), h93, 2.8, 0.34, sr93, sg93, 16, s_a=sa93, summary="设备走廊/实验室门口细节 | 白墙平齐嵌入冷灰静电喷涂配电箱门 + 不锈钢平面锁扣 + 电源绿灯(A:226)")

    # ARC-94: 3F/4F Rooftop Cool-White TPO Waterproof Membrane
    weld_s = (np.abs(u - 0.5) < 0.018) | (seam_x < 0.014)
    scrim = 0.5 + 0.25 * np.sin(u * math.pi * 128.0) + 0.25 * np.sin(v * math.pi * 128.0)
    h94 = 0.80 + 0.10 * weld_s + 0.06 * scrim + 0.06 * n2
    c94 = 224.0 + 8.0 * weld_s + 8.0 * (n2 - 0.5)
    sr94 = 144.0 + 14.0 * (n3 - 0.5) + 12.0 * weld_s
    add_mat(cat24, "arc_94_rooftop_tpo_membrane", "3F/4F 八角平屋顶高反射浅灰 TPO 防水卷材块", "3F/4F Rooftop Cool-White TPO Membrane", pack_rgba(c94, c94 + 3, c94 + 6), h94, 2.4, 0.28, sr94, 12, 22, summary="3F/4F八角大楼平屋顶主力铺装! | 现代公建真实浅冷灰TPO热风焊接防水屋面卷材(R:144, 告别原版石头屋顶!)")

    # ARC-95: Rooftop Anodized Aluminum Catwalk Grating Block
    gr_bar = (((v * 16.0) % 1.0) > 0.26) | (seam_x < 0.06) | (np.abs(u - 0.5) < 0.03)
    serr = 0.5 + 0.5 * np.sin(u * math.pi * 64.0)
    h95 = np.where(gr_bar, 0.86 + 0.08 * serr, 0.16)
    c95 = np.where(gr_bar, 198.0 + 18 * (brush_h - 0.5) + 8 * serr, 44.0)
    sr95 = np.where(gr_bar, 196.0 + 14 * (brush_h - 0.5), 35.0)
    sg95 = np.where(gr_bar, 232.0, 12.0)
    add_mat(cat24, "arc_95_rooftop_aluminum_catwalk", "3F/4F 屋顶设备区防滑齿纹阳极铝检修步道格栅", "Rooftop Aluminum Catwalk Grating", pack_rgba(c95, c95 + 3, c95 + 7), h95, 4.0, 0.54, sr95, sg95, 0, summary="屋顶机电检修走道 | 阳极银铝防滑齿纹格栅条(R:196/G:232) + 下层深阴影镂空感(高AO/POM)")

    # ARC-96: Rooftop Monocrystalline Deep-Blue Solar PV Panel
    pv_frame = seam < 0.036
    cell_grid = ((np.abs((u * 4.0) % 1.0 - 0.5) > 0.47) | (np.abs((v * 4.0) % 1.0 - 0.5) > 0.47)) & (~pv_frame)
    busbar = (((u * 24.0) % 1.0) < 0.07) & (~pv_frame) & (~cell_grid)
    h96 = np.where(pv_frame, 0.96, 0.86 - 0.03 * cell_grid)
    r96 = np.where(pv_frame, 206.0, np.where(cell_grid, 196.0, np.where(busbar, 212.0, 18.0 + 8 * n2)))
    g96 = np.where(pv_frame, 212.0, np.where(cell_grid, 204.0, np.where(busbar, 218.0, 38.0 + 12 * n2)))
    b96 = np.where(pv_frame, 218.0, np.where(cell_grid, 214.0, np.where(busbar, 226.0, 108.0 + 22 * n2)))
    sr96 = np.where(pv_frame, 202.0, 246.0 - 4 * n2)
    sg96 = np.where(pv_frame, 232.0, np.where(busbar, 237.0, 16.0))
    add_mat(cat24, "arc_96_rooftop_solar_pv_panel", "3F 副楼屋顶深宝蓝单晶硅太阳能光伏玻璃阵列块", "Rooftop Monocrystalline Solar PV Panel", pack_rgba(r96, g96, b96), h96, 2.3, 0.24, sr96, sg96, 0, summary="从4F主楼俯瞰两栋3F副楼屋顶颜值杀器! | 钢化减反玻璃下深宝蓝单晶硅电池片(R:246) + 纯银汇流栅线(G:237)")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    OUT_PACK_DIR.mkdir(parents=True, exist_ok=True)
    mats = build_octagon_36(size=args.size)
    print(f"Built {len(mats)} Octagonal Lab blocks at {args.size}x{args.size}. Saving 108 PNGs & auditing...")

    m108_path = REPO_DIR / "07_LabPBR光影材质库" / "labpbr_108_materials_manifest.json"
    base_manifest = json.loads(m108_path.read_text(encoding="utf-8")) if m108_path.exists() else []
    base_manifest = [x for x in base_manifest if x["index"] <= 108]

    oct_manifest = []
    for offset, m in enumerate(mats, 1):
        idx = 108 + offset
        cat_dir = OUT_PACK_DIR / m["folder"]
        cat_dir.mkdir(parents=True, exist_ok=True)
        stem = m["id"]
        Image.fromarray(m["albedo"], mode="RGBA").save(cat_dir / f"{stem}.png")
        Image.fromarray(m["normal"], mode="RGBA").save(cat_dir / f"{stem}_n.png")
        Image.fromarray(m["specular"], mode="RGBA").save(cat_dir / f"{stem}_s.png")

        if not audit_pair(m["normal"], m["specular"]):
            raise RuntimeError(f"LabPBR audit failed on {stem}!")

        s_arr = m["specular"]
        oct_manifest.append(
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

    full_144 = base_manifest + oct_manifest
    m144_path = REPO_DIR / "07_LabPBR光影材质库" / "labpbr_144_materials_manifest.json"
    m144_path.write_text(json.dumps(full_144, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render Octagon Lab 36-Block Matrix Poster (No.109..144)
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

    draw.text((24, 22), "《深度作战 · Deep Combat》正八边形三塔研究所专属建筑方块 LabPBR 总览 IV (No.109–144)", fill=(238, 243, 250), font=font_title)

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

        info = oct_manifest[i]
        short_zh = m["zh"].split("(")[0].split("（")[0]
        draw.text((x0 + 14, y0 + 12), f"{info['index']:03d} {short_zh}", fill=(235, 240, 248), font=font_label)
        spec_txt = f"R:{info['R_smooth_median']} G:{info['G_f0_hcm_mode']} B:{info['B_porosity_sss_median']} A:{info['A_emissive_min']}"
        draw.text((x0 + 14, y0 + 220), spec_txt, fill=(120, 196, 255), font=font_sub)

    poster_art = ARTIFACT_DIR / "labpbr_octagon_36_matrix_overview.png"
    poster_repo = REPO_DIR / "07_LabPBR光影材质库" / "LabPBR13_正八边形研究所36款贴图实测总览图_109至144.png"
    poster.save(poster_art)
    poster.save(poster_repo)
    print(f"OCTAGON LAB AUDIT PASSED: 36/36 new pairs (total {len(full_144)} materials = 432 PNGs)!")


if __name__ == "__main__":
    main()
