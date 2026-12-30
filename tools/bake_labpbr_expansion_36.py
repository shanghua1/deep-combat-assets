import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Reuse exact periodic helpers & sphere shader from bake_labpbr_36_library
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_labpbr_36_library import (
    N,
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


def build_expansion_36():
    u, v = make_coords(N)
    n1 = fbm_periodic(u, v, 4, 4, seed=1101)
    n2 = fbm_periodic(u, v, 8, 4, seed=1202)
    n3 = fbm_periodic(u, v, 16, 3, seed=1303)
    n_hi = value_noise_periodic(u, v, 64, seed=1404)
    brush_h = anisotropic_brush(u, v, 3, 112, seed=1505)
    brush_v = anisotropic_brush(v, u, 3, 112, seed=1606)
    seam = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    bevel = np.clip(seam / 0.025, 0.0, 1.0)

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

        n_map = height_to_labpbr_normal(height, strength=n_str, ao_strength=ao_str)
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
    # SERIES 07: LUXURY JADE, NACRE & EXOTIC MINERALS (07_奢华玉石母贝与矿物系列)
    # --------------------------------------------------------------------------
    cat7 = "07_奢华玉石母贝与矿物系列"

    # GEM-07: Imperial Glassy Emerald Jadeite
    wisp = fbm_periodic(u + 0.08 * n1, v + 0.08 * n2, 4, 4, seed=1701)
    h = 0.86 * bevel + 0.08 * wisp + 0.03 * n3
    alb = pack_rgba(10.0 + 18 * wisp, 152.0 + 54 * wisp, 78.0 + 34 * wisp)
    sr = 244.0 + 8.0 * (wisp - 0.5)
    add_mat(cat7, "gem_07_imperial_glassy_jadeite", "老坑玻璃种帝王绿翡翠", "Imperial Glassy Emerald Jadeite", alb, h, 1.6, 0.20, sr, 16, 248, summary="R:244 温润玻璃种满绿 | G:16 翡翠F0 | B:248 极强深绿玉石SSS")

    # GEM-08: Mutton-Fat White Hetian Nephrite Jade
    felt = 0.6 * n1 + 0.4 * n2
    h = 0.84 * bevel + 0.12 * felt
    alb = pack_rgba(241.0 + 7 * (felt - 0.5), 239.0 + 7 * (felt - 0.5), 229.0 + 8 * (felt - 0.5))
    sr = 196.0 + 14.0 * (felt - 0.5)
    add_mat(cat7, "gem_08_mutton_fat_white_jade", "和田羊脂白玉温润脂光", "Mutton-Fat White Hetian Nephrite Jade", alb, h, 1.8, 0.22, sr, 15, 238, summary="R:196 凝脂半哑油润光泽(绝非塑料亮白) | G:15 | B:238 暖白玉SSS")

    # GEM-09: Iridescent Abalone Mother-of-Pearl Nacre
    wave = np.sin((u * 3.0 + 0.35 * n1) * math.pi * 2.0) * 0.5 + 0.5
    wave2 = np.cos((v * 2.0 + 0.40 * n2) * math.pi * 2.0) * 0.5 + 0.5
    phase = (wave * 0.65 + wave2 * 0.35) * math.pi * 3.0
    r_n = 196.0 + 44.0 * np.sin(phase)
    g_n = 216.0 + 32.0 * np.sin(phase + 2.1)
    b_n = 228.0 + 26.0 * np.sin(phase + 4.2)
    h = 0.80 * bevel + 0.14 * wave + 0.06 * n2
    sr = 238.0 + 10.0 * (wave - 0.5)
    add_mat(cat7, "gem_09_abalone_mother_of_pearl", "深海鲍贝虹彩珍珠母贝镶嵌", "Iridescent Abalone Mother-of-Pearl", pack_rgba(r_n, g_n, b_n), h, 2.1, 0.24, sr, 18, 175, summary="定制枪柄/礼盒镶嵌 | R:238 粉青紫薄膜干涉珠光 | G:18 | B:175 母贝层SSS")

    # GEM-10: Royal Lapis Lazuli with Pyrite Gold Specks
    calcite = np.clip((fbm_periodic(u, v, 4, 4, seed=1719) - 0.64) * 3.2, 0.0, 1.0)
    pyrite = (value_noise_periodic(u, v, 48, seed=1723) > 0.83).astype(np.float32)
    h = 0.80 * bevel + 0.12 * n2 + 0.08 * pyrite
    r_lp = np.where(pyrite > 0.5, 228.0, 22.0 + 18 * n1 + 175 * calcite)
    g_lp = np.where(pyrite > 0.5, 192.0, 48.0 + 24 * n1 + 165 * calcite)
    b_lp = np.where(pyrite > 0.5, 96.0, 168.0 + 38 * n1 + 65 * calcite)
    sr = np.where(pyrite > 0.5, 230.0, 212.0 + 14 * (n2 - 0.5) - 24 * calcite)
    sg = np.where(pyrite > 0.5, 231.0, 15.0)
    add_mat(cat7, "gem_10_lapis_lazuli_pyrite", "阿富汗帝王青金石嵌黄铁矿金星", "Royal Lapis Lazuli with Pyrite Gold", pack_rgba(r_lp, g_lp, b_lp), h, 2.4, 0.28, sr, sg, 45, summary="浓群青石基(R:212/G:15) + 天然闪耀黄铁矿真金属金星(R:230/G:231)")

    # GEM-11: Baltic Golden Amber with Sun-Spangle Inclusions
    f1_a, edge_a, cid_a = voronoi_periodic(u, v, cells=6, seed=1741)
    spangle = ((f1_a < 0.042) & (cid_a > 0.45)).astype(np.float32) * (1.0 - f1_a / 0.042)
    h = 0.88 * bevel + 0.07 * spangle + 0.04 * n1
    r_am = 216.0 + 36.0 * spangle + 18.0 * (n1 - 0.5)
    g_am = 122.0 + 68.0 * spangle + 22.0 * (n1 - 0.5)
    b_am = 20.0 + 34.0 * spangle + 10.0 * (n1 - 0.5)
    sr = 246.0 + 6.0 * (n2 - 0.5)
    add_mat(cat7, "gem_11_baltic_golden_amber", "波罗的海太阳花爆花金珀蜜蜡", "Baltic Golden Amber Resin", pack_rgba(r_am, g_am, b_am), h, 1.7, 0.20, sr, 14, 236, summary="R:246 通透树脂宝石光泽 | G:14 | B:236 暖金橘太阳花内裂片SSS")

    # GEM-12: Rainbow-Sheen Volcanic Black Obsidian
    dx_o = np.minimum(np.abs(u - 0.5), 1.0 - np.abs(u - 0.5))
    dy_o = np.minimum(np.abs(v - 0.5), 1.0 - np.abs(v - 0.5))
    eye_r = np.sqrt(dx_o * dx_o * 1.4 + dy_o * dy_o * 0.8) + 0.05 * n1
    sheen = np.sin(eye_r * math.pi * 14.0)
    h = 0.90 * bevel + 0.06 * np.sin(eye_r * math.pi * 10.0) + 0.03 * n2
    r_ob = 22.0 + 18.0 * np.maximum(0.0, sheen)
    g_ob = 24.0 + 22.0 * np.maximum(0.0, -sheen)
    b_ob = 30.0 + 26.0 * np.abs(sheen)
    sr = 250.0 - 12.0 * (1.0 - bevel) + 4.0 * (n2 - 0.5)
    add_mat(cat7, "gem_12_rainbow_black_obsidian", "彩虹眼火山玻璃黑曜石", "Rainbow-Sheen Volcanic Black Obsidian", pack_rgba(r_ob, g_ob, b_ob), h, 1.9, 0.22, sr, 14, 72, summary="R:250 极锐贝壳状断口火山玻璃高光 | G:14 | 同心暗紫翠虹彩眼晕")

    # --------------------------------------------------------------------------
    # SERIES 08: WEAPON COATINGS, DAMASCUS & PRECISION METALS (08_特种武器镀层与大马士革钢)
    # --------------------------------------------------------------------------
    cat8 = "08_特种武器镀层与大马士革钢"

    # MTL-07: Acid-Etched Twist Damascus Pattern Steel
    warp_u = u + 0.14 * np.sin(v * math.pi * 4.0) + 0.08 * n1
    warp_v = v + 0.14 * np.cos(u * math.pi * 4.0) + 0.08 * n2
    dam = 0.5 + 0.5 * np.sin((warp_u * 6.0 + warp_v * 4.0 + 1.8 * n1) * math.pi * 2.0)
    bright_layer = (dam > 0.48).astype(np.float32) * np.clip((dam - 0.42) / 0.16, 0.0, 1.0)
    h = 0.65 * bevel + 0.26 * bright_layer + 0.08 * brush_h
    c_dm = 76.0 * (1.0 - bright_layer) + 206.0 * bright_layer + 10.0 * (brush_h - 0.5)
    sr = 146.0 * (1.0 - bright_layer) + 226.0 * bright_layer + 10.0 * (brush_h - 0.5)
    add_mat(cat8, "mtl_07_twist_damascus_steel", "酸洗扭转瑞粉大马士革花纹钢", "Acid-Etched Twist Damascus Steel", pack_rgba(c_dm, c_dm + 3, c_dm + 8), h, 3.3, 0.38, sr, 230, 0, summary="典藏近战刀/滑套 | 高镍亮层(R:226/G:230) + 酸蚀微凹暗碳钢层(R:146/G:230)")

    # MTL-08: PVD Titanium-Nitride (TiN) Champagne-Gold Bolt Coating
    h = 0.82 * bevel + 0.16 * brush_h + 0.04 * n3
    sh = (brush_h - 0.5) * 20.0
    alb = pack_rgba(238.0 + sh, 206.0 + sh * 0.9, 118.0 + sh * 0.6)
    sr = 234.0 + (brush_h - 0.5) * 14.0
    add_mat(cat8, "mtl_08_pvd_tin_gold_coating", "PVD 氮化钛(TiN)镜面香槟金枪机镀层", "PVD Titanium-Nitride Gold Bolt Coating", alb, h, 2.2, 0.24, sr, 231, 0, summary="竞技枪机/枪管超硬镀层 | R:234 冷冽硬质香槟金高反 | G:231")

    # MTL-09: DLC Diamond-Like Carbon Satin-Black PVD Steel
    h = 0.84 * bevel + 0.12 * brush_h + 0.04 * n_hi
    sh9 = (brush_h - 0.5) * 12.0
    alb = pack_rgba(36.0 + sh9, 39.0 + sh9, 45.0 + sh9)
    sr = 184.0 + (brush_h - 0.5) * 16.0 + 18.0 * (1.0 - bevel)
    add_mat(cat8, "mtl_09_dlc_satin_black_pvd", "DLC 类金刚石碳黑丝缎战术镀层", "DLC Satin-Black PVD Tactical Steel", alb, h, 2.3, 0.28, sr, 230, 0, summary="FX定制武器/战术表壳 | R:184 丝滑深邃石墨黑真金属镀层 | G:230")

    # MTL-10: FDE Coyote-Tan Cerakote Firearm Ceramic Coating
    rec_groove = ((np.abs(v - 0.22) < 0.012) | (seam < 0.014)).astype(np.float32)
    h = 0.80 - 0.22 * rec_groove + 0.18 * n_hi
    sh10 = (n_hi - 0.5) * 14.0 - 28.0 * rec_groove
    alb = pack_rgba(169.0 + sh10, 143.0 + sh10 * 0.9, 110.0 + sh10 * 0.8)
    sr = 116.0 + 14.0 * (n_hi - 0.5) - 25.0 * rec_groove
    add_mat(cat8, "mtl_10_fde_coyote_cerakote", "军规沙黄/狼棕 Cerakote 枪械陶瓷涂层", "FDE Coyote-Tan Cerakote Coating", alb, h, 2.7, 0.34, sr, 14, 22, summary="军规聚合物陶瓷烤漆(#A98F6E) | R:116 防眩光耐磨哑光 | G:14 陶瓷涂层F0")

    # MTL-11: Diamond-Knurled Hard Chrome Machined Steel
    in_knurl = (v > 0.22) & (v < 0.78)
    kd1 = np.abs(np.sin((u + v) * math.pi * 24.0))
    kd2 = np.abs(np.sin((u - v) * math.pi * 24.0))
    knurl_pyr = kd1 * kd2
    h = np.where(in_knurl, 0.45 + 0.50 * knurl_pyr, 0.86 * bevel + 0.10 * brush_h)
    c_cr = np.where(in_knurl, 186.0 + 48.0 * knurl_pyr, 222.0 + 14.0 * (brush_h - 0.5))
    sr = np.where(in_knurl, 212.0 + 24.0 * knurl_pyr, 236.0 + 8.0 * (brush_h - 0.5))
    add_mat(cat8, "mtl_11_diamond_knurled_chrome", "精密菱形滚花防滑硬铬旋钮钢", "Diamond-Knurled Hard Chrome Steel", pack_rgba(c_cr, c_cr + 3, c_cr + 7), h, 4.2, 0.46, sr, 233, 0, summary="瞄具旋钮/保险柜拨盘 | 立体菱形防滑滚花法线 + R:232 冷亮硬铬 | G:233 铬HCM")

    # MTL-12: Anodized Crimson-Red CNC Quick-Release Aluminum
    edge_sil = seam < 0.018
    h = 0.82 * bevel + 0.14 * brush_h + 0.04 * n_hi
    r_cr = np.where(edge_sil, 222.0, 198.0 + 20 * (brush_h - 0.5))
    g_cr = np.where(edge_sil, 226.0, 28.0 + 10 * (brush_h - 0.5))
    b_cr = np.where(edge_sil, 232.0, 52.0 + 12 * (brush_h - 0.5))
    sr = np.where(edge_sil, 228.0, 198.0 + 14.0 * (brush_h - 0.5))
    sg = np.where(edge_sil, 232.0, 255.0)
    add_mat(cat8, "mtl_12_crimson_anodized_alu", "阳极氧化绯红 CNC 快拆战术铝", "Anodized Crimson-Red CNC Aluminum", pack_rgba(r_cr, g_cr, b_cr), h, 2.6, 0.28, sr, sg, 0, summary="急救拉环/气闸紧急扳手/竞技扳机 | R:198 | G:255 绯红金属反光 + CNC银亮倒角")

    # --------------------------------------------------------------------------
    # SERIES 09: ADVANCED PORCELAIN, CLOISONNE & LAB CERAMICS (09_高级陶瓷景泰蓝与骨瓷系列)
    # --------------------------------------------------------------------------
    cat9 = "09_高级陶瓷景泰蓝与骨瓷系列"

    # CER-07: FX Glacier-Blue & White Split Contour Porcelain
    split_zone = (u + 0.18 * np.sin(v * math.pi * 2.0)) > 0.52
    split_seam = np.abs((u + 0.18 * np.sin(v * math.pi * 2.0)) - 0.52) < 0.009
    topo_field = fbm_periodic(u, v, 3, 3, seed=1901)
    contour = (np.abs((topo_field * 14.0) % 1.0 - 0.5) < 0.065).astype(np.float32)
    h = 0.88 * bevel - 0.20 * split_seam - 0.04 * contour + 0.03 * n1
    r_c7 = np.where(split_seam, 130.0, np.where(split_zone, 182.0 - 16 * contour, 244.0 - 14 * contour))
    g_c7 = np.where(split_seam, 142.0, np.where(split_zone, 206.0 - 14 * contour, 246.0 - 12 * contour))
    b_c7 = np.where(split_seam, 158.0, np.where(split_zone, 228.0 - 10 * contour, 249.0 - 8 * contour))
    sr = np.where(split_seam, 165.0, 242.0 - 12.0 * contour + 5.0 * (n2 - 0.5))
    add_mat(cat9, "cer_07_fx_glacier_contour_porcelain", "FX 冰川蓝白双拼微等高线硬烤瓷", "FX Glacier-Blue & White Contour Porcelain", pack_rgba(r_c7, g_c7, b_c7), h, 2.3, 0.30, sr, 14, 92, summary="终末地/AS-R6冷调美学 | R:242 冰川蓝白拼色硬烤瓷 + 极细暗刻等高线釉纹")

    # CER-08: Imperial Cloisonné Gold-Wire Enamel Porcelain
    _, edge_cl, cid_cl = voronoi_periodic(u, v, cells=6, seed=1917)
    gold_wire = (edge_cl < 0.015).astype(np.float32)
    is_turq = cid_cl > 0.55
    h = 0.78 + 0.16 * gold_wire + 0.04 * n2
    r_c8 = np.where(gold_wire > 0.5, 246.0, np.where(is_turq, 24.0 + 18 * n1, 20.0 + 14 * n1))
    g_c8 = np.where(gold_wire > 0.5, 198.0, np.where(is_turq, 168.0 + 22 * n1, 64.0 + 20 * n1))
    b_c8 = np.where(gold_wire > 0.5, 82.0, np.where(is_turq, 162.0 + 20 * n1, 182.0 + 24 * n1))
    sr = np.where(gold_wire > 0.5, 228.0 + 10 * (brush_h - 0.5), 244.0 + 6 * (n2 - 0.5))
    sg = np.where(gold_wire > 0.5, 231.0, 15.0)
    sb = np.where(gold_wire > 0.5, 0.0, 115.0)
    add_mat(cat9, "cer_08_cloisonne_enamel_porcelain", "皇家景泰蓝掐丝金线珐琅彩瓷", "Imperial Cloisonné Gold-Wire Enamel", pack_rgba(r_c8, g_c8, b_c8), h, 3.0, 0.34, sr, sg, sb, summary="大金收藏品 | 凸起24K掐丝金线(G:231) + 宝石蓝/松石绿烧结珐琅玻璃釉(R:244/G:15/B:115)")

    # CER-09: Silicon-Nitride (Si3N4) Mirror-Satin Bearing Ceramic
    h = 0.88 * bevel + 0.08 * n2 + 0.03 * brush_h
    c_sn = 62.0 + 10.0 * (n2 - 0.5)
    sr = 226.0 + 10.0 * (n2 - 0.5)
    add_mat(cat9, "cer_09_silicon_nitride_ceramic", "航空氮化硅(Si3N4)深灰镜面结构瓷", "Silicon-Nitride Bearing Ceramic", pack_rgba(c_sn, c_sn + 3, c_sn + 7), h, 1.8, 0.24, sr, 26, 20, summary="超硬涡轮/轴承陶瓷 | R:226 冷冽高光 | G:26 高折射率非金属F0(~10.2%，非金属却极亮！)")

    # CER-10: Translucent Ultra-Thin Fine Bone China
    flute = 0.5 + 0.5 * np.sin(u * math.pi * 16.0)
    h = 0.84 * bevel + 0.10 * flute + 0.04 * n1
    alb = pack_rgba(250.0 + 4 * (flute - 0.5), 245.0 + 4 * (flute - 0.5), 234.0 + 5 * (flute - 0.5))
    sr = 240.0 + 6.0 * (n2 - 0.5)
    add_mat(cat9, "cer_10_translucent_bone_china", "高透光超薄胎奶油骨瓷", "Translucent Fine Bone China", alb, h, 2.0, 0.20, sr, 14, 182, summary="R:240 丝滑温润薄釉 | G:14 | B:182 超强暖奶油色背光透光SSS")

    # CER-11: Tenmoku Oil-Spot Iridescent Black Glaze Porcelain
    f1_tm, _, cid_tm = voronoi_periodic(u, v, cells=10, seed=1951)
    spot = ((f1_tm < (0.016 + 0.016 * cid_tm)) & (cid_tm > 0.35)).astype(np.float32)
    ring = spot * np.clip(f1_tm / 0.025, 0.0, 1.0)
    h = 0.88 * bevel - 0.04 * spot + 0.05 * n1
    r_tm = np.where(spot > 0.5, 136.0 + 70 * ring, 20.0 + 6 * n1)
    g_tm = np.where(spot > 0.5, 156.0 + 55 * ring, 21.0 + 6 * n1)
    b_tm = np.where(spot > 0.5, 198.0 + 40 * (1.0 - ring), 26.0 + 8 * n1)
    sr = np.where(spot > 0.5, 224.0, 244.0 + 6 * (n2 - 0.5))
    sg = np.where(spot > 0.5, 255.0, 15.0)
    add_mat(cat9, "cer_11_tenmoku_oilspot_glaze", "曜变建盏铁胎银蓝结晶黑釉瓷", "Tenmoku Oil-Spot Iridescent Glaze", pack_rgba(r_tm, g_tm, b_tm), h, 1.9, 0.24, sr, sg, 48, summary="大金茶盏 | 深黑厚铁釉(R:244/G:15) + 天然银蓝金结晶油滴星斑(G:255金属微晶反射)")

    # CER-12: Chemical-Resistant Lab Glazed Ceramic Benchtop
    rim = ((seam >= 0.018) & (seam < 0.045)).astype(np.float32)
    h = 0.82 * bevel + 0.12 * rim + 0.03 * n2
    c_lb = 243.0 + 5.0 * (n2 - 0.5) + 4.0 * rim
    sr = 236.0 + 6.0 * (n2 - 0.5)
    add_mat(cat9, "cer_12_lab_ceramic_benchtop", "研究所耐酸碱厚釉白瓷实验台面", "Chemical-Resistant Lab Ceramic Benchtop", pack_rgba(c_lb, c_lb + 2, c_lb + 4), h, 2.2, 0.24, sr, 14, 68, summary="湿法化学实验台 | R:236 超厚耐酸玻璃化白瓷釉 + 防溢微凸挡水沿")

    # --------------------------------------------------------------------------
    # SERIES 10: CODEX INSTITUTE ARCHITECTURE III — MARBLE, WOOD & FACADES (10_研究所透亮建筑_石材木饰与幕墙)
    # --------------------------------------------------------------------------
    cat10 = "10_研究所透亮建筑_石材木饰与幕墙"

    # ARC-13: Polished Calacatta White Marble Lobby Slab
    mv = np.abs(np.sin((u * 1.0 + v * 1.0 + 0.55 * n1 + 0.20 * n2) * math.pi * 2.0))
    vein_m = np.exp(-((mv / 0.09) ** 2))
    gold_wisp = np.exp(-(((mv - 0.05) / 0.03) ** 2)) * (n2 > 0.52)
    h = 0.88 * bevel - 0.04 * vein_m + 0.03 * n1
    r_mb = 245.0 - 42.0 * vein_m + 18.0 * gold_wisp + 5 * (n1 - 0.5)
    g_mb = 246.0 - 40.0 * vein_m + 10.0 * gold_wisp + 5 * (n1 - 0.5)
    b_mb = 248.0 - 36.0 * vein_m - 6.0 * gold_wisp + 5 * (n1 - 0.5)
    sr = 234.0 - 10.0 * vein_m + 6.0 * (n2 - 0.5)
    add_mat(cat10, "arc_13_calacatta_white_marble", "研究所大堂卡拉拉鱼肚白抛光大理石", "Polished Calacatta White Marble Slab", pack_rgba(r_mb, g_mb, b_mb), h, 1.7, 0.22, sr, 14, 108, summary="行政大堂/基座 | R:234 清透洁白大理石晶体 + 浅鸽灰微暖金流云石纹 | B:108 石材SSS")

    # ARC-14: Seamless Arctic-Light Microcement Architectural Wall
    trowel = 0.65 * fbm_periodic(u * 1.0, v * 1.0, 3, 4, seed=2011) + 0.35 * n3
    h = 0.80 * bevel + 0.18 * trowel
    c_mc = 228.0 + 14.0 * (trowel - 0.5) - 24.0 * (1.0 - bevel)
    sr = 142.0 + 18.0 * (trowel - 0.5)
    add_mat(cat10, "arc_14_arctic_light_microcement", "极地浅灰微水泥无缝现代墙地面", "Seamless Arctic-Light Microcement", pack_rgba(c_mc, c_mc + 2, c_mc + 4), h, 2.3, 0.28, sr, 11, 28, summary="极简展厅/走廊 | R:142 手工镘刀云雾丝绒微水泥漫反射 | G:11")

    # ARC-15: Light White-Ash Acoustic Wood Slat Wall Panel
    slat_x = (u * 8.0) % 1.0
    is_slat = (slat_x > 0.14) & (slat_x < 0.86)
    wood_grain = 0.5 + 0.5 * np.sin((u * 48.0 + 0.8 * brush_v + 0.5 * n1) * math.pi * 2.0)
    h = np.where(is_slat, 0.88 + 0.08 * wood_grain, 0.22 + 0.08 * n_hi)
    r_wd = np.where(is_slat, 226.0 + 16 * (wood_grain - 0.5), 54.0)
    g_wd = np.where(is_slat, 210.0 + 15 * (wood_grain - 0.5), 56.0)
    b_wd = np.where(is_slat, 184.0 + 14 * (wood_grain - 0.5), 60.0)
    sr = np.where(is_slat, 178.0 + 12 * (wood_grain - 0.5), 42.0)
    add_mat(cat10, "arc_15_white_ash_wood_slats", "北欧浅白蜡木声学格栅饰面墙板", "Light White-Ash Acoustic Wood Slats", pack_rgba(r_wd, g_wd, b_wd), h, 3.8, 0.52, sr, 12, 32, summary="研究所会议室/休息区 | 清漆浅白蜡木格栅条(R:178/G:12) + 深炭吸音毡槽(R:42/高AO)")

    # ARC-16: PVDF Silver-White Metallic Curtain-Wall Facade
    cross_j = ((seam < 0.016) | (np.abs(u - 0.5) < 0.008) | (np.abs(v - 0.5) < 0.008)).astype(np.float32)
    mica = value_noise_periodic(u, v, 96, seed=2039)
    h = 0.88 - 0.30 * cross_j + 0.06 * mica
    c_pv = np.where(cross_j > 0.5, 126.0, 232.0 + 10.0 * (mica - 0.5))
    sr = np.where(cross_j > 0.5, 86.0, 188.0 + 14.0 * (mica - 0.5))
    add_mat(cat10, "arc_16_pvdf_silver_white_facade", "外立面氟碳珠光银白铝单板幕墙", "PVDF Silver-White Metallic Facade", pack_rgba(c_pv, c_pv + 3, c_pv + 6), h, 2.8, 0.38, sr, 18, 0, summary="研究所建筑外立面大板 | R:188 氟碳云母珠光白漆 | G:18 金属珠光高F0 + 十字密封胶缝")

    # ARC-17: Cleanroom Perforated Airflow Raised Access Floor
    alu_rim = (seam < 0.032).astype(np.float32)
    slot_u = ((u * 8.0) % 1.0)
    slot_v = ((v * 16.0) % 1.0)
    in_vent_zone = (u > 0.18) & (u < 0.82) & (v > 0.18) & (v < 0.82)
    vent_slot = (in_vent_zone & (slot_u > 0.22) & (slot_u < 0.78) & (slot_v > 0.32) & (slot_v < 0.68)).astype(np.float32)
    h = np.where(alu_rim > 0.5, 0.90, np.where(vent_slot > 0.5, 0.18, 0.86 + 0.04 * n3))
    c_af = np.where(alu_rim > 0.5, 204.0, np.where(vent_slot > 0.5, 48.0, 239.0 + 6 * (n2 - 0.5)))
    sr = np.where(alu_rim > 0.5, 202.0, np.where(vent_slot > 0.5, 36.0, 196.0 + 10 * (n3 - 0.5)))
    sg = np.where(alu_rim > 0.5, 232.0, 13.0)
    add_mat(cat10, "arc_17_airflow_raised_floor", "机房/超净间架空层流穿孔通风地板", "Cleanroom Perforated Airflow Floor", pack_rgba(c_af, c_af + 2, c_af + 5), h, 3.6, 0.50, sr, sg, 14, summary="超净间/主机房地板 | 耐磨白贴面(R:196/G:13) + 铝外框(G:232) + 层流通风条孔")

    # ARC-18: Faraday-Cage RF-Shielded Honeycomb Waveguide Panel
    hx18 = (u * 20.0) % 1.0
    hy18 = (v * 18.0) % 1.0
    d18 = np.maximum(np.abs(hx18 - 0.5) * 0.866 + np.abs(hy18 - 0.5) * 0.5, np.abs(hy18 - 0.5))
    in_core = seam > 0.07
    honey_hole = (in_core & (d18 < 0.28)).astype(np.float32)
    h = np.where(honey_hole > 0.5, 0.20, 0.88 + 0.08 * brush_h)
    c_fc = np.where(honey_hole > 0.5, 58.0, 204.0 + 16 * (brush_h - 0.5))
    sr = np.where(honey_hole > 0.5, 85.0, 204.0 + 14 * (brush_h - 0.5))
    sg = np.where(honey_hole > 0.5, 230.0, 230.0)
    add_mat(cat10, "arc_18_faraday_honeycomb_shield", "电磁屏蔽室蜂窝波导不锈钢墙板", "Faraday-Cage RF Honeycomb Shield Panel", pack_rgba(c_fc, c_fc + 3, c_fc + 7), h, 4.0, 0.52, sr, sg, 0, summary="核心机密AI/量子机房 | R:204 316L拉丝钢外框 + 六角蜂窝电磁波导金属网格(G:230)")

    # --------------------------------------------------------------------------
    # SERIES 11: CODEX INSTITUTE ARCHITECTURE IV — OPTICS, CRYO & DISPLAYS (11_研究所透亮建筑_特种光学与冷冻屏)
    # --------------------------------------------------------------------------
    cat11 = "11_研究所透亮建筑_特种光学与冷冻屏"

    # ARC-19: Fluted Reeded Ribbed Architectural Glass Pane ('长虹玻璃板')
    frame_g = (seam < 0.032).astype(np.float32)
    flute_rib = np.sqrt(np.clip(1.0 - (((u * 20.0) % 1.0) * 2.0 - 1.0) ** 2, 0.0, 1.0))
    h = np.where(frame_g > 0.5, 0.96, 0.52 + 0.38 * flute_rib)
    r_19 = np.where(frame_g > 0.5, 208.0, 214.0 + 16 * flute_rib)
    g_19 = np.where(frame_g > 0.5, 214.0, 236.0 + 12 * flute_rib)
    b_19 = np.where(frame_g > 0.5, 220.0, 242.0 + 10 * flute_rib)
    a_19 = np.where(frame_g > 0.5, 255.0, 92.0 + 24 * (1.0 - flute_rib))
    sr = np.where(frame_g > 0.5, 202.0, 248.0 - 8 * (1.0 - flute_rib))
    sg = np.where(frame_g > 0.5, 232.0, 12.0)
    add_mat(cat11, "arc_19_fluted_reeded_glass_pane", "竖向长虹压花透光隔断玻璃板", "Fluted Reeded Architectural Glass Pane", pack_rgba(r_19, g_19, b_19, a_19), h, 4.2, 0.28, sr, sg, 95, summary="现代网红长虹玻璃板(Alpha:92) | 密集竖向半圆柱光学凹槽法线折射 + R:248 | G:12")

    # ARC-20: High-Lead Amber Radiation-Shielding Observation Glass
    bezel_pb = (seam < 0.045).astype(np.float32)
    h = np.where(bezel_pb > 0.5, 0.95, 0.78 + 0.03 * np.sin((u + v) * math.pi * 2.0))
    r_20 = np.where(bezel_pb > 0.5, 168.0, 238.0)
    g_20 = np.where(bezel_pb > 0.5, 174.0, 204.0)
    b_20 = np.where(bezel_pb > 0.5, 182.0, 132.0)
    a_20 = np.where(bezel_pb > 0.5, 255.0, 96.0)
    sr = np.where(bezel_pb > 0.5, 198.0, 252.0 - 4 * n2)
    sg = np.where(bezel_pb > 0.5, 230.0, 24.0)
    add_mat(cat11, "arc_20_lead_amber_radiation_glass", "防辐射高铅香槟琥珀厚观察窗玻璃", "High-Lead Amber Radiation Glass", pack_rgba(r_20, g_20, b_20, a_20), h, 2.4, 0.26, sr, sg, 0, summary="高危核医学/高能舱观察窗 | 香槟琥珀铅玻璃(Alpha:96, R:252, G:24 超高玻璃折射率F0!)")

    # ARC-21: One-Way Solar-Silver Reflective Curtain Glass Pane
    h = np.where(frame_g > 0.5, 0.95, 0.80 + 0.02 * n1)
    r_21 = np.where(frame_g > 0.5, 192.0, 168.0 + 10 * n1)
    g_21 = np.where(frame_g > 0.5, 198.0, 196.0 + 10 * n1)
    b_21 = np.where(frame_g > 0.5, 206.0, 218.0 + 10 * n1)
    a_21 = np.where(frame_g > 0.5, 255.0, 142.0)
    sr = np.where(frame_g > 0.5, 200.0, 252.0 - 4 * n2)
    sg = np.where(frame_g > 0.5, 232.0, 96.0)
    add_mat(cat11, "arc_21_oneway_solar_mirror_glass", "单向透视银蓝镀膜镜面幕墙玻璃板", "One-Way Solar-Silver Mirror Glass Pane", pack_rgba(r_21, g_21, b_21, a_21), h, 2.2, 0.22, sr, sg, 0, summary="建筑外幕墙/审讯观察窗 | Alpha:142 半透 + R:252 + G:96(约38%镀膜强镜面天光反射!)")

    # ARC-22: Sub-Zero Cryo-Frost & Ice-Crystal Brushed Steel
    frost_field = (1.0 - np.clip(seam / 0.28, 0.0, 1.0)) * 0.65 + 0.55 * n2 + 0.25 * n_hi
    frost = np.clip((frost_field - 0.52) * 3.0, 0.0, 1.0)
    h = 0.72 * bevel + 0.14 * brush_v * (1.0 - frost) + 0.24 * frost * (0.6 + 0.4 * n_hi)
    r_22 = (194.0 + 18 * (brush_v - 0.5)) * (1.0 - frost) + (226.0 + 18 * n_hi) * frost
    g_22 = (200.0 + 18 * (brush_v - 0.5)) * (1.0 - frost) + (240.0 + 14 * n_hi) * frost
    b_22 = (208.0 + 18 * (brush_v - 0.5)) * (1.0 - frost) + (252.0 + 3 * n_hi) * frost
    sr = (206.0 + 16 * (brush_v - 0.5)) * (1.0 - frost) + (136.0 + 24 * n_hi) * frost
    sg = np.where(frost > 0.45, 11.0, 230.0)
    sb = np.where(frost > 0.45, 212.0, 0.0)
    add_mat(cat11, "arc_22_cryo_frost_brushed_steel", "超低温冷冻舱凝霜结冰拉丝不锈钢", "Sub-Zero Cryo-Frost Brushed Steel", pack_rgba(r_22, g_22, b_22), h, 3.2, 0.32, sr, sg, sb, summary="冷冻实验室/AS-R6内壁 | 316L拉丝钢(R:206/G:230) + 边缘晶莹白霜冰晶(R:136/G:11/SSS B:212)")

    # ARC-23: Cleanroom Holographic Cyan Wayfinding OLED Panel (LabPBR Emissive!)
    grid_line = (((np.abs((u * 8.0) % 1.0 - 0.5) > 0.46) | (np.abs((v * 8.0) % 1.0 - 0.5) > 0.46)) & (seam > 0.05))
    hud_bar = ((np.abs(v - 0.5) < 0.032) & (u > 0.16) & (u < 0.84)) | ((np.abs(v - 0.34) < 0.014) & (u > 0.24) & (u < 0.68))
    glow = (hud_bar.astype(np.float32) * 1.0 + grid_line.astype(np.float32) * 0.45)
    glow = np.clip(glow, 0.0, 1.0)
    h = np.where(frame_g > 0.5, 0.94, 0.82)
    r_23 = np.where(frame_g > 0.5, 198.0, 14.0 + 145.0 * glow)
    g_23 = np.where(frame_g > 0.5, 204.0, 26.0 + 215.0 * glow)
    b_23 = np.where(frame_g > 0.5, 212.0, 44.0 + 211.0 * glow)
    sr = np.where(frame_g > 0.5, 200.0, 246.0 - 4 * n2)
    sg = np.where(frame_g > 0.5, 232.0, 13.0)
    sa = np.where(glow > 0.2, np.clip(220.0 * glow, 95.0, 235.0), 255.0)
    add_mat(cat11, "arc_23_holographic_cyan_oled", "研究所全息冰青导视 OLED 自发光屏", "Cleanroom Holographic Cyan OLED Panel", pack_rgba(r_23, g_23, b_23), h, 2.0, 0.20, sr, sg, 0, s_a=sa, summary="吊顶可编辑导视牌/终端屏 | 深蓝高反玻璃底(A:255不发光) + 锐利冰青全息刻度(A:220自发光)")

    # ARC-24: Emergency Exit Emerald Edge-Lit Acrylic Panel
    chev = (np.abs(((u - 0.5) + np.abs(v - 0.5) * 0.75)) < 0.075) & (seam > 0.08)
    border_glow = (seam > 0.055) & (seam < 0.082)
    em_mask = (chev | border_glow).astype(np.float32)
    h = np.where(frame_g > 0.5, 0.94, 0.82 - 0.08 * em_mask)
    r_24 = np.where(frame_g > 0.5, 204.0, 18.0 + 140.0 * em_mask)
    g_24 = np.where(frame_g > 0.5, 210.0, 128.0 + 125.0 * em_mask)
    b_24 = np.where(frame_g > 0.5, 216.0, 74.0 + 115.0 * em_mask)
    sr = np.where(frame_g > 0.5, 200.0, 246.0 - 6 * em_mask + 4 * (n2 - 0.5))
    sg = np.where(frame_g > 0.5, 232.0, 13.0)
    sa = np.where(frame_g > 0.5, 255.0, np.where(em_mask > 0.5, 232.0, 96.0))
    add_mat(cat11, "arc_24_exit_emerald_edgelit_sign", "安全出口翠绿导光亚克力自发光灯牌", "Emergency Exit Emerald Edge-Lit Acrylic", pack_rgba(r_24, g_24, b_24), h, 2.4, 0.22, sr, sg, 165, s_a=sa, summary="安全出口指示牌 | 激光刻蚀箭头高亮发光(A:232) + 翠绿亚克力导光板柔光(A:96)")

    # --------------------------------------------------------------------------
    # SERIES 12: TREASURE VELVET, MEDICAL GLASS & LUXURY PLINTHS (12_藏品丝绒医用玻璃与底座系列)
    # --------------------------------------------------------------------------
    cat12 = "12_藏品丝绒医用玻璃与底座系列"

    # SPC-01: Royal Midnight-Blue Velvet Jewelry Case Liner
    pile = 0.55 * n_hi + 0.45 * fbm_periodic(u, v, 6, 4, seed=2201)
    crush = np.sin((u * 2.0 + 0.6 * n1) * math.pi * 2.0) * 0.5 + 0.5
    h = 0.50 + 0.34 * pile + 0.16 * crush
    r_v = 16.0 + 14.0 * crush + 8.0 * (pile - 0.5)
    g_v = 26.0 + 20.0 * crush + 10.0 * (pile - 0.5)
    b_v = 56.0 + 36.0 * crush + 16.0 * (pile - 0.5)
    sr = 42.0 + 22.0 * crush + 12.0 * (pile - 0.5)
    add_mat(cat12, "spc_01_midnight_blue_velvet", "皇家深海蓝丝绒珠宝首饰盒内衬", "Royal Midnight-Blue Velvet Case Liner", pack_rgba(r_v, g_v, b_v), h, 3.4, 0.44, sr, 8, 62, summary="红宝石袖扣/大金内衬 | R:42 超柔吸光绒面 | G:8 低F0 + B:62 微绒毛孔隙边缘柔光")

    # SPC-02: Borosilicate Pharmaceutical Syringe & Vial Glass
    tick = ((np.abs(u - 0.48) < 0.055) & (((v * 20.0) % 1.0) < 0.08) & (v > 0.15) & (v < 0.85)).astype(np.float32)
    h = 0.80 + 0.04 * tick + 0.02 * np.sin(u * math.pi * 2.0)
    r_s2 = np.where(tick > 0.5, 245.0, 224.0)
    g_s2 = np.where(tick > 0.5, 248.0, 238.0)
    b_s2 = np.where(tick > 0.5, 252.0, 244.0)
    a_s2 = np.where(tick > 0.5, 235.0, 56.0)
    sr = np.where(tick > 0.5, 165.0, 253.0 - 4 * n2)
    add_mat(cat12, "spc_02_borosilicate_syringe_glass", "高硼硅透明医用注射器/安瓿瓶刻度玻璃", "Borosilicate Pharmaceutical Syringe Glass", pack_rgba(r_s2, g_s2, b_s2, a_s2), h, 1.8, 0.16, sr, 12, 0, summary="医疗针管/血浆瓶 | 超薄高净度医用玻璃(Alpha:56/R:253/G:12) + 无菌白毫升刻度印刷(Alpha:235)")

    # SPC-03: Embossed Pharmaceutical Blister-Pack Aluminum Foil
    dm_emb = 0.5 + 0.5 * np.sin((u + v) * math.pi * 44.0) * np.sin((u - v) * math.pi * 44.0)
    crinkle = fbm_periodic(u, v, 5, 3, seed=2233)
    h = 0.58 + 0.24 * dm_emb + 0.18 * crinkle
    c_fo = 204.0 + 22.0 * (dm_emb - 0.5) + 18.0 * (crinkle - 0.5)
    sr = 196.0 + 22.0 * (dm_emb - 0.5) + 14.0 * (crinkle - 0.5)
    add_mat(cat12, "spc_03_blister_pack_alu_foil", "药品铝塑泡罩细菱格压纹纯铝箔", "Pharmaceutical Blister-Pack Aluminum Foil", pack_rgba(c_fo, c_fo + 2, c_fo + 5), h, 3.3, 0.34, sr, 232, 0, summary="止痛片(Analgin-6)铝箔背板 | 细密菱格热封压纹法线 + R:196 | G:232 纯铝HCM")

    # SPC-04: Piano-Lacquer Burl Walnut Trophy Display Plinth
    burl = fbm_periodic(u + 0.25 * n1, v + 0.25 * n2, 5, 4, seed=2251)
    rings_w = 0.5 + 0.5 * np.sin(burl * math.pi * 10.0)
    h = 0.90 * bevel + 0.04 * n1  # thick mirror-flat piano clearcoat over deep wood!
    r_bw = 74.0 + 78.0 * rings_w * burl
    g_bw = 42.0 + 46.0 * rings_w * burl
    b_bw = 22.0 + 24.0 * rings_w * burl
    sr = 240.0 + 6.0 * (n2 - 0.5) - 24.0 * (1.0 - bevel)
    add_mat(cat12, "spc_04_piano_lacquer_burl_walnut", "胡桃木树瘤钢琴镜面烤漆收藏底座", "Piano-Lacquer Burl Walnut Display Plinth", pack_rgba(r_bw, g_bw, b_bw), h, 1.5, 0.20, sr, 14, 48, summary="六分仪/怀表/奖章实木底座 | 深邃胡桃木瘤花纹 + 镜面钢琴透明烤漆层(R:240, G:14)")

    # SPC-05: Black-Galaxy Gold-Flecked Polished Granite Plinth
    fleck_n = value_noise_periodic(u, v, 72, seed=2267)
    gold_fleck = (fleck_n > 0.855).astype(np.float32)
    grey_grain = (n3 - 0.5) * 16.0
    h = 0.88 * bevel + 0.06 * n3 + 0.03 * gold_fleck
    r_gr = np.where(gold_fleck > 0.5, 212.0, 24.0 + grey_grain)
    g_gr = np.where(gold_fleck > 0.5, 166.0, 26.0 + grey_grain)
    b_gr = np.where(gold_fleck > 0.5, 92.0, 30.0 + grey_grain)
    sr = np.where(gold_fleck > 0.5, 242.0, 234.0 + 8.0 * (n2 - 0.5))
    sg = np.where(gold_fleck > 0.5, 231.0, 14.0)
    add_mat(cat12, "spc_05_black_galaxy_gold_granite", "黑金沙古铜云母抛光花岗岩纪念底座", "Black-Galaxy Gold-Flecked Granite Plinth", pack_rgba(r_gr, g_gr, b_gr), h, 1.9, 0.24, sr, sg, 0, summary="Codex高管桌牌(RI-01)石材底座 | 镜面纯黑花岗岩(R:234/G:14) + 天然闪金古铜辉石晶片(G:231)")

    # SPC-06: Aerospace Fluorosilicone Cryo-Seal Gasket
    lip = 0.5 + 0.5 * np.cos(v * math.pi * 12.0)
    h = 0.65 * bevel + 0.25 * lip + 0.08 * n3
    sh6 = (lip - 0.5) * 20.0 + (n3 - 0.5) * 10.0
    alb = pack_rgba(36.0 + sh6 * 0.6, 88.0 + sh6 * 0.8, 168.0 + sh6)
    sr = 118.0 + 16.0 * (n3 - 0.5) + 10.0 * lip
    add_mat(cat12, "spc_06_fluorosilicone_cryo_gasket", "航空氟硅胶超低温防水密封圈弹性体", "Aerospace Fluorosilicone Cryo-Seal Gasket", alb, h, 3.0, 0.34, sr, 11, 96, summary="安全箱O型密封条/防震垫 | R:118 柔韧半哑硅橡胶 | G:11 | B:96 橡胶边缘柔化SSS")

    return results


def main():
    OUT_PACK_DIR.mkdir(parents=True, exist_ok=True)
    mats = build_expansion_36()
    print(f"Built {len(mats)} expansion materials. Saving 108 new PNGs & auditing...")

    # Load existing 36 manifest if present
    m36_path = REPO_DIR / "07_LabPBR光影材质库" / "labpbr_36_materials_manifest.json"
    base_manifest = json.loads(m36_path.read_text(encoding="utf-8")) if m36_path.exists() else []
    base_manifest = [x for x in base_manifest if x["index"] <= 36]

    exp_manifest = []
    for offset, m in enumerate(mats, 1):
        idx = 36 + offset
        cat_dir = OUT_PACK_DIR / m["folder"]
        cat_dir.mkdir(parents=True, exist_ok=True)
        stem = m["id"]
        Image.fromarray(m["albedo"], mode="RGBA").save(cat_dir / f"{stem}.png")
        Image.fromarray(m["normal"], mode="RGBA").save(cat_dir / f"{stem}_n.png")
        Image.fromarray(m["specular"], mode="RGBA").save(cat_dir / f"{stem}_s.png")

        if not audit_pair(m["normal"], m["specular"]):
            raise RuntimeError(f"LabPBR audit failed on {stem}!")

        s_arr = m["specular"]
        exp_manifest.append(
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

    full_manifest = base_manifest + exp_manifest
    m72_path = REPO_DIR / "07_LabPBR光影材质库" / "labpbr_72_materials_manifest.json"
    m72_path.write_text(json.dumps(full_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render Expansion 36-Material Matrix Poster (37..72)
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

    draw.text((24, 22), "《深度作战 · Deep Combat》LabPBR 1.3 进阶材质库总览 II (No.37–72 · Albedo / _n / _s)", fill=(238, 243, 250), font=font_title)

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

        info = exp_manifest[i]
        draw.text((x0 + 14, y0 + 12), f"{info['index']:02d} {m['zh']}", fill=(235, 240, 248), font=font_label)
        spec_txt = f"R:{info['R_smooth_median']} G:{info['G_f0_hcm_mode']} B:{info['B_porosity_sss_median']} A:{info['A_emissive_min']}"
        draw.text((x0 + 14, y0 + 220), spec_txt, fill=(120, 196, 255), font=font_sub)

    poster_art = ARTIFACT_DIR / "labpbr_expansion_36_matrix_overview.png"
    poster_repo = REPO_DIR / "07_LabPBR光影材质库" / "LabPBR13_进阶36款程序化贴图实测总览图_37至72.png"
    poster.save(poster_art)
    poster.save(poster_repo)
    print(f"EXPANSION AUDIT PASSED: 36/36 new pairs (total {len(full_manifest)} materials = 216 PNGs)!")


if __name__ == "__main__":
    main()
