import numpy as np
import open3d as o3d
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.distance import cosine
from scipy.ndimage import label
import re
from collections import namedtuple
import warnings
import os
import matplotlib.pyplot as plt
from config import *
warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'SimHei'
# ===================== 1. 核心参数配置 =====================
# SC描述子参数
# AXIS_UNIT = np.array([0.4, 0.4])  # 笛卡尔描述子单位尺寸(m/像素)
# AXIS_RANGE = np.array([6, 6])      # 笛卡尔覆盖范围(±m)
# Z_RANGE = [0, 2]                   # Z轴过滤范围(m)
# NUM_SECTOR = 60                    # 极坐标扇区数
# NUM_RING = 20                      # 极坐标环数
# MAX_RANGE = 6                      # 极坐标最大范围(m)
# SEARCH_PIXEL = 8                   # CC 2D搜索像素范围
# GRID_STEP = 0.1                    # 点云下采样分辨率(m)

# # 候选筛选阈值
# PC_RK_THRESH = 0.1
# CC_RK_THRESH = 0.15
# PC_FULL_THRESH = 0.45
# CC_FULL_THRESH = 0.3
# FUSION_THRESH = 0.35

# 文件路径
REF_PCD_DIR = Path(r"D:\keyframe_local_clouds")
REF_PCD_NAME = "keyframe_000522.pcd"
REF_PCD_PATH = REF_PCD_DIR / REF_PCD_NAME
LOCAL_MAP_FOLDER = Path(r"D:\keyframe_local_clouds")
OUTPUT_REPORT_PATH = Path(r"D:\keyframe_local_clouds\match_result.txt")
KEYFRAMES_PATH = Path(r"D:\Desktop\课程\课题\消防巡检\code\map_pre\keyframes.txt")

# ===================== 数据结构 =====================
MatchResult = namedtuple('MatchResult', [
    'file_name', 'rot_angle', 'trans_x', 'trans_y',
    'pc_rk_dist', 'cc_rk_dist', 'pc_full_dist', 'cc_full_dist',
    'fusion_dist', 'pos_error', 'x', 'y', 'z', 'is_candidate'
])

# ===================== 工具函数 =====================
def read_keyframes_file(file_path):
    """读取关键帧位置文件"""
    df = pd.read_csv(file_path, sep=' ', header=None, dtype={
        0: float, 1: float, 2: float, 3: float,
        4: float, 5: float, 6: float, 7: float, 8: str
    })
    df.columns = ['Timestamp', 'X', 'Y', 'Z', 'Qx', 'Qy', 'Qz', 'Qw', 'Filename']
    return df

def load_pcd(pcd_path):
    """加载点云文件"""
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    return points, colors

def filter_pointcloud_by_z(points, z_range, grid_step):
    """点云预处理：下采样 + Z轴过滤"""
    # Z轴过滤
    valid_mask = (points[:, 2] >= z_range[0]) & (points[:, 2] <= z_range[1])
    filtered_points = points[valid_mask]
    
    # 体素下采样
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(filtered_points)
    pcd_down = pcd.voxel_down_sample(grid_step)
    
    return np.asarray(pcd_down.points)

def extract_file_numbers(file_names):
    """从文件名中提取数字"""
    file_nums = []
    for fname in file_names:
        matches = re.findall(r'\d+', fname)
        if matches:
            file_nums.append(int(matches[-1]))
        else:
            file_nums.append(0)
    return np.array(file_nums)

def natural_sort_files(file_names):
    """自然排序文件名"""
    file_nums = extract_file_numbers(file_names)
    sorted_idx = np.argsort(file_nums)
    return [file_names[i] for i in sorted_idx], sorted_idx

# ===================== SC描述符生成 =====================
def ptcloud2polarcontext(points, num_sector, num_ring, max_range, intensities=None):
    # 极坐标上下文描述符（严格对齐 MATLAB 版本）
    N = points.shape[0]
    if N == 0:
        return _return_zeros(num_ring, num_sector)

    has_intensity = intensities is not None and len(intensities) == N

    # --- Step 1: 极坐标转换（仅用于 valid points）---
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = np.sqrt(x**2 + y**2)
    valid_mask = (r <= max_range) & (r > 0)
    
    if not np.any(valid_mask):
        return _return_zeros(num_ring, num_sector)

    # 提取有效点
    r_valid = r[valid_mask]
    x_valid, y_valid, z_valid = x[valid_mask], y[valid_mask], z[valid_mask]
    if has_intensity:
        intensities_valid = intensities[valid_mask]

    # 计算极坐标索引
    gap = max_range / num_ring
    angle_one_sector = 360.0 / num_sector

    theta = np.arctan2(y_valid, x_valid)
    theta_deg = np.rad2deg(theta)
    theta_deg = np.where(theta_deg < 0, theta_deg + 360.0, theta_deg)

    ring_idx = np.floor(r_valid / gap).astype(int)
    ring_idx = np.clip(ring_idx, 0, num_ring - 1)

    sector_idx = np.ceil(theta_deg / angle_one_sector).astype(int) - 1
    sector_idx = np.clip(sector_idx, 0, num_sector - 1)

    # --- Step 2: 计算法向量（对全部原始点！）---
    pcd_full = o3d.geometry.PointCloud()
    pcd_full.points = o3d.utility.Vector3dVector(points)
    pcd_full.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=6)
    )
    normals_full = np.asarray(pcd_full.normals)  # (N, 3)
    normals_valid = normals_full[valid_mask]     # 只取 valid 部分

    # --- Step 3: 初始化图像 ---
    height_img = np.zeros((num_ring, num_sector))
    density_img = np.zeros((num_ring, num_sector))
    normal_dir_img = np.zeros((num_ring, num_sector))  # 存储平均方向角（度）
    count_img = np.zeros((num_ring, num_sector))       # 用于平均
    normal_z_img = np.zeros((num_ring, num_sector))      # 存储法向量Z分量的最大值

    if has_intensity:
        intensity_img = np.zeros((num_ring, num_sector))

    # --- Step 4: 向量化聚合（用循环保证正确性）---
    for i in range(len(r_valid)):
        ri, si = ring_idx[i], sector_idx[i]
        
        # Height: max z
        if z_valid[i] > height_img[ri, si]:
            height_img[ri, si] = z_valid[i]
        
        # Density & Normal direction & Intensity: accumulate
        density_img[ri, si] += 1
        count_img[ri, si] += 1
        
        # 法向量方向角（XY平面）
        nx, ny = normals_valid[i, 0], normals_valid[i, 1]
        angle_deg = np.arctan2(ny, nx)
        angle_deg = np.rad2deg(angle_deg)
        if angle_deg < 0:
            angle_deg += 360.0
        if angle_deg > normal_z_img[ri, si]:
            normal_z_img[ri, si] = angle_deg
        # normal_dir_img[ri, si] += angle_deg
        
        if has_intensity:
            if intensities_valid[i] > intensity_img[ri, si]:
                intensity_img[ri, si] = intensities_valid[i]
            # intensity_img[ri, si] += intensities_valid[i]

    # Finalize features
    # Density: normalize by max count
    max_count = np.max(density_img)
    if max_count > 0:
        density_img /= max_count
    else:
        density_img = np.zeros_like(density_img)

    # Normal direction: average then normalize to [0,1]
    mask = count_img > 0
    # normal_dir_img[mask] /= count_img[mask]
    # normal_z_img = normal_z_img / 360.0  # [0,1]

    # Intensity: average
    # if has_intensity:
    #     intensity_img[mask] /= count_img[mask]

    # --- Step 5: 特征融合 ---
    if has_intensity:
        weight = np.array([0.35, 0.25, 0.25, 0.15])
        weighted_img = (
            weight[0] * height_img +
            weight[1] * density_img +
            weight[2] * normal_z_img +
            weight[3] * intensity_img
        )
    else:
        weight = np.array([0.4, 0.3, 0.3])
        weighted_img = (
            weight[0] * height_img +
            weight[1] * density_img +
            weight[2] * normal_z_img
        )

    # --- Step 6: 生成描述符 ---
    rk = np.sum(weighted_img, axis=1)  # (num_ring,)
    rk = rk / (np.linalg.norm(rk) + 1e-6)

    ak = np.sum(weighted_img, axis=0)  # (num_sector,)
    ak = ak / (np.linalg.norm(ak) + 1e-6)

    full_desc = weighted_img.flatten()  # (num_ring * num_sector,)
    full_desc = full_desc / (np.linalg.norm(full_desc) + 1e-6)

    return weighted_img, rk, ak, full_desc


def _return_zeros(num_ring, num_sector):
    """辅助函数：返回零值结果"""
    return (
        np.zeros((num_ring, num_sector)),
        np.zeros(num_ring),
        np.zeros(num_sector),
        np.zeros(num_ring * num_sector)
    )

def ptcloud2cartcontext(points, axis_unit, axis_range, intensities=None):
    """ 笛卡尔坐标系上下文描述符"""
    x_unit, y_unit = axis_unit
    x_max, y_max = axis_range

    num_x = int(round(2 * x_max / x_unit))
    num_y = int(round(2 * y_max / y_unit))

    x_range = [-x_max, x_max]
    y_range = [-y_max, y_max]

    N = points.shape[0]
    has_intensity = intensities is not None and len(intensities) == N

    if N == 0:
        return _return_empty_cartcontext(num_x, num_y)

    # ===================== ROI 筛选 =====================
    roi_mask = (
        (points[:, 0] > x_range[0]) & (points[:, 0] < x_range[1]) &
        (points[:, 1] > y_range[0]) & (points[:, 1] < y_range[1])
    )
    
    if not np.any(roi_mask):
        return _return_empty_cartcontext(num_x, num_y)

    pts_roi = points[roi_mask]
    x, y, z = pts_roi[:, 0], pts_roi[:, 1], pts_roi[:, 2]
    
    if has_intensity:
        intensities_roi = intensities[roi_mask]

    # ===================== 网格索引计算 =====================
    x_idx = np.floor((x - x_range[0]) / x_unit).astype(int)
    y_idx = np.floor((y - y_range[0]) / y_unit).astype(int)
    
    x_idx = np.clip(x_idx, 0, num_x - 1)
    y_idx = np.clip(y_idx, 0, num_y - 1)

    # ===================== 计算法向量（KNN=6，对 ROI 点） =====================
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_roi)
    # 严格对齐 MATLAB pcnormals 默认行为：K=6
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=6))
    normals = np.asarray(pcd.normals)  # (M, 3), M = len(pts_roi)

    # ===================== 初始化特征图 =====================
    height_img = np.full((num_x, num_y), -np.inf)  # for max
    normal_z_img = np.full((num_x, num_y), -np.inf)  # for max
    density_img = np.zeros((num_x, num_y))
    if has_intensity:
        intensity_img = np.zeros((num_x, num_y))
    density_count = np.zeros((num_x, num_y))
    # normal_z_sum = np.zeros((num_x, num_y))
    # if has_intensity:
    #     intensity_sum = np.zeros((num_x, num_y))
    
    # ===================== 聚合特征（逐点） =====================
    M = len(x)
    for i in range(M):
        xi, yi = x_idx[i], y_idx[i]
        zi = z[i]
        ni_z = normals[i, 2]
        
        # Height: max z
        if zi > height_img[xi, yi]:
            height_img[xi, yi] = zi
        
        # Density: count
        density_count[xi, yi] += 1
        
        # Normal Z: max z
        if ni_z > normal_z_img[xi, yi]:
            normal_z_img[xi, yi] = ni_z
        # normal_z_sum[xi, yi] += ni_z
        
        # Intensity: sum for mean
        if has_intensity:
            if intensities_roi[i] > intensity_img[xi,yi]:
                intensity_img[xi, yi] = intensities_roi[i]
            # intensity_img[xi, yi] = intensities_roi[i]

    # Replace -inf with 0 for empty cells
    height_img = np.where(height_img == -np.inf, 0.0, height_img)

    # Normalize density
    max_count = np.max(density_count)
    if max_count > 0:
        density_img = density_count / max_count
    else:
        density_img = np.zeros_like(density_count)

    mask = density_count > 0
    # normal_z_img[mask] = normal_z_sum[mask] / density_count[mask]
    normal_z_img = np.where(normal_z_img == -np.inf, 0.0, normal_z_img)

    # if has_intensity:
    #     intensity_img = np.zeros_like(intensity_sum)
    #     intensity_img[mask] = intensity_sum[mask] / density_count[mask]

    # ===================== 特征融合 =====================
    if has_intensity:
        weight = np.array([0.35, 0.25, 0.25, 0.15])
        weighted_img = (
            weight[0] * height_img +
            weight[1] * density_img +
            weight[2] * normal_z_img +
            weight[3] * intensity_img
        )
    else:
        weight = np.array([0.4, 0.3, 0.3])
        weighted_img = (
            weight[0] * height_img +
            weight[1] * density_img +
            weight[2] * normal_z_img
        )

    # ===================== 生成原始描述符 =====================
    rk = np.sum(weighted_img, axis=1)
    rk = rk / (np.linalg.norm(rk) + 1e-6)

    ak = np.sum(weighted_img, axis=0)
    ak = ak / (np.linalg.norm(ak) + 1e-6)

    full_desc = weighted_img.flatten()
    full_desc = full_desc / (np.linalg.norm(full_desc) + 1e-6)

    # ===================== 180度翻转描述符 =====================
    flipped_weighted_img = np.flipud(np.fliplr(weighted_img))

    flipped_rk = np.sum(flipped_weighted_img, axis=1)
    flipped_rk = flipped_rk / (np.linalg.norm(flipped_rk) + 1e-6)

    flipped_ak = np.sum(flipped_weighted_img, axis=0)
    flipped_ak = flipped_ak / (np.linalg.norm(flipped_ak) + 1e-6)

    flipped_full_desc = flipped_weighted_img.flatten()
    flipped_full_desc = flipped_full_desc / (np.linalg.norm(flipped_full_desc) + 1e-6)

    return (
        weighted_img, rk, ak, full_desc,
        flipped_weighted_img, flipped_rk, flipped_ak, flipped_full_desc
    )


def _return_empty_cartcontext(num_x, num_y):
    """返回空描述符（全零）"""
    empty_img = np.zeros((num_x, num_y))
    return (
        empty_img,
        np.zeros(num_x),
        np.zeros(num_y),
        np.zeros(num_x * num_y),
        empty_img,
        np.zeros(num_x),
        np.zeros(num_y),
        np.zeros(num_x * num_y)
    )

# ===================== 距离计算 =====================
def compute_rk_cosine_dist(rk1, rk2):
    """RK距离（余弦距离）"""
    similarity = np.dot(rk1, rk2) / (np.linalg.norm(rk1) * np.linalg.norm(rk2) + 1e-6)
    return 1 - similarity

def compute_pc_ak_dist(ak1, ak2, num_sector):
    """PC AK距离（考虑旋转）"""
    all_sims = np.zeros(num_sector)
    
    for shift in range(num_sector):
        ak2_shifted = np.roll(ak2, shift)
        sim = np.dot(ak1, ak2_shifted)
        all_sims[shift] = sim
    
    max_sim = np.max(all_sims)
    best_rot_shift = np.argmax(all_sims)
    
    # 检查180°歧义
    shift_180 = (best_rot_shift + num_sector // 2) % num_sector
    sim_180 = all_sims[shift_180]
    is_ambiguous = sim_180 > 0.95 * max_sim
    
    return max_sim, best_rot_shift, is_ambiguous

def compute_cc_2d_dist(img1, img2, search_range):
    nx, ny = img1.shape
    min_dist = np.inf
    best_sx, best_sy = 0, 0
    img2_aligned = img2.copy()

    for sx in range(-search_range, search_range + 1):
        for sy in range(-search_range, search_range + 1):
            # --- 高性能前向平移 ---
            shifted_img2 = np.zeros_like(img2)
            i_min = max(0, -sx)
            i_max = min(nx, nx - sx)
            j_min = max(0, -sy)
            j_max = min(ny, ny - sy)
            
            if i_min < i_max and j_min < j_max:
                ti_min, ti_max = i_min + sx, i_max + sx
                tj_min, tj_max = j_min + sy, j_max + sy
                shifted_img2[ti_min:ti_max, tj_min:tj_max] = img2[i_min:i_max, j_min:j_max]

            # --- 掩码相似度（对齐 MATLAB）---
            mask1 = img1 > 0.01
            mask2 = shifted_img2 > 0.01
            valid_mask = mask1 | mask2

            vec1 = img1[valid_mask]
            vec2 = shifted_img2[valid_mask]

            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)

            if norm1 > 1e-6 and norm2 > 1e-6:
                sim = np.dot(vec1, vec2) / (norm1 * norm2)
                dist = 1.0 - sim
            else:
                dist = 1.0

            if dist < min_dist:
                min_dist = dist
                best_sx = sx
                best_sy = sy
                img2_aligned = shifted_img2.copy()

    return min_dist, best_sx, best_sy, img2_aligned

def compute_full_cosine_dist(full1, full2, descriptor_type, shift, num_ring=None, num_sector=None):
    """Full描述符距离"""
    if descriptor_type == 'pc':
        full2_reshaped = full2.reshape(num_ring, num_sector)
        full2_shifted = np.roll(full2_reshaped, shift, axis=1)
        full2_aligned = full2_shifted.flatten()
    elif descriptor_type == 'cc':
        sx, sy = shift
        num_x, num_y = int(np.sqrt(len(full2))), int(np.sqrt(len(full2)))
        full2_reshaped = full2.reshape(num_x, num_y)
        full2_shifted = np.zeros((num_x, num_y))
        
        src_x = np.arange(num_x)
        src_y = np.arange(num_y)
        dst_x = src_x + sx
        dst_y = src_y + sy
        
        valid_mask = (dst_x >= 0) & (dst_x < num_x) & (dst_y >= 0) & (dst_y < num_y)
        src_x_valid = src_x[valid_mask]
        src_y_valid = src_y[valid_mask]
        dst_x_valid = dst_x[valid_mask]
        dst_y_valid = dst_y[valid_mask]
        
        if len(src_x_valid) > 0:
            full2_shifted[np.ix_(dst_x_valid, dst_y_valid)] = full2_reshaped[np.ix_(src_x_valid, src_y_valid)]
        
        full2_aligned = full2_shifted.flatten()
    
    norm1 = np.linalg.norm(full1)
    norm2 = np.linalg.norm(full2_aligned)
    
    if norm1 > 1e-6 and norm2 > 1e-6:
        similarity = np.dot(full1, full2_aligned) / (norm1 * norm2)
    else:
        similarity = 0
    
    return 1 - similarity

def compute_pc_dist_aug(pc_ref, pc_curr, num_sector, num_ring):
    """PC距离计算"""
    pc_bev1, pc_rk1, pc_ak1, pc_full1 = pc_ref
    pc_bev2, pc_rk2, pc_ak2, pc_full2 = pc_curr
    
    pc_rk_dist = compute_rk_cosine_dist(pc_rk1, pc_rk2)
    _, best_rot_shift, _ = compute_pc_ak_dist(pc_ak1, pc_ak2, num_sector)
    pc_full_dist = compute_full_cosine_dist(pc_full1, pc_full2, 'pc', best_rot_shift, num_ring, num_sector)
    
    rot_angle = best_rot_shift * (360 / num_sector)
    
    return rot_angle, pc_rk_dist, pc_full_dist

def compute_cc_dist_aug(cc_ref, cc_curr, search_pixel, num_x, num_y, axis_unit):
    """CC距离计算"""
    cc_bev1, cc_rk1, cc_ak1, cc_full1, cc_flip_bev1, cc_flip_rk1, cc_flip_ak1, cc_flip_full1 = cc_ref
    cc_bev2, cc_rk2, cc_ak2, cc_full2, _, _, _, _ = cc_curr
    
    cc_rk_dist = compute_rk_cosine_dist(cc_rk1, cc_rk2)
    cc_flip_rk_dist = compute_rk_cosine_dist(cc_flip_rk1, cc_rk2)
    
    cc_2d_dist, best_sx, best_sy, cc_bev2_aligned = compute_cc_2d_dist(cc_bev1, cc_bev2, search_pixel)
    cc_flip_2d_dist, flip_best_sx, flip_best_sy, cc_flip_bev2_aligned = compute_cc_2d_dist(cc_flip_bev1, cc_bev2, search_pixel)
    
    cc_full_dist = compute_full_cosine_dist(cc_full1, cc_full2, 'cc', [best_sx, best_sy])
    cc_flip_full_dist = compute_full_cosine_dist(cc_flip_full1, cc_full2, 'cc', [flip_best_sx, flip_best_sy])
    
    trans_x = best_sx * axis_unit[0]
    trans_y = best_sy * axis_unit[1]
    flip_trans_x = flip_best_sx * axis_unit[0]
    flip_trans_y = flip_best_sy * axis_unit[1]
    
    if cc_full_dist >= cc_flip_full_dist:
        return cc_flip_2d_dist, flip_trans_x, flip_trans_y, cc_flip_bev2_aligned, \
               cc_flip_bev1, cc_flip_rk_dist, cc_flip_full_dist
    else:
        return cc_2d_dist, trans_x, trans_y, cc_bev2_aligned, \
               cc_bev1, cc_rk_dist, cc_full_dist

# ===================== 主程序 =====================
def main():
    print("=" * 60)
    print("Scan Context 批量匹配（Python版本）")
    print("=" * 60)
    
    # 加载关键帧文件
    print("\n步骤 0: 加载关键帧位置文件...")
    keyframes_df = read_keyframes_file(KEYFRAMES_PATH)
    
    # 找参考帧位置
    ref_idx = keyframes_df[keyframes_df['Filename'] == REF_PCD_NAME]
    if ref_idx.empty:
        raise ValueError(f"未找到参考文件: {REF_PCD_NAME}")
    
    ref_pos = ref_idx[['X', 'Y', 'Z']].values[0]
    print(f"参考地图: {REF_PCD_NAME}, 位置: ({ref_pos[0]:.3f}, {ref_pos[1]:.3f}, {ref_pos[2]:.3f})")
    
    # 加载参考点云
    print("\n步骤 1: 加载参考地图并生成SC描述子...")
    ref_points, _ = load_pcd(REF_PCD_PATH)
    ref_points_filtered = filter_pointcloud_by_z(ref_points, Z_RANGE, GRID_STEP)
    
    pc_ref = ptcloud2polarcontext(ref_points_filtered, NUM_SECTOR, NUM_RING, MAX_RANGE)
    cc_ref = ptcloud2cartcontext(ref_points_filtered, AXIS_UNIT, AXIS_RANGE)
    
    num_x = int(round(2 * AXIS_RANGE[0] / AXIS_UNIT[0]))
    num_y = int(round(2 * AXIS_RANGE[1] / AXIS_UNIT[1]))
    
    # 获取本地地图文件列表
    print("\n步骤 2: 遍历本地地图文件夹...")
    pcd_files = sorted(LOCAL_MAP_FOLDER.glob("*.pcd"))
    pcd_files_sorted, sort_idx = natural_sort_files([f.name for f in pcd_files])
    pcd_files = [pcd_files[i] for i in sort_idx]
    
    if not pcd_files:
        raise ValueError(f"文件夹内无.pcd文件: {LOCAL_MAP_FOLDER}")
    
    print(f"找到 {len(pcd_files)} 个点云文件")
    
    # 批量处理
    print("\n步骤 3: 批量计算匹配距离...")
    results = []
    
    for pcd_file in tqdm(pcd_files, desc="处理中"):
        file_name = pcd_file.name
        
        # 加载当前点云
        curr_points, _ = load_pcd(pcd_file)
        curr_points_filtered = filter_pointcloud_by_z(curr_points, Z_RANGE, GRID_STEP)
        
        # 查找位置
        curr_idx = keyframes_df[keyframes_df['Filename'] == file_name]
        if curr_idx.empty:
            continue
        
        curr_pos = curr_idx[['X', 'Y', 'Z']].values[0]
        
        # 生成描述符
        pc_curr = ptcloud2polarcontext(curr_points_filtered, NUM_SECTOR, NUM_RING, MAX_RANGE)
        cc_curr = ptcloud2cartcontext(curr_points_filtered, AXIS_UNIT, AXIS_RANGE)
        
        # 计算距离
        rot_angle, pc_rk_dist, pc_full_dist = compute_pc_dist_aug(pc_ref, pc_curr, NUM_SECTOR, NUM_RING)
        cc_2d_dist, trans_x, trans_y, cc_bev_aligned, cc_bev, cc_rk_dist, cc_full_dist = compute_cc_dist_aug(
            cc_ref, cc_curr, SEARCH_PIXEL, num_x, num_y, AXIS_UNIT)
        
        # 融合距离
        fusion_dist = 0.3 * pc_full_dist + 0.7 * cc_full_dist
        
        # 候选筛选
        is_candidate = fusion_dist < FUSION_THRESH
        
        # 位置误差
        pos_error = np.linalg.norm(curr_pos - ref_pos)
        
        result = MatchResult(
            file_name=file_name,
            rot_angle=rot_angle,
            trans_x=trans_x,
            trans_y=trans_y,
            pc_rk_dist=pc_rk_dist,
            cc_rk_dist=cc_rk_dist,
            pc_full_dist=pc_full_dist,
            cc_full_dist=cc_full_dist,
            fusion_dist=fusion_dist,
            pos_error=pos_error,
            x=curr_pos[0],
            y=curr_pos[1],
            z=curr_pos[2],
            is_candidate=is_candidate
        )
        results.append(result)
    
    # 筛选和排序候选
    print("\n步骤 4: 筛选并排序候选地图...")
    candidates = [r for r in results if r.is_candidate]
    candidates = sorted(candidates, key=lambda r: r.fusion_dist)
    
    num_candidates = len(candidates)
    print(f"筛选出 {num_candidates} 个候选地图")
    
    # 生成报告
    print("\n步骤 5: 生成报告...")
    report_lines = [
        "=" * 60,
        "Scan Context 批量匹配报告（全局初定位）",
        "=" * 60,
        f"参考地图: {REF_PCD_PATH}",
        f"局部地图文件夹: {LOCAL_MAP_FOLDER}",
        f"筛选阈值: PC RK<{PC_RK_THRESH}, CC RK<{CC_RK_THRESH}, PC Full<{PC_FULL_THRESH}, CC Full<{CC_FULL_THRESH}",
        f"候选地图数量: {num_candidates}/{len(results)}",
        "",
    ]
    
    if num_candidates > 0:
        report_lines.append("=" * 60)
        report_lines.append("候选地图列表（按匹配度降序排列）")
        report_lines.append("=" * 60)
        
        for i, cand in enumerate(candidates):
            match_score = (1 - cand.fusion_dist) * 100
            report_lines.append(f"\n【候选{i+1}】文件名: {cand.file_name}")
            report_lines.append(f"  匹配度得分: {match_score:.2f}%")
            report_lines.append(f"  估计位姿: 旋转{cand.rot_angle:.2f}° | X位移{cand.trans_x:.2f}m | Y位移{cand.trans_y:.2f}m")
            report_lines.append(f"  匹配距离: PC RK={cand.pc_rk_dist:.4f} | CC RK={cand.cc_rk_dist:.4f} | PC Full={cand.pc_full_dist:.4f} | CC Full={cand.cc_full_dist:.4f} | Fusion={cand.fusion_dist:.4f}")
            report_lines.append(f"  候选帧位置: x={cand.x:.2f}, y={cand.y:.2f}, z={cand.z:.2f}")
            report_lines.append(f"  与参考帧位置误差: {cand.pos_error:.2f}m")
        # 推荐优先处理的TOP3候选
        top_n = min(3, num_candidates)
        report_lines.append("\n" + "=" * 60)
        report_lines.append(f"推荐优先处理的TOP{top_n}候选地图:")
        report_lines.append("=" * 60)
        for i in range(top_n):
            report_lines.append(f"  {i+1}. {candidates[i].file_name} (匹配度得分: {(1 - candidates[i].fusion_dist) * 100:.2f}%)")
    else:
        report_lines.append("未筛选出任何候选地图。")
    # 保存排序后的报道
    with open(OUTPUT_REPORT_PATH, 'w') as f:
        f.write('\n'.join(report_lines))
    print(f"报告已保存至: {OUTPUT_REPORT_PATH}")

    # 结果可视化
    file_num = extract_file_numbers([r.file_name for r in results])
    candidates_idx = [i for i, r in enumerate(results) if r.is_candidate]
    fusion_dists = [r.fusion_dist for r in results]
    pos_errors = [r.pos_error for r in results]
    pc_rk_dists = [r.pc_rk_dist for r in results]
    cc_rk_dists = [r.cc_rk_dist for r in results]
    pc_full_dists = [r.pc_full_dist for r in results]
    cc_full_dists = [r.cc_full_dist for r in results]
    plt.figure(figsize=(10, 6))
    plt.suptitle("Scan Context 批量匹配结果")
    plt.subplot(2, 2, 1)
    plt.plot(file_num, pc_rk_dists, 'g-')
    plt.plot(file_num[candidates_idx], np.array(pc_rk_dists)[candidates_idx], 'ro', label='候选')
    plt.xlabel("关键帧")
    plt.ylabel("PC RK距离")
    plt.grid()

    plt.subplot(2, 2, 2)
    plt.plot(file_num, cc_rk_dists, 'g-')
    plt.plot(file_num[candidates_idx], np.array(cc_rk_dists)[candidates_idx], 'ro', label='候选')
    plt.xlabel("关键帧")
    plt.ylabel("CC RK距离")
    plt.grid()

    plt.subplot(2, 2, 3)
    plt.plot(file_num, pc_full_dists, 'g-')
    plt.plot(file_num[candidates_idx], np.array(pc_full_dists)[candidates_idx], 'ro', label='候选')
    plt.xlabel("关键帧")
    plt.ylabel("PC Full距离")
    plt.grid()

    plt.subplot(2, 2, 4)
    plt.plot(file_num, cc_full_dists, 'g-')
    plt.plot(file_num[candidates_idx], np.array(cc_full_dists)[candidates_idx], 'ro', label='候选')
    plt.xlabel("关键帧")
    plt.ylabel("CC Full距离")
    plt.grid()
    plt.tight_layout()
    plt.show()

    fig, ax1 = plt.subplots(figsize=(8, 5))
    fig.canvas.manager.set_window_title('候选地图位置误差与融合得分')  # 窗口标题
    # 左 y 轴：位置误差
    ax1.set_xlabel('帧号')
    ax1.set_ylabel('位置误差 (m)', color='b')
    line1 = ax1.plot(file_num, pos_errors, color='b', linewidth=1, label='位置误差')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True)

    # 右 y 轴：融合距离得分
    ax2 = ax1.twinx()
    ax2.set_ylabel('融合距离得分', color='k')
    line2 = ax2.plot(file_num, fusion_dists, color='k', linestyle='--', linewidth=1, label='融合得分')
    ax2.tick_params(axis='y', labelcolor='k')

    # 候选点（画在左轴上）
    ax1.plot(file_num[candidates_idx], np.array(pos_errors)[candidates_idx],
             'rs', markersize=8, markerfacecolor='r', label='候选匹配点')

    # 合并图例（可选）
    lines = line1 + line2 + [ax1.lines[-1]]  # 包含候选点
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='best')

    # 设置字体大小（全局或局部）
    for item in ([ax1.title, ax1.xaxis.label, ax1.yaxis.label] +
                 ax1.get_xticklabels() + ax1.get_yticklabels()):
        item.set_fontsize(12)
    for item in ([ax2.yaxis.label] + ax2.get_yticklabels()):
        item.set_fontsize(12)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()


    


