import numpy as np
import open3d as o3d
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
from config import *
from scancontext import load_pcd, compute_pc_dist_aug, compute_cc_dist_aug, filter_pointcloud_by_z, ptcloud2polarcontext, ptcloud2cartcontext
from scipy.spatial.transform import Rotation as R
plt.rcParams['font.family'] = 'SimHei'

# 配置参数
REF_CLOUD_PATH = Path(r"D:\keyframe_local_clouds\source\fusion_cloud.pcd")
LOCAL_CLOUDS_DIR = Path(r"D:\keyframe_local_clouds")
KEYFRAMES_PATH = Path(r"D:\Desktop\课程\课题\消防巡检\code\map_pre\keyframes.txt")

def pose_to_transform(x, y, z, qx, qy, qz, qw):
    """将 (x,y,z,qx,qy,qz,qw) 转为 4x4 变换矩阵"""
    T = np.eye(4)
    T[:3, :3] = R.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = [x, y, z]
    return T
def read_keyframes_file(file_path):
    """
    读取关键帧位置文件
    
    Args:
        file_path: 关键帧文件路径
        
    Returns:
        DataFrame: 包含关键帧信息的DataFrame
    """
    df = pd.read_csv(file_path, sep=' ', header=None, dtype={
        0: float, 1: float, 2: float, 3: float,
        4: float, 5: float, 6: float, 7: float, 8: str
    })
    df.columns = ['Timestamp', 'X', 'Y', 'Z', 'Qx', 'Qy', 'Qz', 'Qw', 'Filename']
    return df


def load_single_context(path):
    """
    加载单个 .bin 格式的 Scan Context 描述子
    
    Args:
        path: 文件路径
        
    Returns:
        np.ndarray: 加载的描述符数据
    """
    with open(path, 'rb') as f:
        # 读取形状
        rows = np.frombuffer(f.read(4), dtype=np.int32)[0]
        cols = np.frombuffer(f.read(4), dtype=np.int32)[0]
        
        # 读取数据
        data = np.frombuffer(f.read(), dtype=np.float32)
        
        # 验证大小
        if data.size != rows * cols:
            raise ValueError(f"Data size mismatch in {path}: expected {rows*cols}, got {data.size}")
        
        # 重塑形状
        arr = data.reshape((rows, cols))
        
        # 如果是列向量 (N, 1)，转为一维 (N,)
        if cols == 1:
            arr = arr.squeeze(axis=1)
        
        return arr


def read_context(file_name):
    """
    读取 .bin 格式的 Scan Context 描述子
    
    Args:
        file_name: 文件名（不含扩展名）
        
    Returns:
        pc_context: Polar Context 描述符
        cc_context: Cartesian Context 描述符
    """
    pc_context_path = file_name + "_context_pc.bin"
    cc_context_path = file_name + "_context_cc.bin"
    if not os.path.exists(pc_context_path) or not os.path.exists(cc_context_path):
        print(f"Warning: Context files not found for {file_name}")
        return None, None
    pc_context = load_single_context(pc_context_path)
    cc_context = load_single_context(cc_context_path)
    
    return pc_context, cc_context


def generate_context_descriptors(weighted_img, include_flipped=False):
    """
    生成上下文描述符
    
    Args:
        weighted_img: 加权图像
        include_flipped: 是否包含翻转后的描述符
        
    Returns:
        描述符元组
    """
    rk = np.sum(weighted_img, axis=1)
    rk = rk / (np.linalg.norm(rk) + 1e-6)

    ak = np.sum(weighted_img, axis=0)
    ak = ak / (np.linalg.norm(ak) + 1e-6)

    full_desc = weighted_img.flatten()
    full_desc = full_desc / (np.linalg.norm(full_desc) + 1e-6)
    
    if not include_flipped:
        return weighted_img, rk, ak, full_desc
    
    # 180度翻转描述符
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





def load_all_local_contexts(local_clouds_dir):
    """
    加载所有本地点云的上下文描述符
    
    Args:
        local_clouds_dir: 本地点云目录
        
    Returns:
        list: 上下文描述符列表
    """
    context_list = []
    for context_file in tqdm(local_clouds_dir.glob("keyframe_*_context_pc.bin"), desc="Loading contexts"):
        base_name = str(context_file)[:-15]  # 去掉 "_context_pc.bin"
        pc_context, cc_context = read_context(base_name)
        pc_context_full = generate_context_descriptors(pc_context)
        cc_context_full = generate_context_descriptors(cc_context, include_flipped=True)
        context_list.append((base_name, pc_context_full, cc_context_full))
    return context_list


def match_contexts(ref_pc_context, ref_cc_context, context_list, keyframes_df=None, ref_pose=None):
    """
    匹配上下文描述符
    
    Args:
        ref_pc_context: 参考 Polar Context 描述符
        ref_cc_context: 参考 Cartesian Context 描述符
        context_list: 本地上下文描述符列表
        keyframes_df: 关键帧数据 DataFrame
        ref_pose: 参考点云的位姿 (x, y, z)
        
    Returns:
        list: 匹配结果列表
    """
    matches = []
    for base_name, pc_context_full, cc_context_full in tqdm(context_list, desc="Matching contexts"):
        # 计算 Polar Context 距离
        rot_angle, pc_rk_dist, pc_full_dist = compute_pc_dist_aug(
            ref_pc_context, pc_context_full, NUM_SECTOR, NUM_RING)
        
        # 计算 Cartesian Context 距离
        num_x = int(round(2 * AXIS_RANGE[0] / AXIS_UNIT[0]))
        num_y = int(round(2 * AXIS_RANGE[1] / AXIS_UNIT[1]))
        cc_2d_dist, trans_x, trans_y, _, _, cc_rk_dist, cc_full_dist = compute_cc_dist_aug(
            ref_cc_context, cc_context_full, SEARCH_PIXEL, num_x, num_y, AXIS_UNIT)
        
        # 计算融合距离
        fusion_dist = 0.3 * pc_full_dist + 0.7 * cc_full_dist
        
        # 构建匹配结果字典
        match_dict = {
            'base_name': base_name,
            'rot_angle': rot_angle,
            'trans_x': trans_x,
            'trans_y': trans_y,
            'pc_rk_dist': pc_rk_dist,
            'pc_full_dist': pc_full_dist,
            'cc_rk_dist': cc_rk_dist,
            'cc_full_dist': cc_full_dist,
            'fusion_dist': fusion_dist
        }
        
        # 添加位姿信息
        if keyframes_df is not None:
            # 提取文件名
            file_name = Path(base_name).name + '.pcd'
            # 查找对应的关键帧信息
            keyframe_info = keyframes_df[keyframes_df['Filename'] == file_name]
            if not keyframe_info.empty:
                # 添加位姿信息
                match_dict.update({
                    'x': keyframe_info.iloc[0]['X'],
                    'y': keyframe_info.iloc[0]['Y'],
                    'z': keyframe_info.iloc[0]['Z'],
                    'qx': keyframe_info.iloc[0]['Qx'],
                    'qy': keyframe_info.iloc[0]['Qy'],
                    'qz': keyframe_info.iloc[0]['Qz'],
                    'qw': keyframe_info.iloc[0]['Qw'],
                    'timestamp': keyframe_info.iloc[0]['Timestamp']
                })
                
                # 计算距离误差
                if ref_pose is not None:
                    match_pos = np.array([match_dict['x'], match_dict['y'], match_dict['z']])
                    dist_error = np.linalg.norm(match_pos - ref_pose)
                    match_dict['dist_error'] = dist_error
        
        matches.append(match_dict)
    return matches


def filter_and_sort_matches(matches, threshold=FUSION_THRESH, top_k=5):
    """
    过滤并排序匹配结果
    
    Args:
        matches: 匹配结果列表
        threshold: 距离阈值
        top_k: 返回前k个匹配
        
    Returns:
        list: 过滤并排序后的匹配结果
    """
    filtered_matches = [m for m in matches if m['fusion_dist'] < threshold]
    filtered_matches.sort(key=lambda x: x['fusion_dist'])
    return filtered_matches[:top_k]


def visualize_fusion_distances(matches, threshold=FUSION_THRESH):
    """
    可视化融合距离
    
    Args:
        matches: 匹配结果列表
        threshold: 距离阈值
    """
    plt.figure(figsize=(12, 6))
    plt.plot([m['fusion_dist'] for m in matches], marker='o', label='All matches')
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
    plt.title("Fusion Distances to Reference Context")
    plt.xlabel("Index")
    plt.ylabel("Fusion Distance")
    plt.legend()
    plt.grid()
    plt.show()


def visualize_matches(ref_cloud_path, top_matches):
    """
    可视化参考点云和匹配点云（三维）
    
    Args:
        ref_cloud_path: 参考点云路径
        top_matches: 前k个匹配结果
    """
    if not top_matches:
        return
    
    # 加载参考点云
    ref_points, _ = load_pcd(str(ref_cloud_path))
    
    # 创建参考点云对象
    ref_pcd = o3d.geometry.PointCloud()
    ref_pcd.points = o3d.utility.Vector3dVector(ref_points)
    ref_pcd.paint_uniform_color([0, 0, 1])  # 蓝色
    
    # 可视化参考点云
    print("Visualizing reference point cloud...")
    o3d.visualization.draw_geometries(
        [ref_pcd],
        window_name="Reference Point Cloud",
        width=1000,
        height=800,
        left=50,
        top=50,
        point_show_normal=False,
        mesh_show_wireframe=False,
        mesh_show_back_face=False
    )
    
    # 为每个匹配点云创建单独的可视化
    for i, match in enumerate(top_matches):
        pcd_path = match['base_name'] + '.pcd'
        if os.path.exists(pcd_path):
            points, _ = load_pcd(pcd_path)
            
            # 创建点云对象
            match_pcd = o3d.geometry.PointCloud()
            match_pcd.points = o3d.utility.Vector3dVector(points)
            
            # 为每个匹配点云分配不同的颜色
            colors = [
                [0, 1, 0],  # 绿色
                [1, 0, 0],  # 红色
                [0, 1, 1],  # 青色
                [1, 0, 1],  # 紫色
                [1, 1, 0]   # 黄色
            ]
            match_pcd.paint_uniform_color(colors[i % len(colors)])
            
            # 可视化匹配点云
            print(f"\nVisualizing match {i+1}: {Path(match['base_name']).name}")
            print(f"Fusion distance: {match['fusion_dist']:.4f}")
            print("Controls:")
            print("- Mouse wheel: Zoom in/out")
            print("- Left mouse button: Rotate view")
            print("- Right mouse button: Pan view")
            print("- Press 'Q' to close the window and view next match")
            
            o3d.visualization.draw_geometries(
                [match_pcd],
                window_name=f"Match {i+1}: {Path(match['base_name']).name}",
                width=1000,
                height=800,
                left=50,
                top=50,
                point_show_normal=False,
                mesh_show_wireframe=False,
                mesh_show_back_face=False
            )
        else:
            print(f"Point cloud file not found: {pcd_path}")
    
    print("\nAll point clouds visualized.")

def gicp_registration(source, target, init_pose, max_correspondence_distance=1.0, max_iter=100):
    """
    使用 Open3D 的 GICP 进行点云精配准
    
    Args:
        source: 源点云 (要动的点云，如当前帧)
        target: 目标点云 (不动的参考，如地图帧)
        init_pose: 初始位姿 (4x4 变换矩阵)
        max_correspondence_distance: 对应点最大距离（关键！）
        max_iter: 最大迭代次数
    
    Returns:
        result: RegistrationResult 对象
    """
    result = o3d.pipelines.registration.registration_generalized_icp(
        source=source,
        target=target,
        max_correspondence_distance=max_correspondence_distance,  # ← 正确参数名
        init=init_pose,
        estimation_method=o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6,
            relative_rmse=1e-6,
            max_iteration=max_iter
        )
    )
    return result
def filter_pcd_z(pcd, z_range, voxel_size):
    """
    过滤点云 Z 轴范围并下采样
    
    Args:
        pcd: 输入点云
        z_range: Z 轴范围 [min, max]
        voxel_size: 下采样体素大小（米）
        
    Returns:
        过滤并下采样后的点云
    """
    points = np.asarray(pcd.points)
    valid_mask = (points[:, 2] >= z_range[0]) & (points[:, 2] <= z_range[1])
    filtered_points = points[valid_mask]
    
    # 体素下采样
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(filtered_points)
    pcd_down = pcd.voxel_down_sample(voxel_size)
    return pcd_down
def select_best_match(matches, min_fitness=0.1):
    """
    从多个 ICP 匹配结果中选择最佳的定位坐标
    
    Args:
        matches: 包含 ICP 配准结果的匹配列表
        min_fitness: 最小 fitness 阈值，低于此值的结果被视为无效
        
    Returns:
        best_match: 最佳匹配结果，如果没有有效结果则返回 None
    """
    if not matches:
        return None
    
    # 过滤掉无效结果
    valid_matches = [m for m in matches if 'fitness' in m and m['fitness'] >= min_fitness]
    
    if not valid_matches:
        print(f"No valid matches found with fitness >= {min_fitness}")
        return None
    
    # 计算每个匹配的综合得分
    # 得分 = fitness * (1 - inlier_rmse)，权重可根据实际情况调整
    for match in valid_matches:
        # 归一化 inlier_rmse，使其在 0-1 之间
        normalized_rmse = min(match['inlier_rmse'], 1.0)  # 假设 RMSE 最大为 1.0
        match['score'] = match['fitness'] * (1 - normalized_rmse)
    
    # 按得分降序排序，选择得分最高的
    valid_matches.sort(key=lambda x: x['score'], reverse=True)
    best_match = valid_matches[0]
    
    print("\nBest match selection results:")
    for i, match in enumerate(valid_matches[:3]):  # 显示前3个结果
        print(f"{i+1}. {Path(match['base_name']).name} - Score: {match['score']:.4f}, Fitness: {match['fitness']:.4f}, RMSE: {match['inlier_rmse']:.4f}")
    
    return best_match
def match_gicp(ref_pcd, matches, voxel_size=0.05, max_iter=100):
    """
    使用 GICP 对 Scan Context 候选匹配进行精配准
    
    Args:
        ref_pcd: 当前帧点云
        matches: Scan Context 匹配结果列表，每项含 'base_name', 'x', 'y', 'rot_angle'
        voxel_size: 下采样体素大小（米）
        max_iter: GICP 最大迭代次数
    """
    # 下采样当前帧（只需做一次）
    ref_down = filter_pcd_z(ref_pcd, Z_RANGE, voxel_size)
    for match in tqdm(matches, desc="Refining matches with GICP"):
        pcd_path = Path(match['base_name'] + '.pcd')
        
        # 检查文件是否存在
        if not pcd_path.exists():
            print(f"Warning: {pcd_path} not found, skipping.")
            continue
            
        match_pcd = o3d.io.read_point_cloud(str(pcd_path))
        match_down = filter_pcd_z(match_pcd, Z_RANGE, voxel_size)
        
        # 构建 2D 初值
        x, y, theta = match['trans_x'], match['trans_y'], match['rot_angle']*np.pi/180
        init_pose = np.eye(4)
        init_pose[:2, :2] = [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ]
        init_pose[0, 3] = -x
        init_pose[1, 3] = -y
        
        try:
            result = gicp_registration(
                source=ref_down,
                target=match_down,
                init_pose=init_pose,
                max_correspondence_distance=1,
                max_iter=max_iter
            )
            
            # 提取精配准结果
            T = result.transformation
            refined_x = T[0, 3]
            refined_y = T[1, 3]
            refined_theta = np.arctan2(T[1, 0], T[0, 0])

            T_kf_global = pose_to_transform(
                match['x'], match['y'], match['z'],
                match['qx'], match['qy'], match['qz'], match['qw']
            ) @ R_cam_to_lidar
            # 计算当前帧的全局位姿
            T_ref_global = T_kf_global @ T
            # 提取 2D 定位结果（地面机器人常用）
            global_x = T_ref_global[0, 3]
            global_y = T_ref_global[1, 3]
            global_theta = np.arctan2(T_ref_global[1, 0], T_ref_global[0, 0])
            match.update({
                'refined_x': refined_x,
                'refined_y': refined_y,
                'refined_theta': refined_theta,
                'fitness': result.fitness,
                'inlier_rmse': result.inlier_rmse,
                'global_x': global_x,
                'global_y': global_y,
                'global_theta': global_theta,
                'global_transform': T_ref_global
            })
            
        except Exception as e:
            print(f"GICP failed for {match['base_name']}: {e}")
            # 可选择保留原始值或标记失败
            match.update({
                'refined_x': x,
                'refined_y': y,
                'refined_theta': theta,
                'fitness': 0.0,
                'inlier_rmse': float('inf')
            })


def main():
    """
    主函数
    """
    # 加载关键帧数据
    keyframes_df = read_keyframes_file(KEYFRAMES_PATH)
    print(f"Loaded {len(keyframes_df)} keyframes from {KEYFRAMES_PATH}")
    
    # 获取参考点云的位姿
    ref_file_name = REF_CLOUD_PATH.name
    ref_pose_info = keyframes_df[keyframes_df['Filename'] == ref_file_name]
    ref_pcd = o3d.io.read_point_cloud(r"D:\keyframe_local_clouds\source\fusion_cloud_pre.pcd")
    print(f"Loaded reference point cloud: {ref_pcd}")
    
    ref_points_filtered = filter_pointcloud_by_z(np.array(ref_pcd.points), Z_RANGE, GRID_STEP)
    ref_pose = None
    if not ref_pose_info.empty:
        ref_pose = np.array([ref_pose_info.iloc[0]['X'], ref_pose_info.iloc[0]['Y'], ref_pose_info.iloc[0]['Z']])
        print(f"Reference pose: ({ref_pose[0]:.3f}, {ref_pose[1]:.3f}, {ref_pose[2]:.3f})")
    else:
        print(f"Warning: Reference pose not found for {ref_file_name}")

    # 计算参考上下文
    ref_pc_context_full = ptcloud2polarcontext(ref_points_filtered, NUM_SECTOR, NUM_RING, MAX_RANGE)
    ref_cc_context_full = ptcloud2cartcontext(ref_points_filtered, AXIS_UNIT, AXIS_RANGE)
    
    # 加载所有本地上下文
    context_list = load_all_local_contexts(LOCAL_CLOUDS_DIR)
    
    # 匹配上下文
    matches = match_contexts(ref_pc_context_full, ref_cc_context_full, context_list, keyframes_df, ref_pose)
    
    # 过滤并排序匹配结果
    top_matches = filter_and_sort_matches(matches)
    
    # 打印匹配结果
    print(f"Found {len([m for m in matches if m['fusion_dist'] < FUSION_THRESH])} matches with fusion_dist < {FUSION_THRESH}")
    print("Top 5 matches:")
    for i, match in enumerate(top_matches):
        print(f"{i+1}. {Path(match['base_name']).name} - fusion_dist: {match['fusion_dist']:.4f}")
        # 打印位姿信息
        if 'x' in match:
            print(f"Match Submaps Position: ({match['x']:.3f}, {match['y']:.3f}, {match['z']:.3f})")
            print(f"Match  Submaps Quaternion: ({match['qx']:.3f}, {match['qy']:.3f}, {match['qz']:.3f}, {match['qw']:.3f})")
            print(f"Ref Cloud trans: ({match['trans_x']:.3f}, {match['trans_y']:.3f})")
            print(f"Ref Cloud rot_angle: {match['rot_angle']:.3f}")
        # 打印距离误差
        if 'dist_error' in match:
            print(f"   Distance error: {match['dist_error']:.3f} m")
    
    # 可视化融合距离
    visualize_fusion_distances(matches)
    
    # 对筛选出的局部地图进行ndt定位
    match_gicp(ref_pcd, top_matches)
    
    # 打印GICP匹配结果
    print("Top 5 GICP matches:")
    for i, match in enumerate(top_matches):
        print(f"{i+1}. {Path(match['base_name']).name} - fitness: {match['fitness']:.4f}, inlier_rmse: {match['inlier_rmse']:.4f}")
        print(f"Refined Position: ({match['refined_x']:.3f}, {match['refined_y']:.3f})")
        print(f"Refined rot_angle: {match['refined_theta']:.3f}")
        print(f"Global Position: ({match['global_x']:.3f}, {match['global_y']:.3f})")
        print(f"Global rot_angle: {match['global_theta']:.3f}")
    # 选择最佳匹配结果
    best_match = select_best_match(top_matches)
    
    if best_match:
        print("\n=== Final Localization Result ===")
        print(f"Best match: {Path(best_match['base_name']).name}")
        print(f"Fitness: {best_match['fitness']:.4f}")
        print(f"Inlier RMSE: {best_match['inlier_rmse']:.4f}")
        print(f"Refined Position: ({best_match['refined_x']:.3f}, {best_match['refined_y']:.3f})")
        print(f"Refined Orientation: {best_match['refined_theta']:.3f} rad")
        print(f"Global Position: ({best_match['global_x']:.3f}, {best_match['global_y']:.3f})")
        print(f"Global Orientation: {best_match['global_theta']:.3f} rad")
        print("===============================")
    else:
        print("\n=== No Valid Localization Result ===")
        print("All ICP matches have low fitness values.")
        print("===============================")
        
    # 使用最佳匹配的位姿变换参考点云并保存
    if best_match and 'global_transform' in best_match:
        print("\n=== Transforming and Saving Reference Point Cloud ===")
        # 应用全局变换到参考点云
        transformed_ref_pcd = ref_pcd.transform(best_match['global_transform'])
        # 保存变换后的点云
        output_path = "transformed_fusion_cloud.pcd"
        o3d.io.write_point_cloud(output_path, transformed_ref_pcd)
        print(f"Transformed reference point cloud saved to: {output_path}")
        print(f"Transformation matrix:")
        print(best_match['global_transform'])
        
    


if __name__ == "__main__":
    main()