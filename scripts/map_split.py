import numpy as np
import os
import plotly.graph_objects as go
import open3d as o3d
from scancontext import filter_pointcloud_by_z,ptcloud2polarcontext,ptcloud2cartcontext
from config import *
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
# -----------------------------
# 全局配置
# -----------------------------
GLOBAL_PCD_PATH = r"D:\all_raw_points.pcd"          # ← 替换为你的全局地图路径
EVO_TXT_PATH = r"D:\Desktop\课程\课题\消防巡检\code\map_pre\CBD_Building_01.txt"            # ← EVO轨迹文件
OUTPUT_DIR = "D:\keyframe_local_clouds"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# VOXEL_SIZE = 0.05        # 降采样体素大小（单位：米），例如 5cm
# NB_NEIGHBORS = 20        # 离群点检测邻域点数
# STD_RATIO = 2.0          # 离群点标准差阈值
# LOCAL_RADIUS = 5.0       # 局部点云提取半径（米）


evo_path = os.path.join(os.path.dirname(__file__), 'CBD_Building_01.txt')

def load_pcd(file_path):
    """
    Load a PCD file using Open3D.
    """
    pcd = o3d.io.read_point_cloud(file_path)
    return pcd

# -----------------------------
# 预处理全局点云
# -----------------------------
def preprocess_global_cloud(pcd_path, voxel_size=0.05, nb_neighbors=20, std_ratio=2.0):
    print("Loading global point cloud...")
    pcd = o3d.io.read_point_cloud(pcd_path, format='pcd')
    if not pcd.has_points():
        raise ValueError("Global point cloud is empty!")

    print(f"Original point count: {len(pcd.points)}")

    # Step 1: 体素降采样
    print(f"Downsampling with voxel size = {voxel_size} m...")
    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)

    # Step 2: 统计离群点移除
    print("Removing statistical outliers...")
    pcd_clean, _ = pcd_down.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )

    print(f"Processed point count: {len(pcd_clean.points)}")
    return pcd_clean

def quat_to_rot_matrix(q):
    """
    Convert a quaternion [x, y, z, w] to a 3x3 rotation matrix.
    """
    x, y, z, w = q
    T = np.eye(4)
    T[:3, :3] = R.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = [x, y, z]
    Ro = T[:3, :3]
    return Ro

def extract_and_save_local_clouds(
    global_pcd, 
    evo_data, 
    keyframe_indices, 
    radius=2.0, 
    output_dir="./",
):
    points = np.asarray(global_pcd.points)
    R_cam_to_lidar = np.array([
        [0, 0, 1],   # X_l = Z_c
        [0, -1, 0],  # Y_l = -Y_c
        [1, 0, 0]   # Z_l = X_c
    ])

    for i, idx in tqdm(enumerate(keyframe_indices)):
        center = np.array(evo_data[idx]['position'])      # shape (3,)
        quat_wxyz = evo_data[idx]['orientation']          # [x, y, z, w] in EVO format
        # Step 1: 将所有点转换到当前 keyframe 的局部坐标系（世界 → 传感器）
        R_world_to_sensor = quat_to_rot_matrix(quat_wxyz).T  # R^T = R^{-1}
        points_centered = points - center                    # 平移到原点
        points_local_sensor = (R_world_to_sensor @ points_centered.T).T  # 旋转到局部坐标系
        local_points_lidar = (R_cam_to_lidar @ points_local_sensor.T).T
        points_local_sensor = local_points_lidar
        # Step 2: 在局部坐标系中，按 X（前/后）、Y（左/右）做矩形裁剪
        mask = (np.abs(points_local_sensor[:, 0]) <= radius) & \
            (np.abs(points_local_sensor[:, 1]) <= radius)

        # 提取满足条件的点（仍在局部传感器坐标系中）
        local_points_sensor = points_local_sensor[mask] 

        if len(local_points_sensor) == 0:
            print(f"Warning: No points found near keyframe {idx} at {center}")
            continue

        # 创建局部点云
        local_pcd = o3d.geometry.PointCloud()
        local_pcd.points = o3d.utility.Vector3dVector(local_points_sensor)

        # 可选：保留颜色（如果全局点云有）
        if global_pcd.has_colors():
            colors = np.asarray(global_pcd.colors)[mask]
            local_pcd.colors = o3d.utility.Vector3dVector(colors)

        pc_context,cc_context = cloud_context(np.asarray(local_pcd.points), NUM_SECTOR, NUM_RING, MAX_RANGE, AXIS_UNIT, AXIS_RANGE, Z_RANGE, GRID_STEP)
        # 保存
        context_path = os.path.join(output_dir, f"keyframe_{idx:06d}_context")
        output_path = os.path.join(output_dir, f"keyframe_{idx:06d}.pcd")
        o3d.io.write_point_cloud(output_path, local_pcd, write_ascii=False, compressed=False)
        save_contexts(pc_context[0], cc_context[0], context_path)
        # print(f"[{i+1}/{len(keyframe_indices)}] Saved {len(local_points_sensor)} points to {output_path}")
        # print(f"    Contexts saved to {context_path}_pc.bin and {context_path}_cc.bin")

def cloud_context(cloud, NUM_SECTOR, NUM_RING, MAX_RANGE, AXIS_UNIT, AXIS_RANGE, Z_RANGE, GRID_STEP):
    filtered_cloud = filter_pointcloud_by_z(cloud, Z_RANGE, GRID_STEP)
    pc_context = ptcloud2polarcontext(filtered_cloud, NUM_SECTOR, NUM_RING, MAX_RANGE)
    cc_context = ptcloud2cartcontext(filtered_cloud, AXIS_UNIT, AXIS_RANGE)
    return pc_context, cc_context
def save_contexts(pc_context, cc_context, file_path):
    """
    保存 Scan Context 为二进制文件 (.bin)
    格式: [int32 rows][int32 cols][float32 data...]
    """
    def _save_single(arr, filename):
        arr = np.asarray(arr, dtype=np.float32)  # 确保是 float32
        if arr.ndim == 1:
            print("Saving 1D array as 2D with one column.")
            rows, cols = arr.shape[0], 1
        else:
            rows, cols = arr.shape
        with open(filename, 'wb') as f:
            # 写入 shape (int32)
            np.array([rows, cols], dtype=np.int32).tofile(f)
            # 写入数据 (float32)
            arr.tofile(f)
    
    _save_single(pc_context, file_path + "_pc.bin")
    _save_single(cc_context, file_path + "_cc.bin")
    
def save_pcd(cloud, file_path):
    """
    Save the point cloud to a PCD file.
    """
    o3d.io.write_point_cloud(file_path, cloud)
# EVO TXT format: timestamp pos_x pos_y pos_z q_x q_y q_z q_w
def read_evo_txt(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    data = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 8:
            timestamp = float(parts[0])
            position = list(map(float, parts[1:4]))
            orientation = list(map(float, parts[4:8]))  # [x, y, z, w]
            data.append({
                'timestamp': timestamp,
                'position': position,
                'orientation': orientation
            })
    return data

def quaternion_angle_diff(q1, q2):
    """
    Compute the shortest angular distance (in radians) between two quaternions.
    Both quaternions should be [x, y, z, w] and normalized.
    """
    q1 = np.array(q1)
    q2 = np.array(q2)
    # Ensure unit quaternions
    q1 /= np.linalg.norm(q1)
    q2 /= np.linalg.norm(q2)
    # Dot product
    dot = np.abs(np.dot(q1, q2))  # abs to handle double-cover
    dot = np.clip(dot, -1.0, 1.0)
    angle = 2 * np.arccos(dot)
    return angle  # in radians

def find_keyframe_indices(data, pos_threshold=0.5, rot_threshold_deg=10.0, min_interval=0.1):
    """
    Extract keyframe indices based on:
      - Minimum distance moved (pos_threshold in meters)
      - Minimum rotation changed (rot_threshold_deg in degrees)
      - Minimum time interval (min_interval in seconds, optional safeguard)

    Returns:
        List of indices considered as keyframes.
    """
    if not data:
        return []

    keyframe_indices = [0]  # Always include first frame
    last_kf_idx = 0

    rot_threshold_rad = np.radians(rot_threshold_deg)

    for i in range(1, len(data)):
        pos_curr = np.array(data[i]['position'])
        pos_last = np.array(data[last_kf_idx]['position'])
        pos_diff = np.linalg.norm(pos_curr - pos_last)

        ori_curr = data[i]['orientation']
        ori_last = data[last_kf_idx]['orientation']
        rot_diff = quaternion_angle_diff(ori_curr, ori_last)

        time_diff = data[i]['timestamp'] - data[last_kf_idx]['timestamp']

        # Trigger keyframe if either position or rotation exceeds threshold
        if (pos_diff >= pos_threshold or rot_diff >= rot_threshold_rad) and time_diff >= min_interval:
            keyframe_indices.append(i)
            last_kf_idx = i

    return keyframe_indices

def plot_trajectory_with_keyframes(data, keyframe_indices, title='Trajectory with Keyframes'):
    pos = np.array([entry['position'] for entry in data])
    x, y, z = pos.T

    # Keyframe positions
    kf_pos = pos[keyframe_indices]
    kf_x, kf_y, kf_z = kf_pos.T

    fig = go.Figure()

    # Full trajectory
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode='lines',
        name='Trajectory',
        line=dict(width=3, color='lightblue')
    ))

    # Keyframes
    fig.add_trace(go.Scatter3d(
        x=kf_x, y=kf_y, z=kf_z,
        mode='markers',
        name='Keyframes',
        marker=dict(size=2, color='red')
    ))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data',
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))  # nicer default view
        ),
        legend=dict(x=0.02, y=0.98)
    )
    fig.show()

def save_keyframes_to_file(data, keyframe_indices, output_file):
    with open(output_file, 'w') as f:
        for idx in keyframe_indices:
            entry = data[idx]
            line = f"{entry['timestamp']} " + " ".join(map(str, entry['position'])) + " " + " ".join(map(str, entry['orientation'])) + " " + f"keyframe_{idx:06d}.pcd" + "\n"
            f.write(line)
if __name__ == "__main__":
    # 1. 读取轨迹数据
    evo_data = read_evo_txt(EVO_TXT_PATH)
    print(f"Loaded {len(evo_data)} poses from EVO.")

    # 2. 提取关键帧索引
    keyframe_indices = find_keyframe_indices(
        evo_data,
        pos_threshold=2,
        rot_threshold_deg=10.0,
        min_interval=0.1
    )
    print(f"Selected {len(keyframe_indices)} keyframes.")
    save_keyframes_to_file(evo_data, keyframe_indices, "keyframes.txt")

    # 3. 预处理全局点云
    global_pcd = preprocess_global_cloud(
        GLOBAL_PCD_PATH,
        voxel_size=VOXEL_SIZE,
        nb_neighbors=NB_NEIGHBORS,
        std_ratio=STD_RATIO
    )

    # 4. 提取并保存局部点云
    extract_and_save_local_clouds(
        global_pcd,
        evo_data,
        keyframe_indices,
        radius=LOCAL_RADIUS,
        output_dir=OUTPUT_DIR
    )

    print("✅ All local keyframe point clouds saved.")
    plot_trajectory_with_keyframes(evo_data, keyframe_indices)
