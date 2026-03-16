import numpy as np

# 局部地图参数
VOXEL_SIZE = 0.05        # 降采样体素大小（单位：米），例如 5cm
NB_NEIGHBORS = 20        # 离群点检测邻域点数
STD_RATIO = 2.0          # 离群点标准差阈值
LOCAL_RADIUS = 5.0       # 局部点云提取半径（米）

AXIS_UNIT = np.array([0.4, 0.4])  # 笛卡尔描述子单位尺寸(m/像素)
AXIS_RANGE = np.array([6, 6])      # 笛卡尔覆盖范围(±m)
Z_RANGE = [0, 2]                   # Z轴过滤范围(m)
NUM_SECTOR = 60                    # 极坐标扇区数
NUM_RING = 20                      # 极坐标环数
MAX_RANGE = 6                      # 极坐标最大范围(m)
SEARCH_PIXEL = 8                   # CC 2D搜索像素范围
GRID_STEP = 0.1                    # 点云下采样分辨率(m)

# 候选筛选阈值
PC_RK_THRESH = 0.1
CC_RK_THRESH = 0.15
PC_FULL_THRESH = 0.45
CC_FULL_THRESH = 0.3
FUSION_THRESH = 0.45

R_cam_to_lidar = np.array([
    [0, 0, 1, 0],   # X_l = Z_c
    [0, -1, 0, 0],  # Y_l = -Y_c
    [1, 0, 0, 0],   # Z_l = X_c
    [0, 0, 0, 1]    # 齐次坐标
])