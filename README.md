# Scan Context++ 全局重定位系统

基于 Scan Context++ 算法的 3D 点云全局重定位实现，用于消防巡检场景的位置识别与定位。

## 项目简介

本项目实现了基于 Scan Context++ 的点云全局重定位算法，通过极坐标（Polar Context）和笛卡尔坐标（Cartesian Context）双重描述符进行场景匹配，结合 ICP 精配准实现高精度的位置估计。

### 核心功能

- **双重描述符匹配**：结合 PC（Polar Context）和 CC（Cartesian Context）描述符
- **多级候选筛选**：通过环形键、全局描述符和融合得分逐级筛选候选位置
- **ICP 精配准**：对候选位置进行点云配准，获取精确位姿
- **全局坐标转换**：将局部匹配结果转换到全局坐标系

## 环境依赖

```bash
numpy
open3d
pandas
scipy
matplotlib
plotly
tqdm
```

安装依赖：
```bash
pip install numpy open3d-python pandas scipy matplotlib plotly tqdm
```

## 项目结构

```
scan_context/
├── scripts/
│   ├── scancontext.py      # SC描述符生成与匹配核心算法
│   ├── context_match.py    # 单帧匹配测试脚本
│   ├── map_split.py        # 地图分割与关键帧提取脚本
│   └── config.py           # 全局配置参数
└── README.md
```

## 配置参数

在 [config.py](scripts/config.py) 中配置以下参数：

### 点云处理参数
```python
VOXEL_SIZE = 0.05          # 降采样体素大小（米）
NB_NEIGHBORS = 20          # 离群点检测邻域点数
STD_RATIO = 2.0            # 离群点标准差阈值
LOCAL_RADIUS = 5.0         # 局部点云提取半径（米）
```

### 描述符参数
```python
# 极坐标描述符
NUM_SECTOR = 60            # 扇区数
NUM_RING = 20              # 环数
MAX_RANGE = 6              # 最大范围（米）

# 笛卡尔描述符
AXIS_UNIT = [0.4, 0.4]     # 单位尺寸（米/像素）
AXIS_RANGE = [6, 6]        # 覆盖范围（±米）
SEARCH_PIXEL = 8           # 2D搜索像素范围

# 通用参数
Z_RANGE = [0, 2]           # Z轴过滤范围（米）
GRID_STEP = 0.1            # 点云下采样分辨率（米）
```

### 匹配阈值
```python
PC_RK_THRESH = 0.1         # PC环形键距离阈值
CC_RK_THRESH = 0.15        # CC环形键距离阈值
PC_FULL_THRESH = 0.45      # PC全局描述符阈值
CC_FULL_THRESH = 0.3       # CC全局描述符阈值
FUSION_THRESH = 0.45       # 融合得分阈值
```

## 使用方法

### 0. 地图预处理与关键帧提取

使用 [map_split.py](scripts/map_split.py) 从全局地图中提取关键帧局部点云并生成描述符数据库：

```python
# 配置文件路径
GLOBAL_PCD_PATH = "path/to/all_raw_points.pcd"  # 全局地图点云
EVO_TXT_PATH = "path/to/trajectory.txt"         # EVO轨迹文件
OUTPUT_DIR = "path/to/keyframe_local_clouds"    # 输出目录
```

**关键帧提取参数**：
```python
pos_threshold = 2.0        # 位置变化阈值（米）
rot_threshold_deg = 10.0   # 旋转变化阈值（度）
min_interval = 0.1         # 最小时间间隔（秒）
```

运行：
```bash
python scripts/map_split.py
```

**输出内容**：
- `keyframe_XXXXXX.pcd`：局部点云文件（以关键帧为中心的矩形区域）
- `keyframe_XXXXXX_context_pc.bin`：Polar Context 描述符
- `keyframe_XXXXXX_context_cc.bin`：Cartesian Context 描述符
- `keyframes.txt`：关键帧位姿索引文件
- 轨迹可视化图（带关键帧标记）

**处理流程**：
1. 读取 EVO 轨迹文件，提取位姿序列
2. 根据位置/旋转变化筛选关键帧
3. 预处理全局点云（降采样、离群点移除）
4. 对每个关键帧提取局部点云（矩形裁剪）
5. 生成 PC 和 CC 描述符并保存
6. 生成关键帧索引文件和轨迹可视化

### 1. 单帧匹配测试

使用 [context_match.py](scripts/context_match.py) 测试单个查询点云的匹配效果：

```python
# 配置文件路径
REF_PCD_PATH = "path/to/query.pcd"           # 查询点云
LOCAL_MAP_FOLDER = "path/to/map_database"    # 地图数据库目录
KEYFRAMES_PATH = "path/to/keyframes.txt"     # 关键帧位姿文件
```

运行：
```bash
python scripts/context_match.py
```

输出结果包括：
- 候选匹配位置列表
- 位置误差统计
- 融合得分可视化图表

### 2. 全局重定位

使用 [scancontext.py](scripts/scancontext.py) 进行完整的全局重定位：

```python
# 配置参数
REF_CLOUD_PATH = "path/to/fusion_cloud.pcd"  # 参考点云
LOCAL_CLOUDS_DIR = "path/to/local_clouds"    # 局部点云目录
KEYFRAMES_PATH = "path/to/keyframes.txt"     # 关键帧文件
```

运行：
```bash
python scripts/scancontext.py
```

输出：
- 最佳匹配位置信息
- ICP 配准结果（fitness、RMSE）
- 全局坐标系下的位姿（x, y, theta）
- 变换后的点云文件 `transformed_fusion_cloud.pcd`

## 算法流程

### 1. 描述符生成
- 点云预处理（Z轴过滤、体素下采样）
- 生成 Polar Context 描述符（极坐标投影）
- 生成 Cartesian Context 描述符（笛卡尔投影）
- 提取环形键（Ring Key）和角度键（Angle Key）

### 2. 候选筛选
```
第一级：PC环形键筛选 → 保留距离 < PC_RK_THRESH 的候选
第二级：CC环形键筛选 → 保留距离 < CC_RK_THRESH 的候选
第三级：PC全局描述符 → 保留距离 < PC_FULL_THRESH 的候选
第四级：CC全局描述符 → 保留距离 < CC_FULL_THRESH 的候选
第五级：融合得分筛选 → 保留得分 > FUSION_THRESH 的候选
```

### 3. ICP 精配准
- 对候选位置进行点对点 ICP 配准
- 评估配准质量（fitness、inlier_rmse）
- 选择 fitness 最高的匹配作为最终结果

### 4. 全局坐标转换
- 读取关键帧位姿信息
- 将局部匹配结果转换到全局坐标系
- 输出全局位姿（x, y, z, theta）

## 关键帧文件格式

### EVO 轨迹文件格式

输入的 EVO 轨迹文件格式（空格分隔）：
```
timestamp x y z qx qy qz qw
1234567890.123 1.0 2.0 0.0 0.0 0.0 0.0 1.0
```

字段说明：
- `timestamp`: 时间戳（秒）
- `x, y, z`: 位置坐标（米）
- `qx, qy, qz, qw`: 四元数姿态

### 关键帧索引文件格式

`keyframes.txt` 格式（空格分隔）：
```
timestamp x y z qx qy qz qw filename
1234567890.123 1.0 2.0 0.0 0.0 0.0 0.0 1.0 keyframe_000001.pcd
```

字段说明：
- `timestamp`: 时间戳
- `x, y, z`: 位置坐标（米）
- `qx, qy, qz, qw`: 四元数姿态
- `filename`: 对应的点云文件名

## 输出结果

### 匹配结果示例
```
=== Best Localization Result ===
Best match: keyframe_000522.pcd
Fitness: 0.8523
Inlier RMSE: 0.0342
Refined Position: (12.345, 6.789)
Refined Orientation: 1.234 rad
Global Position: (45.678, 23.456)
Global Orientation: 2.345 rad
```

### 可视化输出
- 候选位置误差曲线
- 融合得分分布图
- 候选匹配点标记

## 性能优化建议

1. **参数调优**：根据场景特点调整 `NUM_SECTOR`、`NUM_RING`、`MAX_RANGE`
2. **阈值设置**：根据匹配精度要求调整各级筛选阈值
3. **点云质量**：确保输入点云密度适中，避免过度稀疏或密集
4. **Z轴范围**：根据传感器高度合理设置 `Z_RANGE`

## 注意事项

- 确保点云文件为 `.pcd` 格式
- 使用 map_split.py 预先生成描述符数据库（`*_context_pc.bin`、`*_context_cc.bin`）
- 关键帧位姿文件必须与点云文件对应
- 坐标系转换矩阵 `R_cam_to_lidar` 需根据实际传感器配置调整
- EVO 轨迹文件的四元数格式为 `[x, y, z, w]`
- 关键帧提取的矩形裁剪范围由 `LOCAL_RADIUS` 参数控制（前后左右各 ±radius 米）

## 完整工作流程

1. **准备数据**：全局地图点云 + EVO 轨迹文件
2. **地图预处理**：运行 `map_split.py` 生成关键帧数据库
3. **单帧测试**：使用 `context_match.py` 验证匹配效果
4. **全局重定位**：使用 `scancontext.py` 进行实时定位

## 参考文献

- Kim, G., & Kim, A. (2018). Scan Context: Egocentric Spatial Descriptor for Place Recognition within 3D Point Cloud Map. IROS.
- Kim, G., et al. (2020). Scan Context++: Structural Place Recognition Robust to Rotation and Lateral Variations in Urban Environments. IROS.
