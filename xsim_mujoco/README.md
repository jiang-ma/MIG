# MuJoCo DEX 机器人仿真项目

本项目是基于 MuJoCo 物理引擎的 DEX 机器人仿真环境，用于开发和测试机器人控制算法。

## 项目结构

```
.
├── README.md                # 项目说明文档
├── resources                # 机器人模型文件
│   ├── dex_evt
│   ├── dex_evt_hand
│   ├── dex_v1
│   └── dex_v3
└── scripts                      # Python 脚本目录
    ├── convert_xml.py           # URDF 到 XML 转换工具
    ├── elastic_band.py          # 弹性带控制器
    ├── mujoco_dex_display.py    # 基础可视化显示脚本
    ├── mujoco_test.py           # MuJoCo 测试脚本
    ├── simulator_dex.py         # 机器人控制器主类
    └── simulator_view_asyn.py   # 异步仿真器（支持 ROS2）
```

## 主要功能

### 1. 机器人模型
- 包含完整的 DEX 机器人模型，具有多个自由度
- 支持腿部、腰部和手臂关节控制
- 集成 IMU 传感器和关节传感器

### 2. 控制系统
- 支持位置控制和力矩控制模式
- 实现 PVD（位置-速度-力矩）混合控制器
- 提供传感器数据读取接口

### 3. 仿真功能
- 实时物理仿真
- 3D 可视化显示
- 数据记录和绘图功能
- ROS2 集成支持（通过 simulator_view_asyn.py）

## 安装依赖

```bash
pip install mujoco numpy matplotlib pynput
# 如果需要 ROS2 支持
pip install rclpy
```
bodyctrl_msg 下载地址：http://10.20.0.252:5302/installation.html

## 使用方法

### 基础仿真显示

```bash
python scripts/mujoco_dex_display.py
```

### 机器人控制仿真

```bash
python scripts/simulator_dex.py
```

### 异步仿真（支持 ROS2）
- xROCS安装手册 ：http://10.20.0.252:5302/installation.html
下载 http://10.20.0.252:5302/_downloads/08bbc2d1d496f6d2218c2f28d430540c/ros-humble-bodyctrl-msgs_0.0.0-0jammy_amd64.deb
```bash
sudo dpkg -i ros-humble*.deb
```
```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=your_domain_id
python scripts/simulator_view_asyn.py -m dex_evt_hand(机器人名称)
python scripts/simulator_view_asyn.py -m dex_evt_hand(机器人名称)--comm ros2_bridge(使用新ros2接口)
```

#### 关节状态随机覆盖

`simulator_view_asyn.py` 会监听固定话题 `/random_joint_error`，消息类型为 `std_msgs/msg/String`。仿真运行时，可以通过发布字符串命令随机选择一个关节，并覆盖该关节反馈状态中的指定字段。

```bash
# 随机选择一个关节，将反馈状态中的 error 设置为 1
ros2 topic pub --once /random_joint_error std_msgs/msg/String "{data: 'error_1'}"

# 随机选择一个关节，将反馈状态中的 speed 设置为 10.0
ros2 topic pub --once /random_joint_error std_msgs/msg/String "{data: 'vel_10'}"
```

命令格式为 `<类型>_<值>`：

- `error_<整数>`：随机选择一个关节，设置该关节反馈状态的错误码。
- `vel_<数值>`：随机选择一个关节，设置该关节反馈状态的速度，支持整数或浮点数。

## 主要脚本说明

### mujoco_dex_display.py
最简单的 MuJoCo 仿真显示脚本，加载模型并运行基本仿真。

### simulator_dex.py
完整的机器人控制器实现，包含：
- 位置控制和力矩控制模式
- 传感器数据读取
- 数据记录和可视化
- 控制模式切换

### simulator_view_asyn.py
异步版本的机器人仿真器，支持：
- 多线程运行
- ROS2 集成
- 键盘控制
- 实时数据发布

### elastic_band.py
弹性带控制器

## 机器人关节结构

DEX 机器人包含以下关节组：

1. **腿部关节**：
   - hip_pitch_l_joint, hip_roll_l_joint, hip_yaw_l_joint
   - knee_pitch_l_joint, ankle_pitch_l_joint, ankle_roll_l_joint
   - 右腿对应关节

2. **腰部关节**：
   - waist_yaw_joint, waist_roll_joint, waist_pitch_joint

3. **手臂关节**：
   - shoulder_pitch_l_joint, shoulder_roll_l_joint, shoulder_yaw_l_joint
   - elbow_pitch_l_joint, elbow_yaw_l_joint, wrist_pitch_l_joint, wrist_roll_l_joint
   - 右臂对应关节

## 控制接口

通过修改 `data.ctrl[]` 数组来控制关节力矩，通过读取 `data.sensordata[]` 获取传感器数据。

## 键盘控制

在仿真运行时：
- end：切换力控、位控
- numlock: 暂停、继续
- up: 升起机器人
- down: 降下机器人
- ESC: 释放机器人，可以自由运动


## 数据记录

仿真器会自动记录以下数据用于后续分析和可视化：
- 关节位置、速度、力矩
- IMU 方向、加速度、位置数据

## 注意事项

1. 确保 MuJoCo 模型文件路径正确
2. 如需 ROS2 支持，请先启动 ROS2 环境
3. 仿真速度受系统性能影响，可通过调整 timestep 参数优化