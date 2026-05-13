# xMIGCS

xMIGCS (X-humanoid Motion Intelligence Group Control System) 是一个用于机器人控制的软件系统，专注于通过有限状态机（FSM）和策略模块实现对机器人的灵活控制。项目服务于运动智能领域的研究与开发，支持多种控制模式和外部输入方式（如键盘、手柄等）。

## 功能特性

- **状态机管理**: 基于 FSM 模块实现机器人行为的状态流转控制
- **多策略支持**: 提供多种控制策略（如 dh, mlp, pbhc, zero 等）
- **人机交互控制**: 支持键盘、手柄等外设进行机器人实时操控
- **配置驱动**: 使用 YAML 文件进行参数配置，支持不同场景下的快速部署
- **模块化设计**: 各策略独立封装，便于扩展与维护

## 安装与运行

### 环境要求

- Python 3.12
- Git (用于版本控制)
- bodyctrl_msgs

### 安装步骤

#### 方法1：使用uv构建环境和编译、安装

```bash
cd your_project_folder
git clone https://git.x-humanoid-cloud.com/motion-intelligence-group/xmigcs.git .
cd xmigcs
```

##### 执行一步安装命令

```bash
./install.sh
```

##### 如遇报错，执行下面的分步安装

```bash
# 安装uv
curl -LsSf https://astral.sh/uv/install.sh | sh
# 如遇网络问题，使用下面方式安装,注意不要下载到xmigcs目录下
uname -m # 查看系统架构,如x86_64，则执行
wget https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz
#解压
tar -xzf uv-*.tar.gz
cd uv-*/
# 将 uv 可执行文件移动到系统目录
sudo mv uv /usr/local/bin/
#确保目标目录在 PATH 中
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc  # 如果用bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc  # 如果用zsh
# 创建环境
uv venv && uv sync --no-install-project
# 开发环境方式部署
source .venv/bin/activate
export XMIGCS_DEV=1
uv pip install -e .

# 安装脚踝串并联转换库！！！
wget http://10.10.250.160:5000/download/evt2%E8%84%9A%E8%B8%9D/sptlib_python-0.1.0-cp312-cp312-linux_x86_64.whl
uv pip install sptlib_python-0.1.0-cp312-cp312-linux_x86_64.whl
```

#### 安装 xlog

`install.sh` 会安装 xlog 预编译包。如果一键安装失败，请查看 [XLOG_USAGE.md](XLOG_USAGE.md) 来完成安装。

### 代码打包(ubuntu 24环境下执行)

```bash
# 生产环境，编译wheel包(仅需要构建wheel包才运行下面的代码)
cd xmigcs
source .venv/bin/activate
unset XMIGCS_DEV
rm -r build
rm -r dist
uv build --wheel
# 安装xMIGCS wheel包
#仿真
uv pip install dist/xmigcs-*.whl
#真机
pip show xmigcs
#如果上面有输出，就手动卸载
pip uninstall xmigcs --break-system-packages
# 将运控包拷贝到Ubuntu下,运行下面的指令安装包
pip install xmigcs-xx.whl(替换为拷贝的运控包) --break-system-packages
# 确认安装成功，查看版本
pip show xmigcs
```

### 运行项目

```bash
# 真机上启动body_control
sudo su
source /home/ubuntu/xos/setup.bash
ros2 launch body_control body_control.launch.py
# 如果需要单独启动手柄
sudo su
source /home/ubuntu/xos/setup.bash
ros2 launch joystick joystick.launch.py
# 启动主控制节点
export ROS_DOMAIN_ID=YOUR_DOMAIN_ID
source /home/ubuntu/xos/setup.bash
# 真机上启动xMIGCS, 使用开发者方式安装的启动方式
cd xmigcs
source .venv/bin/activate
# 使用 配置文件中的通信方式
xmigcs
# 使用 使用参数传入的通信模式
xmigcs --ros-args -p comm_mode:=ros2_bridge
# 仿真模式启动xMIGCS
cd xmigcs
source .venv/bin/activate
# 使用 配置文件中的通信方式
xmigcs_sim
# 使用 使用参数传入的通信模式
xmigcs_sim --ros-args -p comm_mode:=ros2_bridge
```

## 控制器使用说明

### XBOX手柄键位映射

```bash
# 启动XBOX手柄数据节点
export ROS_DOMAIN_ID=YOUR_DOMAIN_ID
source /opt/ros/jazzy/setup.bash
ros2 run joy joy_node --ros-args --remap joy:=xbox_data
```

xMIGCS支持标准XBOX手柄控制，以下是详细键位映射关系：

#### 状态映射关系

##### 单按钮状态切换


| 按钮  | 对应状态     | 功能说明   |
| --- | -------- | ------ |
| X   | gotoZERO | 回到零位状态 |
| Y   | gotoSTOP | 停止状态   |


##### 基础运动控制


| 控制方式  | 功能            |
| ----- | ------------- |
| 左摇杆Y轴 | 前后移动控制（正向为前进） |
| 左摇杆X轴 | 左右移动控制        |
| 右摇杆X轴 | 机身旋转控制        |


### 云卓手柄键位映射

xMIGCS支持标准云卓手柄控制，开始使用前先确保所有键都回中，以下是详细键位映射关系：

#### 状态映射关系

##### 单按钮状态切换


| 按钮  | 对应状态     | 功能说明 |
| --- | -------- | ---- |
| C   | gotoSTOP | 停止状态 |


##### 基础运动控制


| 控制方式   | 功能            |
| ------ | ------------- |
| 左摇杆Y1轴 | 前后移动控制（正向为前进） |
| 左摇杆X1轴 | 左右移动控制        |
| 右摇杆X2轴 | 机身旋转控制        |


## 项目结构

```
.
├── src/                    # 源代码
│   └── xmigcs/             # 核心源码
│       ├── FSM/            # 状态机模块
│       ├── common/         # 通用模块
│       ├── config/         # 配置文件
│       ├── policy/         # 策略模块
│       ├── rl_control_node.py      # 主控制节点
│       └── rl_control_node_sim.py  # 仿真主控制节点
├── test/                   # 测试文件
│   ├── compare_dex_versions.py          # 版本对比测试
│   ├── compare_optimized_dex_vs_new.py  # 优化版对比测试
│   ├── compare_optimized_versions.py    # 优化版本对比测试
│   ├── performance_comparison.py        # 性能对比测试
│   ├── test_all_xbox_mappings.py        # Xbox映射测试
│   ├── test_ankle_convert.py            # 踝关节转换测试
│   └── test_ankle_performance.py        # 踝关节性能测试
├── .gitignore              # Git忽略配置
├── install_source.sh       # 源码安装脚本
├── install_wheel.sh        # Wheel包安装脚本
├── install_wheel_real.sh   # 真机Wheel包安装脚本
├── MANIFEST.in             # 包清单
├── pyproject.toml          # 项目配置文件
├── README.md               # 项目说明文档
├── requirements.txt        # 依赖包列表
├── setup.py                # 安装配置
└── uv.lock                 # uv依赖锁定文件
```

## 如何添加新的控制策略

1. 在 policy 目录下创建新的策略文件夹，例如 dance
2. 在新文件夹中创建以下文件：
  - fsm_dance.py - 实现具体的FSM状态类
  - config/dance.yaml - 策略配置文件（可选）
3. 在 fsm_dance.py 中实现 FSMState 类：

```python
    from xmigcs.FSM.fsm_base import FSMState, FSMStateName, ControlFlag
    from xmigcs.common.robot_data import RobotData

    class FSMStateDANCE(FSMState):
        def __init__(self, robot_data: RobotData):
            super().__init__(robot_data)
            # 初始化策略特定变量

        def on_enter(self):
            # 进入状态时的初始化操作
            pass

        def run(self, flag: ControlFlag):
            # 策略的主要运行逻辑
            pass

        def on_exit(self):
            # 退出状态时的清理操作
            pass

        def check_transition(self, *args, **kwargs):
            # 检查是否需要转换到其他状态
            pass
```

1. 在 config/dex_config.yaml 中注册新状态：

```yaml
states:
  STOP: 0
  # ... 其他状态
  DANCE: 最后的状态值+1 

transitions:
  gotoSTOP:
    - {from: DANCE, to: STOP}
  
  gotoDANCE:
    - {from: DANCE, to: DANCE}
    - {from: 其他状态, to: DANCE}
```

1. 在控制接口（如 common/joystick.py）中添加对应遥控器按键控制的状态映射

## 开发与贡献

欢迎对项目进行贡献，开发前请确保：

1. 遵循项目代码规范
2. 添加适当的测试用例
3. 提交前运行所有测试确保无误

## 许可证

本项目仅供内部使用。

## 项目状态

项目正在积极开发中。