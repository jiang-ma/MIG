"""
FSM State Implementations
Concrete implementations of different FSM states
"""
from typing import Dict

import numpy as np
import onnxruntime as ort

from xmigcs.FSM.fsm_base import FSMState, FSMStateName
from xmigcs.common.joystick import ControlFlag
from xmigcs.common.robot_data import RobotData
import os
import yaml
from scipy.spatial.transform import Rotation
import time
# from xmigcs.utils.file_logger import FileLogger
from xmigcs import XMIGCS_ROOT_DIR


class FSMStateSTAND(FSMState):
    """站立状态实现 - 与C++版本完全一致"""

    def _reset_internal_state(self):
        """把所有随时间变化的内部状态重置成初始值"""

        # 1) 清空 obs / hist / actions
        self.observations_.fill(0.0)
        self.proprio_hist_buf_.fill(0.0)
        self.last_actions_.fill(0.0)
        self.actions_.fill(0.0)

        # 2) 标志位重置
        self.is_first_obs_ = True
        self.is_first_action_ = True
        self.is_first_step_ = True
        # reset command filter history
        for k in self._cmd_prev:
            self._cmd_prev[k] = 0.0
        self._cmd_prev["height_command"] = 0.98

        # 3) 期望关节 / 期望速度 / 力矩重置为“初始姿态”
        # 你已经有 self.joint_pos_array（mj 顺序，长度 len(self.joint_xml)）
        base = self.robot_data_.q_d_.shape[0] - self.motor_num_
        # 期望角 = 初始角
        self.robot_data_.q_d_[base:base +
                              len(self.joint_xml)] = self.joint_pos_array
        # 期望速度 = 0
        self.robot_data_.q_dot_d_[base:base + len(self.joint_xml)] = 0.0
        # 期望力矩 = 0（位置控制）
        self.robot_data_.tau_d_[base:base + len(self.joint_xml)] = 0.0

    def __init__(self, robot_data: RobotData):
        super().__init__(robot_data)

        # 获取包路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, "config", "stand.yaml")
        with open(config_path, 'r') as f:
            policy_config = yaml.safe_load(f)
        # Load configuration exactly like C++
        self.action_num_ = policy_config.get('actions_size')
        self.motor_num_ = policy_config.get('motor_num')
        self.dt_ = policy_config.get('dt')

        # self.file_logger = FileLogger(self.dt_, f"{XMIGCS_ROOT_DIR}/logs/stand", "commands")
        self.fps = 0.

        # Size configuration
        size_config = policy_config.get('size', {})
        self.num_hist_ = size_config.get('num_hist')
        self.obs_size_ = size_config.get('observations_size')

        # Control configuration
        control_config = policy_config.get('control', {})
        self.action_scale_ = control_config.get('action_scale')
        # self.gait_cycle_period_ = control_config.get('gait_cycle_period', 1.0)
        self.decimation_ = control_config.get('decimation')
        self.warm_start_time_ = control_config.get('warm_start_time', 0.01)

        # Normalization configuration
        norm_config = policy_config.get('normalization', {})
        clip_config = norm_config.get('clip_scales', {})
        obs_config = norm_config.get('obs_scales', {})

        self.clip_obs_ = clip_config.get('clip_observations', 100.0)
        self.clip_act_ = clip_config.get('clip_actions', 100.0)
        self.lin_vel_scale_ = obs_config.get('lin_vel')
        self.ang_vel_scale_ = obs_config.get('ang_vel')
        self.dof_pos_scale_ = obs_config.get('dof_pos')
        self.dof_vel_scale_ = obs_config.get('dof_vel')

        # Initialize buffers and actions
        self.observations_ = np.zeros(self.obs_size_ * self.num_hist_,
                                      dtype=np.float32)
        self.proprio_hist_buf_ = np.zeros(self.obs_size_ * self.num_hist_,
                                          dtype=np.float32)
        self.last_actions_ = np.zeros(self.action_num_, dtype=np.float32)
        self.actions_ = np.zeros(self.action_num_, dtype=np.float32)
        self._warm_start_pose = np.zeros(self.motor_num_, dtype=np.float32)

        # Flags matching C++
        self.is_first_obs_ = True
        self.is_first_action_ = True
        # self.phase_locked = False
        self.is_first_step_ = True
        step = (self.decimation_ if self.decimation_ else 1) * self.dt_
        if self.warm_start_time_ > 0 and step > 0:
            self._warm_start_steps = max(1, int(self.warm_start_time_ / step))
        else:
            self._warm_start_steps = 0
        self._warmup_inference_counter = 0

        # Command filtering (range/rate/smoothing)
        self._cmd_limits = {
            "height_command": (0.6, 0.98),
            "pitch_command": (-0.2, 0.4),
            "roll_command": (-0.15, 0.15),
            "yaw_command": (-1.5, 1.5),
        }
        self._cmd_rate_limit = 0.8  # per second
        self._cmd_smooth_alpha = 0.2
        self._cmd_prev = {k: 0.0 for k in self._cmd_limits.keys()}

        # Initialize ONNX session
        self.model_path = os.path.join(current_dir, "model",
                                       policy_config["model_path"])
        self._init_onnx_session()

        # ====== 从 ONNX metadata 里读 lab 侧关节信息 ======
        # self.onnx_model = onnx.load(self.model_path)
        # self.onnx_model = onnxruntime.InferenceSession(self.model_path)
        meta = self.ort_session_.get_modelmeta().custom_metadata_map

        # 从ONNX模型中读取参数
        self.joint_seq = None
        self.joint_pos_array_seq = None
        self.action_scale = None
        self.stiffness_array_seq = None
        self.damping_array_seq = None

        self.joint_seq = meta["joint_names"].split(",")
        self.joint_pos_array_seq = np.array(
            [float(x) for x in meta["default_joint_pos"].split(",")])
        self.action_scale = np.array(
            [float(x) for x in meta["action_scale"].split(",")])
        gain_joint_names = policy_config.get("gain_joint_names", self.joint_seq)
        if list(gain_joint_names) != list(self.joint_seq):
            raise ValueError(
                "[FSMStateSTAND] gain_joint_names in YAML does not match "
                f"the current ONNX joint_names.\n"
                f"YAML: {gain_joint_names}\n"
                f"ONNX: {self.joint_seq}")
        self.stiffness_array_seq = np.asarray(
            policy_config["kps"], dtype=np.float32)
        self.damping_array_seq = np.asarray(
            policy_config["kds"], dtype=np.float32)
        if len(self.stiffness_array_seq) != len(self.joint_seq):
            raise ValueError(
                "[FSMStateSTAND] YAML kps length does not match joint_names: "
                f"{len(self.stiffness_array_seq)} vs {len(self.joint_seq)}")
        if len(self.damping_array_seq) != len(self.joint_seq):
            raise ValueError(
                "[FSMStateSTAND] YAML kds length does not match joint_names: "
                f"{len(self.damping_array_seq)} vs {len(self.joint_seq)}")
        # Align action dimension with model metadata
        if len(self.action_scale) != self.action_num_:
            self.action_num_ = len(self.action_scale)
            self.actions_ = np.zeros(self.action_num_, dtype=np.float32)
            self.last_actions_ = np.zeros(self.action_num_, dtype=np.float32)
        # for prop in self.onnx_model.metadata_props:
        #     if prop.key == "joint_names":
        #         self.joint_seq = prop.value.split(",")
        #     if prop.key == "default_joint_pos":
        #         self.joint_pos_array_seq = np.array([float(x) for x in prop.value.split(",")])
        #     if prop.key == "joint_stiffness":
        #         self.stiffness_array_seq = np.array([float(x) for x in prop.value.split(",")])
        #     if prop.key == "joint_damping":
        #         self.damping_array_seq = np.array([float(x) for x in prop.value.split(",")])
        #     if prop.key == "action_scale":
        #         self.action_scale = np.array([float(x) for x in prop.value.split(",")])

        # # 设置从序列到实验室顺序的映射
        self.joint_xml = [
            "hip_pitch_l_joint",
            "hip_roll_l_joint",
            "hip_yaw_l_joint",
            "knee_pitch_l_joint",
            "ankle_pitch_l_joint",
            "ankle_roll_l_joint",
            "hip_pitch_r_joint",
            "hip_roll_r_joint",
            "hip_yaw_r_joint",
            "knee_pitch_r_joint",
            "ankle_pitch_r_joint",
            "ankle_roll_r_joint",
            "waist_yaw_joint",
            "waist_roll_joint",
            "waist_pitch_joint",
            "shoulder_pitch_l_joint",
            "shoulder_roll_l_joint",
            "shoulder_yaw_l_joint",
            "elbow_pitch_l_joint",
            "elbow_yaw_l_joint",
            "wrist_pitch_l_joint",
            "wrist_roll_l_joint",
            "shoulder_pitch_r_joint",
            "shoulder_roll_r_joint",
            "shoulder_yaw_r_joint",
            "elbow_pitch_r_joint",
            "elbow_yaw_r_joint",
            "wrist_pitch_r_joint",
            "wrist_roll_r_joint",
            "head_pitch_joint",
            "head_yaw_joint",
        ]

        # 从MjXUML顺序映射到实验室顺序
        # self.mj2lab = np.array([self.joint_xml.index(joint) for joint in self.joint_seq])
        self.lab2mj = []
        for name in self.joint_seq:
            if name not in self.joint_xml:
                raise ValueError(
                    f"[FSMStateSTAND] joint '{name}' from ONNX not found in joint_xml!"
                )
            self.lab2mj.append(self.joint_xml.index(name))
        self.lab2mj = np.array(self.lab2mj, dtype=int)

        # 从实验室顺序映射到MjXUML顺序
        # self.joint_pos_array = np.array([self.joint_pos_array_seq[self.joint_seq.index(joint)] for joint in self.joint_xml])
        # self.stiffness_array = np.array([self.stiffness_array_seq[self.joint_seq.index(joint)] for joint in self.joint_xml])
        # self.damping_array = np.array([self.damping_array_seq[self.joint_seq.index(joint)] for joint in self.joint_xml])
        # ====== 把 23 个 lab 关节 scatter 到 29 个 xml 里，多的 6 个保持默认 ======
        n_mj = len(self.joint_xml)

        # 29 长度，mujoco XML 顺序，先全 0 或者你想要的默认值
        self.joint_pos_array = np.zeros(n_mj, dtype=np.float32)
        self.stiffness_array = np.zeros(n_mj, dtype=np.float32)
        self.damping_array = np.zeros(n_mj, dtype=np.float32)

        # joint_pos_array_seq / stiffness_array_seq / damping_array_seq 是 23 长度，lab 顺序
        for lab_idx, mj_idx in enumerate(self.lab2mj):
            self.joint_pos_array[mj_idx] = self.joint_pos_array_seq[lab_idx]
            self.stiffness_array[mj_idx] = self.stiffness_array_seq[lab_idx]
            self.damping_array[mj_idx] = self.damping_array_seq[lab_idx]

        # 设置其他参数
        self.kps_lab = self.stiffness_array_seq
        self.kds_lab = self.damping_array_seq
        self.default_angles_lab = self.joint_pos_array_seq
        # 控制关节顺序（与导出的 action_scale 顺序一致）
        self.control_joint_names = [
            "hip_roll_l_joint",
            "hip_pitch_l_joint",
            "hip_yaw_l_joint",
            "knee_pitch_l_joint",
            "ankle_pitch_l_joint",
            "ankle_roll_l_joint",
            "hip_roll_r_joint",
            "hip_pitch_r_joint",
            "hip_yaw_r_joint",
            "knee_pitch_r_joint",
            "ankle_pitch_r_joint",
            "ankle_roll_r_joint",
            "waist_roll_joint",
            "waist_pitch_joint",
        ]
        # map control joints to lab indices
        self.control_lab_indices = []
        for name in self.control_joint_names:
            if name not in self.joint_seq:
                raise ValueError(
                    f"[FSMStateSTAND] control joint '{name}' not found in joint_seq!"
                )
            self.control_lab_indices.append(self.joint_seq.index(name))
        self.action_scale_lab = self.action_scale

        # n_mj = len(self.joint_xml)
        # self.kp_array = np.zeros(n_mj, dtype=np.float32)
        # self.kd_array = np.zeros(n_mj, dtype=np.float32)

        # for lab_idx, mj_idx in enumerate(self.lab2mj):
        #     self.kp_array[mj_idx] = self.kps_lab[lab_idx]
        #     self.kd_array[mj_idx] = self.kds_lab[lab_idx]
        self.last_run_time = time.perf_counter()

    def _init_onnx_session(self):
        """初始化ONNX推理会话"""
        try:
            # 配置SessionOptions
            options = ort.SessionOptions()

            # 启用图优化，使用所有可用的优化（包括算子融合等）
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            # 设置执行模式（可选，默认执行模式是顺序执行，但图优化会改变计算图）
            # 设置线程数（根据CPU核心数调整）
            # 建议设置为CPU物理核心数（非超线程数），因为超线程可能不会带来线性提升
            options.intra_op_num_threads = 1  # 设置计算图中的运算符内部并行线程数
            options.inter_op_num_threads = 1  # 设置多个运算符之间的并行线程数（如果模型有多个分支）

            # 启用内存优化（避免重复分配内存）
            options.enable_mem_pattern = False  # 对于固定输入大小，可以设为False以避免内存规划的开销
            options.enable_mem_reuse = True  # 启用内存重用机制

            self.ort_session_ = ort.InferenceSession(
                self.model_path, options, providers=['CPUExecutionProvider'])

        except Exception as e:
            self.ort_session_ = None

    def on_enter(self):
        """进入站立状态"""
        self._reset_internal_state()
        self.is_first_obs_ = True
        self.is_first_action_ = True
        self._warmup_inference_counter = 0
        if self.robot_data_ is not None:
            try:
                # self._warm_start_pose = self.robot_data_.get_joint_pos().copy()
                self._warm_start_pose = self.robot_data_.get_serial_joint_pos_desired()
            except Exception:
                self._warm_start_pose.fill(0.0)
        else:
            self._warm_start_pose.fill(0.0)

    def run(self, flag: ControlFlag):
        """运行站立状态 - 与C++版本完全一致"""
        # Only run policy inference every decimation_ steps
        if int(self.robot_data_.time_now_ / self.dt_) % self.decimation_ == 0:
            current_time = time.perf_counter()
            self.fps = 1 / (current_time - self.last_run_time)
            # print(f"Inference hz: {fps}")
            self.last_run_time = current_time

            self.compute_observation(flag)
            self.compute_actions()
            # lab 顺序目标角 23 维
            target_dof_pos_lab = self.default_angles_lab.copy()
            # Only update control joints according to exported control order
            for i in range(min(self.action_num_,
                               len(self.control_lab_indices))):
                lab_idx = self.control_lab_indices[i]
                target_dof_pos_lab[lab_idx] = (
                    self.actions_[i] * self.action_scale_lab[i] +
                    self.default_angles_lab[lab_idx])
            # directly drive waist yaw with command (filtered)
            if "waist_yaw_joint" in self.joint_seq:
                yaw_lab_idx = self.joint_seq.index("waist_yaw_joint")
                target_dof_pos_lab[yaw_lab_idx] = self._filter_command(
                    "yaw_command", self.robot_data_.floating_base_cmd_[2], 2.0)

            # 拿一份当前 mj 顺序的关节角（或你原来用的 default 也行）
            # target_dof_pos_mj = self.robot_data_.get_joint_pos().copy()
            target_dof_pos_mj = self.robot_data_.get_serial_joint_pos_desired()

            # 只更新 23 个受控 DOF
            target_dof_pos_mj[self.lab2mj] = target_dof_pos_lab
            # target_dof_pos_mj = np.zeros(29)
            # target_dof_pos_lab = self.actions_ * self.action_scale_lab + self.default_angles_lab
            # target_dof_pos_mj[self.mj2lab] = target_dof_pos_lab
            commanded_pos = target_dof_pos_mj
            # if self._warm_start_steps > 0 and self._warmup_inference_counter < self._warm_start_steps:
            #     self._warmup_inference_counter += 1
            #     blend = self._warmup_inference_counter / float(
            #         self._warm_start_steps)
            #     commanded_pos = (
            #         1.0 -
            #         blend) * self._warm_start_pose + blend * target_dof_pos_mj

            base = self.robot_data_.q_d_.shape[0] - self.motor_num_
            self.robot_data_.q_d_[base:base +
                                  len(self.joint_xml)] = commanded_pos

            self.robot_data_.q_dot_d_[base:base + len(self.joint_xml)] = 0.0
            self.robot_data_.tau_d_[base:base + len(self.joint_xml)] = 0.0
            # q_des_lab = self.default_angles_lab + self.actions_ * self.action_scale_lab
            # qdot_des_lab = np.zeros_like(q_des_lab, dtype=np.float32)

            self.last_actions_[:] = self.actions_

        self.robot_data_.joint_kp_p_[:len(self.joint_xml
                                          )][self.lab2mj] = self.kps_lab
        self.robot_data_.joint_kd_p_[:len(self.joint_xml)][self.lab2mj] = self.kds_lab

    def _filter_command(self, name: str, value: float, cmd_rate_limit:float) -> float:
        """Clamp, slew-limit, and smooth command signals to avoid abrupt jumps."""
        if name not in self._cmd_limits:
            return value
        low, high = self._cmd_limits[name]
        value = float(np.clip(value, low, high))
        prev = self._cmd_prev.get(name, 0.0)
        dt = self.dt_ * (self.decimation_ if self.decimation_ else 1)
        max_delta = cmd_rate_limit * dt
        delta = np.clip(value - prev, -max_delta, max_delta)
        limited = prev + delta
        smoothed = (1.0 - self._cmd_smooth_alpha
                    ) * prev + self._cmd_smooth_alpha * limited
        self._cmd_prev[name] = smoothed
        return smoothed

    def compute_observation(self, flag: ControlFlag):

        roll, pitch, yaw = (
            float(self.robot_data_.imu_data_[2]),
            float(self.robot_data_.imu_data_[1]),
            float(self.robot_data_.imu_data_[0]),
        )
        quat_wxyz = self.euler_to_quaternion_scipy(roll, pitch, yaw)
        q_xyzw = np.array(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
            dtype=np.float32)
        gravity_init = self.quat_rotate_inverse_numpy(
            q_xyzw, np.array([0., 0., -1.], dtype=np.float32))

        # Command vector exactly like C++
        # roll_cmd = self._filter_command("roll_command", getattr(flag, "roll_command", 0.0))
        # pitch_cmd = self._filter_command("pitch_command", getattr(flag, "pitch_command", 0.0))
        # yaw_cmd = self._filter_command("yaw_command", getattr(flag, "yaw_command", 0.0))
        # raw_height = getattr(flag, "height_command", None)
        roll_raw = self.robot_data_.floating_base_cmd_[0]
        pitch_raw = self.robot_data_.floating_base_cmd_[1]
        yaw_raw = self.robot_data_.floating_base_cmd_[2]
        raw_height = self.robot_data_.floating_base_cmd_[3]
        if raw_height is None or raw_height == 0.0:
            raw_height = 0.98

        if self.is_first_obs_:
            # 初始化命令滤波器的前一值，避免首帧被速率/平滑限制影响
            init_cmds = {
                "roll_command": roll_raw,
                "pitch_command": pitch_raw,
                "yaw_command": yaw_raw,
                "height_command": raw_height,
            }
            for name, val in init_cmds.items():
                if name in self._cmd_limits:
                    low, high = self._cmd_limits[name]
                    self._cmd_prev[name] = float(np.clip(val, low, high))
            roll_cmd = self._cmd_prev["roll_command"]
            pitch_cmd = self._cmd_prev["pitch_command"]
            yaw_cmd = self._cmd_prev["yaw_command"]
            height_cmd = self._cmd_prev["height_command"]
        else:
            init_cmds = {
                "roll_command": roll_raw,
                "pitch_command": pitch_raw,
                "yaw_command": yaw_raw,
                "height_command": raw_height,
            }
            # print(f'init_cmds: {init_cmds}')
            roll_cmd = self._filter_command("roll_command", roll_raw, self._cmd_rate_limit)
            pitch_cmd = self._filter_command("pitch_command", pitch_raw, self._cmd_rate_limit)
            yaw_cmd = self._filter_command("yaw_command", yaw_raw, self._cmd_rate_limit)
            height_cmd = self._filter_command("height_command", raw_height, self._cmd_rate_limit)
        command = np.array([
            0.0,
            0.0,
            yaw_cmd,
            roll_cmd,
            pitch_cmd,
            height_cmd,
        ], dtype=np.float32)
        # print(f'Input command: {command}')
        # self.file_logger.data_log([self.fps] + command.tolist())

        # IMU data exactly like C++
        # rpy = np.array([
        #     self.robot_data_.imu_data_[2],  # roll
        #     self.robot_data_.imu_data_[1],  # pitch
        #     self.robot_data_.imu_data_[0]   # yaw
        # ], dtype=np.float32) * 1.0

        gyro = np.array([
            self.robot_data_.imu_data_[3], self.robot_data_.imu_data_[4],
            self.robot_data_.imu_data_[5]
        ],
                        dtype=np.float32) * self.ang_vel_scale_

        q_mj = self.robot_data_.get_joint_pos()
        qdot_mj = self.robot_data_.get_joint_vel()

        ang_vel = self.robot_data_.get_angular_velocity()
        q_mj = self.robot_data_.get_joint_pos()  # mj 顺序，长度 29
        dq_mj = self.robot_data_.get_joint_vel()

        # 只取 23 个受控关节，变成 lab 顺序
        qj = q_mj[self.lab2mj]
        dqj = dq_mj[self.lab2mj]

        qj = qj - self.default_angles_lab

        # Concatenate exactly like C++
        proprio = np.concatenate([
            ang_vel,  # 3 elements
            gravity_init,  # 3 elements
            command,  # 6 elements
            qj,  # 23 elements
            dqj,  #23  elements
            self.last_actions_,  # 23 elements
        ])  # Total: 47 elements

        # History buffer management exactly like C++
        if self.is_first_obs_:
            for i in range(self.num_hist_):
                start_idx = i * self.obs_size_
                end_idx = start_idx + self.obs_size_
                self.proprio_hist_buf_[start_idx:end_idx] = proprio
            self.is_first_obs_ = False
        else:
            # Shift history: head((num_hist-1)*obs_size) = tail((num_hist-1)*obs_size)
            shift_size = (self.num_hist_ - 1) * self.obs_size_
            self.proprio_hist_buf_[:shift_size] = self.proprio_hist_buf_[
                self.obs_size_:]
            self.proprio_hist_buf_[shift_size:] = proprio

        # Clip observations exactly like C++
        self.observations_ = np.clip(self.proprio_hist_buf_, -self.clip_obs_,
                                     self.clip_obs_)

    @staticmethod
    def euler_to_quaternion_scipy(roll, pitch, yaw, degrees=False):
        r = Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=degrees)
        q_xyzw = r.as_quat()
        return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]],
                        dtype=np.float32)

    @staticmethod
    def quat_rotate_inverse_numpy(q_xyzw, v):
        q_w = q_xyzw[3]
        q_v = q_xyzw[:3]
        a = v * (2.0 * q_w * q_w - 1.0)
        b = np.cross(q_v, v) * (2.0 * q_w)
        c = q_v * (2.0 * np.dot(q_v, v))
        return a - b + c

    def compute_actions(self):
        """使用ONNX模型计算动作 - 与C++版本完全一致"""
        if self.ort_session_ is None:
            return
        try:
            input_data = self.observations_.reshape(1, -1).astype(np.float32)
            input_name = self.ort_session_.get_inputs()[0].name
            outputs = self.ort_session_.run(None, {input_name: input_data})
            output_data = outputs[0][0]
            # 策略输出就是 14 维（control_joint_ids 顺序），直接拷贝并裁剪
            self.actions_.fill(0.0)
            for i in range(min(self.action_num_, len(output_data))):
                self.actions_[i] = np.clip(output_data[i], -self.clip_act_,
                                           self.clip_act_)
            if self.is_first_action_:
                for i in range(self.obs_size_):
                    pass
                self.is_first_action_ = False
        except Exception as e:
            pass

    def on_exit(self):
        """退出站立状态"""
        # 关掉 obs 日志文件
        if getattr(self, "obs_log_file", None) is not None:
            try:
                self.obs_log_file.flush()
                self.obs_log_file.close()
            except Exception as e:
                pass
            self.obs_log_file = None

        # if getattr(self, "log_file_", None) is not None:
        #     self.log_file_.flush()
        #     self.log_file_.close()
        #     self.log_file_ = None
        #     print(f"[FSMStateSTAND] log saved to {self.log_path_}")

    def check_transition(self, *args, **kwargs):
        """检查状态转换"""
        pass
