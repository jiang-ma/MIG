# Copyright (c) 2025 Xuxin 747302550@qq.com. 保留所有权利. 未经许可，禁止复制、修改或分发
import numpy as np
import onnxruntime as ort
import math
import time
import os.path as osp
from xmigcs.utils.exp_filter import expFilter
from xmigcs.utils.tool_functions import wrap_to_pi, heading_to_yaw
# from xmigcs.utils.file_logger import FileLogger
from xmigcs.policy.navigate.model import MODEL_DIR

class agent_navigate_gym:
    def __init__(self):
        self.num_actions = 12
        self.prop_obs_history = 15
        self.num_prop_obs = 49

        self.dt = 0.01
        self.decimation = 1

        # policy_path = osp.join(MODEL_DIR, "evt_navigate_20251224_215657_rough_resume_model_10000.onnx")
        policy_path = osp.join(MODEL_DIR, "evt_navigate_20251231_123245_rough_resume_phase_diffuse_model_12000.onnx")

        self.action_scale = 0.5
        self.gait_period = 0.9
        self.target_dist_threshold = 0.1
        self.target_heading_threshold = 0.2  # +-5deg

        self.clip_observation = 100.
        self.clip_action = 100
        self.obs_scale = {
            "dof_pos": 1.0,
            "dof_vel": 0.05,
            "ang_vel": 1.0,
            "lin_vel": 2.0,
            "action": 1.0,
        }

        providers = [
            "CUDAExecutionProvider",  # 优先使用GPU
            "CPUExecutionProvider"    # 回退到CPU
        ] if ort.get_device() == "GPU" else ["CPUExecutionProvider"]

        # 启用线程优化配置
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # 设置计算线程数
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        # 创建推理会话
        self.onnx_session = ort.InferenceSession(
            policy_path,
            providers=providers,
            sess_options=options
        )

        self.prop_obs_history = np.zeros((self.prop_obs_history, self.num_prop_obs))
        self.last_actions_buf = np.zeros(self.num_actions)
        self.exp_filter = expFilter(0.7)  # 强滤波
        self.last_timestamp = time.perf_counter()
        self.phase = 0
        self.lock_phase = False
        self.lock_count = 0

        # logger使用相对于当前文件的路径
        current_dir = osp.dirname(__file__)
        log_dir = osp.join(current_dir, "..")
        # self.file_logger = FileLogger(self.dt, log_dir, "commands")

        self.agent_names = [
            "hip_pitch_l_joint", "hip_roll_l_joint", "hip_yaw_l_joint", "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
            "hip_pitch_r_joint", "hip_roll_r_joint", "hip_yaw_r_joint", "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
        ]
        self.env_names = [
            "hip_pitch_l_joint", "hip_roll_l_joint", "hip_yaw_l_joint", "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
            "hip_pitch_r_joint", "hip_roll_r_joint", "hip_yaw_r_joint", "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
            "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
            "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint", "elbow_pitch_l_joint", "elbow_yaw_l_joint", "wrist_pitch_l_joint", "wrist_roll_l_joint",
            "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint", "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint", "wrist_roll_r_joint"
        ]
        self.env_to_agent = [self.env_names.index(name) for name in self.agent_names]
        self.default_dof_pos = np.array([
            -0.25, 0, 0, 0.5, -0.25, 0.0,   # 左腿
            -0.25, 0, 0, 0.5, -0.25, 0.0,   # 右腿
        ])[self.env_to_agent]

        self.default_obs_group = {
            "dof_pos": np.zeros(self.num_actions, dtype=float),
            "dof_vel": np.zeros(self.num_actions, dtype=float),
            "angular_velocity": np.zeros(3, dtype=float),
            "euler_rad": np.zeros(3, dtype=float),
            "commands": np.zeros(3, dtype=float),
            "navigate_commands": np.zeros(3, dtype=float),
            "navigate_mode": True,
            "timestamp": np.array([time.perf_counter()], dtype=float),
        }

    def bootstrap(self):
        "预热用"
        self.inference(self.default_obs_group)

    def build_observations_one_step(self, obs_group):
        for obs in obs_group.values():
            if type(obs) == np.ndarray:
                obs = obs.clip(-self.clip_observation, self.clip_observation)

        walk_cmd = obs_group["commands"]
        vx = walk_cmd[0]
        vy = walk_cmd[1]
        yaw_cmd = walk_cmd[2]
        navigate_cmd = obs_group["navigate_commands"]
        navigate_cmd = self.exp_filter.filter(navigate_cmd)
        bcs_x = navigate_cmd[0].clip(min=-1.0, max=1.0)
        bcs_y = navigate_cmd[1].clip(min=-1.0, max=1.0)
        # target_heading = navigate_cmd[2]
        yaw_navigate_cmd = navigate_cmd[2].clip(min=-1.0, max=1.0)
        current_heading = obs_group["euler_rad"][2]
        navigate_mode = obs_group["navigate_mode"]
        if not navigate_mode:
            cmd_small = np.linalg.norm(walk_cmd) < 0.05
            if cmd_small:
                vx = 0
                vy = 0
                yaw_cmd = 0
        else:
            target_dist = np.sqrt(bcs_x**2 + bcs_y**2)
            target_dist_good = target_dist < self.target_dist_threshold
            # target_heading_good = np.abs(wrap_to_pi(current_heading - target_heading)) < self.target_heading_threshold
            target_heading_good = np.abs(yaw_navigate_cmd) < self.target_heading_threshold
            cmd_small = target_dist_good and target_heading_good
            # if cmd_small:
            #     bcs_x = 0
            #     bcs_y = 0
            #     yaw_navigate_cmd = 0
            #     navigate_mode = False
            #     vx = 0
            #     vy = 0
            #     yaw_cmd = 0

        cmd_norm = np.linalg.norm(walk_cmd)

        # update phase
        if cmd_norm >= 0.05:
            self.lock_phase = False
        elif cmd_norm < 0.05 and not self.lock_phase:
            # 只在phi=0./0.5的时候切换为站立
            tolerance = self.dt
            if (self.phase > 1 - tolerance) or (self.phase < tolerance):
                self.lock_count += 1
                if self.lock_count >= 1:
                    self.phase = 0.
                    self.lock_phase = True
                    self.lock_count = 0
            elif abs(self.phase - 0.5) < tolerance:
                self.lock_count += 1
                if self.lock_count >= 1:
                    self.phase = 0.5
                    self.lock_phase = True
                    self.lock_count = 0

        current_timestamp = obs_group["timestamp"]
        if not self.lock_phase:
            self.phase += (current_timestamp - self.last_timestamp) / self.gait_period
            self.phase = math.fmod(self.phase, 1.0)
        self.last_timestamp = current_timestamp

        # print(f"phase:{self.phase:.3f}, L:{self.lock_count}")

        sin_phase = np.sin(2 * np.pi * self.phase)
        cos_phase = np.cos(2 * np.pi * self.phase)

        # 相位淡化处理
        dist = np.sqrt(bcs_x**2 + bcs_y**2)
        diffuse_coef = 1.0
        diffuse_upper_threshold = 0.8
        diffuse_lower_threshold = 0.3
        if dist < diffuse_upper_threshold:
            diffuse_coef = ((dist - diffuse_lower_threshold) / (diffuse_upper_threshold - diffuse_lower_threshold))**2  # 二次衰减
        if dist < diffuse_lower_threshold:
            diffuse_coef = 0.
        if not navigate_mode:
            diffuse_coef = 1.0
        sin_phase *= diffuse_coef
        cos_phase *= diffuse_coef

        obs_phase = np.array([sin_phase, cos_phase])

        # vel_norm, bcs_x, bcs_y, yaw, mode
        if not navigate_mode:
            # 正常行走时把速度转换成速度大小(vel_norm)+方向(bcs_x,y)
            vel_norm = np.sqrt(vx**2 + vy**2) + 1e-6
            bcs_x = vx / vel_norm
            bcs_y = vy / vel_norm
            obs_commands = np.array([
                vel_norm * self.obs_scale["lin_vel"],
                bcs_x,
                bcs_y,
                yaw_cmd * self.obs_scale["ang_vel"],
                0.,
            ])
        else:
            # 导航模式下把heading转换成yaw
            # yaw_cmd = heading_to_yaw(current_heading, target_heading, kp=1.0)
            yaw_cmd = yaw_navigate_cmd
            obs_commands = np.array([
                0,
                bcs_x,
                bcs_y,
                yaw_cmd * self.obs_scale["ang_vel"],
                1.,
            ])

        # self.file_logger.data_log(walk_cmd.tolist() + navigate_cmd.tolist() + obs_phase.tolist() + [navigate_mode] + obs_commands.tolist())

        obs_euler_rad = obs_group["euler_rad"] * 1.0
        obs_base_ang_vel = obs_group["angular_velocity"] * self.obs_scale["ang_vel"]

        obs_dof_pos = (obs_group["dof_pos"] - self.default_dof_pos) * self.obs_scale["dof_pos"]  # 注意要减掉default
        obs_dof_vel = obs_group["dof_vel"] * self.obs_scale["dof_vel"]
        obs_last_action = self.last_actions_buf * self.obs_scale["action"]

        prop_obs = np.concatenate([
            obs_phase,  # 2
            obs_commands,  # 3/4
            obs_dof_pos,  # 12
            obs_dof_vel,  # 12
            obs_last_action,  # 12
            obs_base_ang_vel,  # 3
            obs_euler_rad,  # 3
        ])  # 47/48

        prop_obs = np.clip(prop_obs, -self.clip_observation, self.clip_observation)
        return prop_obs

    def build_observations(self, obs_group):
        prop_obs = self.build_observations_one_step(obs_group)

        # [history, obs_length]
        # 历史观测更新：向左滚动，新观测放在最后
        self.prop_obs_history = np.roll(self.prop_obs_history, shift=-1, axis=0)
        self.prop_obs_history[-1, :] = prop_obs

        return self.prop_obs_history.copy()

    def inference(self, obs_group):
        prop_obs_history = self.build_observations(obs_group)

        input_feed = {
            "input": prop_obs_history.flatten()[None, :].astype(np.float32),
        }
        actions = np.squeeze(self.onnx_session.run(["output"], input_feed))
        actions = np.clip(actions, -self.clip_action, self.clip_action)

        self.last_actions_buf = actions

        dof_pos_target_urdf = actions * self.action_scale + self.default_dof_pos

        # dof_pos_target_urdf = self.exp_filter.filter(dof_pos_target_urdf)
        return dof_pos_target_urdf

    def reset(self, first_obs_group=None):
        self.last_actions_buf = np.zeros(self.num_actions)
        if first_obs_group is None:
            first_obs_group = self.default_obs_group
        norminal_obs = self.build_observations_one_step(first_obs_group)
        self.prop_obs_history[:, :] = norminal_obs[None, :]
        self.exp_filter.reset()
        self.last_run_time = time.perf_counter()
        self.phase = 0

if __name__ == "__main__":
    a = agent_navigate_gym()
    np.set_printoptions(formatter={"float": "{:.2f}".format})
    for i in range(100):
        pass
