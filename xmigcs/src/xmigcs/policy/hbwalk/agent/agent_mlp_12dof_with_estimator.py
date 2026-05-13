# Copyright (c) 2025 Xuxin 747302550@qq.com. 保留所有权利. 未经许可，禁止复制、修改或分发
import numpy as np
import onnxruntime as ort
import time
import os.path as osp
from xmigcs.utils.exp_filter import expFilter
from xmigcs.policy.hbwalk.agent.agent_mlp_12dof import agent_mlp_12dof
from xmigcs.policy.hbwalk.model import MODEL_DIR

class agent_mlp_12dof_with_estimator(agent_mlp_12dof):
    def __init__(self):
        self.num_actions = 12
        self.prop_obs_history = 15
        self.num_prop_obs = 47
        self.num_estimator_obs = 42

        self.dt = 0.01
        self.decimation = 1

        policy_path = osp.join(MODEL_DIR, "dex_evt_20251215_171036_gait0d9_sym5_model_10000.onnx")
        estimator_path = osp.join(MODEL_DIR, "evt_20251216_162748_gait0d9_sym5_estimator_train_model_2800.onnx")
        self.action_scale = 0.5
        self.gait_period = 0.9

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
        self.onnx_session_estimator = ort.InferenceSession(
            estimator_path,
            providers=providers,
            sess_options=options
        )

        self.prop_obs_history = np.zeros((self.prop_obs_history, self.num_prop_obs))
        self.last_actions_buf = np.zeros(self.num_actions)
        self.base_lin_vel_estimated = np.zeros(3)
        self.exp_filter = expFilter(0.3)
        self.last_timestamp = time.perf_counter()
        self.phase = 0
        self.lock_phase = False
        self.lock_count = 0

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
            "timestamp": np.array([time.perf_counter()], dtype=float),
        }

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

        # estimator
        estimator_obs_history = prop_obs_history[:, 5:]
        input_feed = {
            "input": estimator_obs_history.flatten()[None, :].astype(np.float32),
        }
        self.base_lin_vel_estimated[:] = np.squeeze(self.onnx_session_estimator.run(["output"], input_feed))
        # print_colored(f"base_lin_vel_estimated:{self.base_lin_vel_estimated}")
        return dof_pos_target_urdf

if __name__ == "__main__":
    a = agent_mlp_12dof_with_estimator()
    np.set_printoptions(formatter={"float": "{:.2f}".format})
    for i in range(100):
        pass
