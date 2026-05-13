# Copyright (c) 2025 Xuxin 747302550@qq.com. 保留所有权利. 未经许可，禁止复制、修改或分发
import numpy as np
import onnxruntime as ort
import time
import os.path as osp
from xmigcs.utils.exp_filter import expFilter
from xmigcs.policy.hbwalk.agent.agent_mlp_12dof import agent_mlp_12dof
from xmigcs.policy.hbwalk.model import MODEL_DIR

class agent_mlp_12dof_amp_gym(agent_mlp_12dof):
    def __init__(self):
        self.num_actions = 12
        self.prop_obs_history = 15
        self.num_prop_obs = 47

        self.dt = 0.01
        self.decimation = 1

        policy_path = osp.join(MODEL_DIR, "evt_20251223_170851_gait0d9_amp_baseline_s0d16_h0d954_rough_resume_model_11200.onnx")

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

        self.prop_obs_history = np.zeros((self.prop_obs_history, self.num_prop_obs))
        self.last_actions_buf = np.zeros(self.num_actions)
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
        scale = 0.
        self.default_dof_pos = np.array([
            -0.25 * scale, 0., 0., 0.5 * scale, -0.25 * scale, 0.,   # 左腿
            -0.25 * scale, 0., 0., 0.5 * scale, -0.25 * scale, 0.,   # 右腿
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
        dof_pos_target_urdf = super().inference(obs_group)

        # 单边限制膝盖
        low_limit = np.array([-99] * self.num_actions)
        # low_limit[[3,9]] = -0.09 - 0.1
        dof_pos_target_urdf_c = dof_pos_target_urdf.clip(min=low_limit)

        return dof_pos_target_urdf_c

if __name__ == "__main__":
    a = agent_mlp_12dof_amp_gym()
    np.set_printoptions(formatter={"float": "{:.2f}".format})
    for i in range(100):
        pass
