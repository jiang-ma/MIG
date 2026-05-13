from typing import Optional

from xmigcs.common.robot_data import RobotData
from xmigcs.policy.niukua.fsm_niukua import FSMStateNIUKUA
import os
import time
import xlog
from xmigcs.FSM.fsm_base import FSMState, FSMStateName

class FSMStateLAYUP(FSMStateNIUKUA):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    default_config_path = os.path.join(current_dir, "config", "layup.yaml")
    right_hand_last_two_motor_indices = (27, 28)
    right_hand_last_two_targets = (-1.2, 0.0,)
    
    def __init__(self, robot_data: RobotData, config_path: Optional[str] = None):
        super().__init__(
            robot_data,
            config_path=config_path or self.default_config_path,
            variant_name="layup",
        )
        self._last_exit_blocked_log_time = 0.0


    def inner_run(self):
        super().inner_run()
        self._override_right_hand_last_two_joints()

    def _override_right_hand_last_two_joints(self):
        floating_base_dof = self.robot_data_.q_d_.shape[0] - self.robot_data_.motor_num
        for motor_index, target in zip(
            self.right_hand_last_two_motor_indices,
            self.right_hand_last_two_targets,
        ):
            qd_index = floating_base_dof + motor_index
            self.robot_data_.q_d_[qd_index] = target
            self.robot_data_.q_dot_d_[qd_index] = 0.0
            self.robot_data_.tau_d_[qd_index] = 0.0


    def check_transition(self, *args, **kwargs):
        """检查是否允许切入/退出 layup。"""
        result = {}
        result['allow_transition'] = True
        action = kwargs.get("action")
        target_state = kwargs.get("target_state")
        if action == "enter":
            #TODO: 判断是否允许切入 layup
            return result
        else :
            # 如果目标状态为停止，则允许退出 layup
            if target_state == FSMStateName.STOP:
                return result
            # 如果当前机器人未执行完成 layup 动作，则禁止退出 layup
            if not self.counter_step > self.motion_length:
                current_time = time.perf_counter()
                if current_time - self._last_exit_blocked_log_time >= 5.0:
                    xlog.warning("[FSMStateLAYUP] 当前机器人未执行完成 layup 动作，禁止退出 layup")
                    self._last_exit_blocked_log_time = current_time
                result['allow_transition'] = False
        return result