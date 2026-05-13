from typing import Optional

from xmigcs.common.robot_data import RobotData
from xmigcs.policy.niukua.fsm_niukua import FSMStateNIUKUA
import os
import numpy as np


class FSMStateLIEDOWN(FSMStateNIUKUA):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    default_config_path = os.path.join(current_dir, "config", "liedown.yaml")
    right_wrist_pitch_motor_index = 27
    right_wrist_interp_frames = 100
    right_wrist_start_offset = -1.5
    right_wrist_return_start_frame = 700
    
    def __init__(self, robot_data: RobotData, config_path: Optional[str] = None):
        super().__init__(
            robot_data,
            config_path=config_path or self.default_config_path,
            variant_name="liedown",
        )
        self._right_wrist_base_pos: Optional[float] = None
        self._right_wrist_final_start_pos: Optional[float] = None

    def on_enter(self):
        self._right_wrist_base_pos = None
        self._right_wrist_final_start_pos = None
        super().on_enter()

    def inner_run(self):
        motion_frame = self.counter_step
        right_wrist_qd_index = self._right_wrist_qd_index()
        right_wrist_current_pos = float(self.robot_data_.q_d_[right_wrist_qd_index])

        super().inner_run()

        self._apply_right_wrist_liedown_interp(motion_frame, right_wrist_current_pos)

    def on_exit(self):
        self._right_wrist_base_pos = None
        self._right_wrist_final_start_pos = None
        super().on_exit()

    def _apply_right_wrist_liedown_interp(self, motion_frame: int, right_wrist_current_pos: float):
        if motion_frame < 0:
            return
        right_wrist_qd_index = self._right_wrist_qd_index()
        if self._right_wrist_base_pos is None:
            self._right_wrist_base_pos = right_wrist_current_pos

        if motion_frame >= self.right_wrist_return_start_frame:
            if self._right_wrist_final_start_pos is None:
                self._right_wrist_final_start_pos = right_wrist_current_pos

            return_frame = motion_frame - self.right_wrist_return_start_frame
            alpha = self._interp_alpha(return_frame)
            right_wrist_target = (1.0 - alpha) * self._right_wrist_final_start_pos
        else:
            self._right_wrist_final_start_pos = None
            alpha = self._interp_alpha(motion_frame)
            right_wrist_target = (
                self._right_wrist_base_pos
                + self.right_wrist_start_offset * alpha
            )

        self.robot_data_.q_d_[right_wrist_qd_index] = right_wrist_target
        self.robot_data_.q_dot_d_[right_wrist_qd_index] = 0.0
        self.robot_data_.tau_d_[right_wrist_qd_index] = 0.0

    def _interp_alpha(self, frame: int) -> float:
        if self.right_wrist_interp_frames <= 1:
            return 1.0
        return float(np.clip(frame / (self.right_wrist_interp_frames - 1), 0.0, 1.0))

    def _right_wrist_qd_index(self) -> int:
        floating_base_dof = self.robot_data_.q_d_.shape[0] - self.robot_data_.motor_num
        return floating_base_dof + self.right_wrist_pitch_motor_index
