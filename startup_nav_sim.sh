#!/usr/bin/env bash

set -euo pipefail

TARGET_DOMAIN_ID=11
ROS_SETUP="/opt/ros/humble/setup.bash"
CODING_DIR="$HOME/MIG"
NAV_WS="${CODING_DIR}/ros2ws"
SIM_DIR="${CODING_DIR}/xsim_mujoco-main"
CTRL_DIR="${CODING_DIR}/xmigcs"

# xlog 预编译包在非交互 tmux 里不会从 ~/.bashrc 读到（常见 [ -z "$PS1" ] && return），需与 install.sh 一致手动 export。
XLOG_ROOT="${XLOG_PREFIX:-$HOME/xlogs_depends/xlog_v1.0.1}"
XLOG_PY_SITE=""
if [[ -d "${XLOG_ROOT}/lib" ]]; then
  for d in "${XLOG_ROOT}/lib"/python3.*/site-packages; do
    if [[ -d "$d" ]]; then
      XLOG_PY_SITE="$d"
      break
    fi
  done
fi

SESSION_NAME="rl_sim"
WINDOW_NAME="rl_run"
TARGET_WINDOW="${SESSION_NAME}:${WINDOW_NAME}"

# ~/.mujoco 下放的是官方二进制（如 mujoco210/bin 里的 .so），给动态链接器用；与 pip 的 Python 包不同。
MUJOCO_LIBBIN=""
if [[ -d "${HOME}/.mujoco" ]]; then
  for d in "${HOME}/.mujoco"/*/bin; do
    if [[ -d "$d" ]]; then
      MUJOCO_LIBBIN="$d"
      break
    fi
  done
fi


if ! command -v tmux >/dev/null 2>&1; then
  echo "错误: 系统未安装 tmux。"
  exit 1
fi


tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true

echo "正在启动项目 (ROS_DOMAIN_ID=${TARGET_DOMAIN_ID})..."

if [[ -z "${XLOG_PY_SITE}" ]]; then
  echo "警告: 未找到 xlog 的 Python 包（${XLOG_ROOT}）。若窗格 2 报 No module named 'xlog'，请运行 xmigcs/install.sh 或设置 XLOG_PREFIX。"
fi


# Pane 1: MuJoCo Simulator
tmux new-session -d -s "${SESSION_NAME}" -n "${WINDOW_NAME}" bash -lc "
    source ~/.bashrc
    source ${ROS_SETUP}
    source ${NAV_WS}/install/setup.bash
    if [[ -n \"${MUJOCO_LIBBIN}\" ]]; then
      export LD_LIBRARY_PATH=\"${MUJOCO_LIBBIN}:\${LD_LIBRARY_PATH:-}\"
    fi
    cd ${SIM_DIR} || exit 1
    python3 scripts/simulator_view_asyn.py -m dex_evt_hand
    exec bash
"

# Pane 2: RL Control Node（必须先 cd 到 xmigcs，再 source .venv，否则 .venv 路径不对）
tmux split-window -t "${TARGET_WINDOW}" -h bash -lc "
  source ~/.bashrc
  source ${ROS_SETUP}
  source ${NAV_WS}/install/setup.bash
  if [[ -n \"${XLOG_PY_SITE}\" ]]; then
    export XLOG_PREFIX=\"${XLOG_ROOT}\"
    export CMAKE_PREFIX_PATH=\"\${XLOG_PREFIX}:\${CMAKE_PREFIX_PATH:-}\"
    export LD_LIBRARY_PATH=\"\${XLOG_PREFIX}/lib:\${LD_LIBRARY_PATH:-}\"
    export PYTHONPATH=\"${XLOG_PY_SITE}\${PYTHONPATH:+:\${PYTHONPATH}}\"
  fi
  cd ${CTRL_DIR} || exit 1
  source .venv/bin/activate
  sleep 3
  xmigcs_sim
  exec bash
"

# Pane 3: Start Signal
tmux split-window -t "${TARGET_WINDOW}.1" -v bash -lc "
  [ -f /tmp/rl_start_signal ] && rm /tmp/rl_start_signal
  sleep 5
  touch /tmp/rl_start_signal
  echo '[Signal] RL start signal sent.'
  exec bash
"

tmux select-layout -t "${TARGET_WINDOW}" tiled
tmux attach-session -t "${SESSION_NAME}"
