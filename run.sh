#!/usr/bin/env bash
# 使用 tmux 在后台启动 ViT-H 训练，日志同时写入文件。
# 用法: bash run.sh [session_name]
#   session_name: tmux 会话名称（默认: vit_train）
#
# 常用 tmux 命令:
#   查看训练进度   : tmux attach -t vit_train
#   暂时离开会话   : Ctrl+B, 然后按 D
#   杀死会话       : tmux kill-session -t vit_train

SESSION="${1:-vit_train}"      # tmux 会话名，默认 vit_train
LOG_DIR="outputs/logs"
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

# 确保输出目录存在
mkdir -p "${LOG_DIR}"

# 如果同名会话已存在则提示并退出，避免误操作
if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "[INFO] tmux 会话 '${SESSION}' 已存在。"
    echo "       使用 'tmux attach -t ${SESSION}' 查看训练进度。"
    exit 0
fi

# 创建新的 detached tmux 会话并启动训练
# tee 将 stdout/stderr 同时输出到终端（在 attach 时可见）和日志文件
tmux new-session -d -s "${SESSION}" \
    "python train.py 2>&1 | tee ${LOG_FILE}; echo '训练结束，按任意键关闭...'; read"

echo "======================================================"
echo " ViT-H 训练已在 tmux 会话 '${SESSION}' 中启动"
echo "------------------------------------------------------"
echo " 实时查看训练 : tmux attach -t ${SESSION}"
echo " 离开不中断   : 在 tmux 内按 Ctrl+B, 再按 D"
echo " 日志文件     : ${LOG_FILE}"
echo " 杀死会话     : tmux kill-session -t ${SESSION}"
echo "======================================================"
