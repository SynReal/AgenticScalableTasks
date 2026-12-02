# 在自己的电脑上运行 Add Task

你只需要这个仓库、RoboCasa 官方资产和自己的模型 Key。页面、会话、任务库、仿真和录像都在本机运行，模型推理请求发往你配置的提供方。

1. 使用 Linux 或 Windows 的 WSL2 Ubuntu。请在 Linux 主目录下克隆，例如 `~/projects`。准备好 Git、Node.js 22.16 及以上（推荐 24）、uv 和 EGL 图形驱动。依赖安装命令见[英文指南](README.md#install-on-linux-or-windows-with-wsl2)。
2. 在 Linux 终端执行：

   ```bash
   git clone https://github.com/SynReal/AgenticScalableTasks.git
   cd AgenticScalableTasks
   npm ci
   bash scripts/setup_robocasa_collection.sh
   PY=.synreal/runtime/.venv-openpi/bin/python
   "$PY" -m robocasa.scripts.setup_macros
   "$PY" -m robocasa.scripts.download_kitchen_assets --type all
   npm run catalog
   install -m 600 .env.example .env
   ```
3. 打开 `.env`，填入自己的 `AGENT_API_KEY`、实际可用的 `AGENT_MODEL` 和对应的 `AGENT_API_BASE_URL`。生成模型可通过 `GENERATION_MODEL` 单独设置。示例使用与参考服务一致的模型：生成 gpt-6.2-sol，执行 gpt-6.2-astra。请根据自己的账号权限填写可用模型。提供方需要支持 Responses API、结构化输出和工具调用。
4. 运行 `npm start`，在浏览器打开 **http://127.0.0.1:8087**。关闭启动终端会停止服务。模型配置修改后需重启；任务数据保留。

第一次体验可以输入“创建两个打开冰箱的任务”。完成后先看草稿，点击「预览场景」查看机器人、物体及厨房，再选择「保存」「舍弃」或「保存并执行」。支持一批最多 100 个任务，执行队列在本机逐个运行；单项失败会单独显示。删除会话会一起删除未保存的草稿，已保存的任务及执行记录仍在任务库。

没有模型 Key 时，也可以输入 `/create PickPlaceCounterToSink layout=1 style=1 count=2` 检查资产、预览和保存流程。这个明确指定原生构造器的命令不调用模型。自然语言对话和执行需要 Key。

要用自己的 Key 验收完整链路，可以在安装目录执行 `AST_LIVE_GENERATE=1 AST_LIVE_EXECUTE=1 "$PY" tests/native_http_smoke.py`。测试通过聊天请求生成两个不同种子的任务，检查预览、保存和删除草稿，再执行其中一个，要求原生任务成功、有录像且物理回放通过。测试使用临时任务库，调用模型会产生费用。

**生成和执行是两次不同的验收。** 能看到厨房草稿，只说明场景生成成功。执行 Agent 会从保存的初始状态开始规划和尝试动作。执行卡显示耗时、请求数、步数及实际生成的视频。失败不会标记为成功。单机默认机器人是 PandaOmron；并非任意双机器人目标都有可执行的控制器。

默认数据在 `.data/`：会话和任务索引在 `workspace.sqlite`，每个任务包在 `packages/`，运行结果、轨迹和录像在 `runs/`。请为任务包和录像预留磁盘空间。仓库不提供私有密钥、生产任务数据或第三方资产；如需分发自行导出的资产或场景，请核对上游许可。
