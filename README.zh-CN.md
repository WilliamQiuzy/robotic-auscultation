# 听诊机器人

[**打开交互演示**](https://williamqiuzy.github.io/robotic-auscultation/) · [中文指令实测 · 40 秒](https://williamqiuzy.github.io/robotic-auscultation/assets/agent/local-run-zh.mp4) · [接入 GPT-6.3](docs/ASTRA.md) · [历史仿真结果](https://williamqiuzy.github.io/robotic-auscultation/history.html#rebuilt-comparison) · [English](README.md)

**GPT-6.3 Astra 根据画面控制 OpenArm 仿真录像的回放。** 选择「近景复核」可以看到模型调取工具特写，选择「中途取消」可以看到它在接触前停止。

[![GPT-6.3 根据 Isaac Sim 录像中的画面请求近景复核](docs/assets/agent/replay.webp)](https://williamqiuzy.github.io/robotic-auscultation/)

## 给智能体下达指令

使用 Python 3.10 或更高版本和已登录的 Codex CLI，确认账号能使用 GPT-6.3 Astra，然后在仓库根目录运行

```sh
python3 -m demo.agent
```

打开终端显示的本地网址，点击「运行 GPT-6.3」，试试输入「先接近 R3，让我看工具的放大画面，看完就停止，不要播放接触」。每次最多调用模型 4 次。在线版直接回放保存的决策，无需登录。

| 场景 | GPT-6.3 实际选择的回放步骤 |
|---|---|
| [完整流程](docs/data/agent-cycle.json) | 接近 → 接触与释放 → 返回 |
| [近景复核](docs/data/agent-inspect.json) | 接近 → 调取特写 → 接触与释放 → 返回 |
| [中途取消](docs/data/agent-cancel.json) | 接近 → 停止 |

三组共 9 次看图决策，使用同一段已有 Isaac Sim 录像。原动作由 GPT-6 Astra 和本地解析控制器完成。[原生仿真接口](docs/astra_native_supervisor_v1.md)也已切换到 GPT-6.3 做高层技能选择，运动和力控仍由本地控制器负责。本次没有新增 Isaac Sim 成功率、真机或临床验证结果。

## 项目与历史实验

[训练方法](docs/TRAINING.md) · [评测协议](docs/BENCHMARK.md) · [Astra 接入](docs/ASTRA.md) · [source28 代码与 CPU 检查](docs/SOURCE28_REPRODUCTION.md) · [ACT 修复实验记录](docs/drafts/act-recovery-20261106.html)

我们希望让 OpenArm 在 Isaac Sim 中学会对坐姿人体背部的十个听诊点，完成接近、贴合、保持、卸力、撤离和返回。这个 GitHub 项目公开仿真与控制代码、训练入口、实验视频和可检查的量化结果。

## 同场景仿真比较已闭合 · 2026年11月6日

**解析专家8/8 · state-only ACT0/8 · Astra +解析专家8/8。** 原始24个原生资格全部闭合；三个系统使用相同的 **2个留出身份 ×2个已见坐姿 ×R3/L3**，各8个独立 home-start 回合。ACT6例触发原姿态包络门，2例触发原 mesh-clearance 门，8例均实际调用选定模型。Astra实际完成24次 `gpt-6-astra`/Codex CLI 决策、24次接纳及本地技能执行，无 fallback。**Astra与解析专家同为8/8，不能证明它改善了运动控制或因果使用了传感器。** 这是完整辅助系统的比较，不是学习运动模型排行榜，也不是连续十点流程验证。

新ACT完成 **20,000次更新**，选中 **第4,500步**。导出数据含 **14个TRAIN专家回合 /4个选模VAL专家回合**，来自4个TRAIN身份 /1个选模身份；20个计划槽保留2个几何不可用槽。TRAIN/选模VAL的 H20目标误差为 **5.664018/26.522571mrad**，不等于实测跟踪或接触成功。ACT输入 q7+给定目标相对位置3+rotation6D+confidence1，H2共34维，没有RGB-D/Hall模型输入。Astra在三个固定边界做继续/中止决策，GivenContactExpert负责局部运动与接触；各系统使用给定3D目标，并非学习出的视觉定位。

Astra服务端Codex CLI墙钟为 **6.032–11.578秒/调用（均值8.577）**；客户端观测/推理墙钟为 **6.364–12.017秒（均值8.968）**。纯HTTP延迟和价格未知/null。记录的 token 用量为输入656,352、另列缓存输入29,568、输出2,645、推理输出16。替换仿真硬件为NVIDIA A40，ACT推理使用CPU；单独标注的运行后硬件观测记录46,068MiB及驱动595.91.07。并行资源3/3/1不是受控速度比较；录像按仿真时间播放，省略推理等待。

[三系统同场景实际录像、训练曲线与有范围的诊断](docs/drafts/rebuild-20261105.html) · [最终闭合比较JSON](docs/evidence/rebuilt-matched-20261106-v3.json) · [报告契约](benchmarks/MATCHED_QUALIFIED_RESULTS_V2.md) · [硬件与真实世界差距](docs/real_world_gap_20261105.md)。物理结论来自原始资格检查；未报告的极值保留null。原始数组、权重和许可资产不在发布包内，实际原生复现需要另行准备环境并重新做本地资格。不代表临床、声学、衣物、动态患者或广泛人群泛化。以下历史发布保留原批次、数字和媒体。

## 历史发布 · 2026年11月5日（10月28–29日证据）

**专家接触技能已有物理资格，学习模型仍在开发**。项目演示页可切换中文；专家与 ACT 视频分别标注，不把专家录像当作模型成功。

| 已公开实验 | 结果 | 范围 |
|---|---|---|
| 解析专家实际 Isaac 资格 | **8/8** | 固定八个诊断回合，完成接触、至少 3 秒保持、卸力与回 home |
| 官方 ACT 实际训练 | 两轮各 **5,000 步** | 7 个 TRAIN 身份、1 个选模 VAL 身份 |
| 选定 ACT 权重实际 Isaac 闭环 | **0/2** | 训练、验证场景各一例；均在接触前被姿态门停止 |
| 独立留出人体 benchmark | 尚无已公开结果 | 不能据此宣称已证明泛化 |
| Astra + 本地技能 | 已提供接口原型 | 尚无实时 API 或 Isaac 执行成绩 |

这些是不同的诊断批次，不能作为同协议排行榜。实际结果与视频来自 2026 年 10 月 28–29 日；本次发布于 11 月 5 日。任务定义有十个听诊点，本页的小规模实验尚未验证学习模型完成全部十点。

## 如何训练

1. 在批准的工具几何、相机与人体场景上，用解析专家采集实际物理回合。
2. 只把通过接触、保持、卸力与返回资格的专家回合用于正样本；失败保留在完整尝试分母中。
3. 筛选阶段、动作来源和历史一致的训练窗口，先按人体身份分开 TRAIN / VAL，再只用 TRAIN 拟合归一化。
4. 训练官方 LeRobot ACT：两帧 state17，输出 H20，执行 E10 后更新观测。接触与力控由本地解析控制器负责。
5. 把真实选定权重放回 Isaac，按实际接触和完整动作评估；离线误差和进程正常退出不代表任务成功。

[`demo/train_act.py`](demo/train_act.py) 提供独立的数值参考训练入口。训练还需自行准备合格的 NPZ 数组、LeRobot/PyTorch 环境与有许可证要求的人体资产。当前公开包不包含原始训练数据、权重和完整历史仿真环境，不能直接一条命令复现原实验。具体数组格式和限制见[训练说明](docs/TRAINING.md)。

当前 ACT 输入是状态和目标几何，并未直接使用 RGB、深度图或 Hall。Hall 用于本地接触控制；声学未参与仿真训练。传感器被记录，不等于策略已有效利用它。

## 查看结果和接口

```sh
pip install numpy
python -m demo.benchmark --verify-assets --output /tmp/ausc-results.json
python -m unittest discover -s demo_tests -v
python -m demo.astra_policy \
  --observation examples/astra_observation.json \
  --output /tmp/astra-request.json
```

最后一条命令默认只构建请求，不调用模型，也不会执行动作。使用上方的 `python3 -m demo.agent` 可实际调用 GPT-6.3 控制回放。原生 Isaac Sim 运行另需场景、资产和仿真环境。

公开视频均为实际仿真录像，不含真实患者视频。模型和人体数据的许可证要求仍由各自所有者规定；服务器地址、API 密钥和内部原始资料不在公开仓库中。
