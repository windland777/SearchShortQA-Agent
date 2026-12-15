# SearchShortQA-Agent · 多轮搜索问答与强化学习

当检索证据不足时，怎样让模型选择弃答？这个项目在 Qwen3-1.7B 上对比搜索次数奖励与弃答奖励，并用 vLLM、MCP 和 Web 界面把训练出的策略接入多轮搜索。

![搜索问答系统架构](figures/fig1_architecture.png)

## 离线验证

在仓库根目录使用 Python 3.10 或更高版本。验证脚本使用合成的工具调用记录检查标签解析与奖励顺序，再按测试集汇总表重新计算已作答准确率。无需 GPU、搜索服务或 API 密钥。

```bash
python verify.py
```

## 实验结果

1,012 道测试题采用贪心解码。已作答准确率的分母剔除弃答题，总体准确率的分母为全部测试题。

| 训练方案 | 总体准确率 | 已作答准确率 | 弃答率 | 自信答错率 |
| --- | ---: | ---: | ---: | ---: |
| SFT | 53.6% | 63.3% | 15.4% | 29.7% |
| GRPO 加搜索次数奖励 | 48.2% | 49.7% | 3.1% | 48.0% |
| GRPO 校准奖励 | 52.2% | **69.3%** | 24.7% | **22.8%** |

![回答、弃答与错误的分布](figures/fig4_test_outcomes.png)

- **重复搜索**　在一组回答都正确时，检索次数会主导组内奖励差异。分别去掉搜索次数奖励、关闭组内标准差归一化后，重复搜索现象均减弱。[消融曲线](figures/fig3_search_mechanism.png)
- **弃答校准**　对格式错误、答错、弃答、答对分别给 0、0.3、0.4、1 分。校准后已作答准确率提高 6.0 个百分点，弃答率也增加了 9.3 个百分点。总体准确率未显著改善。[完整统计](metrics/test_full.csv) · [配对检验](metrics/bootstrap_vs_sft.csv)

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [training/](training/) | SFT 数据处理、LoRA GRPO、[奖励函数](training/search_reward_v2.py)与离线评测 |
| [agent/](agent/) | 标签协议、函数调用、澄清逻辑、调用预算和执行轨迹 |
| [mcp_server/](mcp_server/) | 网页检索、正文抓取、SQLite 缓存、并发控制与故障注入 |
| [eval/](eval/) · [app/](app/) | 批量评测、引用检查和 Web 轨迹回放 |

## Agent 测试与本地运行

应用环境使用 Python 3.12。完整的离线测试使用模拟模型和工具，其中标签协议测试需要在 ~/models/Qwen3-1.7B-ssqa-sft 准备本地分词器文件。

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
```

先按 [模型配置](configs/agents.yaml) 和 [推理脚本](serve/serve_vllm.sh) 配置本地模型目录、分词器与 LoRA 路径。分别在三个终端启动模型服务、MCP 和客户端。实际检索会访问网络，使用外部模型时可能产生费用。

```bash
bash serve/serve_vllm.sh ssqa
python -m mcp_server.server
python -m agent.run --agent ssqa-calib "Which city hosted the 2012 Summer Olympics?"
```

Web 界面可通过 `uvicorn app.server:app --host 127.0.0.1 --port 7860` 启动，建议只在本机运行。

## 训练说明

实验使用 PyTorch 2.7.1、vLLM 0.10.0、Transformers 4.57.1 和含多轮搜索工具的 verl 0.6.0 环境。应用与训练分开安装。训练依赖自定义 CustomSearchTool、匹配的 [verl 补丁](patches/)、训练数据与 SFT 权重。准备好后可从 training/ 启动校准实验。

```bash
cd training
EXP=calib MODEL="$HOME/models/Qwen3-1.7B-ssqa-sft" STEPS=50 \
  REWARD=search_reward_v2.py bash run_rl.sh +custom_reward_function.reward_kwargs.variant=calib
```

仓库不含原始问答集、逐题搜索缓存、模型权重或密钥。标签解析、搜索计分和评审模板位于训练与评测模块。比较不同策略时需固定搜索环境、提示词与评分器。未配置评审服务时可使用 JUDGE_MODE=rule 调试。
