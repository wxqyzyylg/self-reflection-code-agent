# Self-Reflection Code Agent (HumanEval & HumanEval+)

课程设计研究项目：**基于执行反馈与自反思机制的轻量级大语言模型代码生成研究**。

## 1. 研究背景与动机
在集成电路设计与 EDA 工具链日常研发以及通用软件开发中，Python 脚本广泛应用于仿真网表预处理、时序报告解析、回归日志统计与测试向量校验等高频交互任务。借助云端托管的轻量级大语言模型能够在低延迟与低成本条件下提供即时编码辅助，但单次零样本生成常出现边界遗漏、类型错配或输出截断。

本研究在统一候选组装规则（保留题面顶层前置辅助函数）的公开函数级基准 `HumanEval`（164 题）与扩展测试集 `HumanEval+`（v0.1.10，164 题）上，利用 WSL2 断网只读 Docker 容器严格隔离执行候选代码，系统评估两款云端轻量级模型（`nvidia/nemotron-3.5-bolt-e4b` 与 `poolside/laguna-xs-2.1`）在初始生成（`M0`）、无反馈自主修改（`M1`）、执行反馈直接修复（`M2`）与执行反馈结合显式反思（`M3`）下的推理期收益、选择性早停消融（`M1-S R1`）、相同最大额外调用次数约束对比（`M2 R2` vs `M3 R1`）以及扩展测试边界。

## 2. 主要实测结果摘要（统一候选组装口径，N = 164）

| 模型 | 方法轮次 | Orig (164) 通过 | 相对 M0 | EP Base / Plus | 修复 / 退化 | 共同失败子集 | 全量增量调用 | 全量增量 Token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nvidia/nemotron-3.5-bolt-e4b` | M0 R0 | 132 (80.5%) | 0.00 pp | 132 / 129 | 0 / 0 | 0/23 | 0 | 0 |
| `nvidia/nemotron-3.5-bolt-e4b` | M1 R2 | 138 (84.1%) | +3.66 pp | 138 / 134 | 10 / 4 | 8/23 | 219 | 166,534 |
| `nvidia/nemotron-3.5-bolt-e4b` | M1-S R1 (消融) | 139 (84.8%) | +4.27 pp | 139 / 136 | 7 / 0 | 7/23 | 23 | 26,001 |
| `nvidia/nemotron-3.5-bolt-e4b` | M2 R1 | 142 (86.6%) | +6.10 pp | 142 / 139 | 10 / 0 | 10/23 | 23 | 27,000 |
| `nvidia/nemotron-3.5-bolt-e4b` | **M2 R2** | **146 (89.0%)** | **+8.54 pp** | **146 / 142** | **14 / 0** | **14/23** | **36** | **43,074** |
| `nvidia/nemotron-3.5-bolt-e4b` | M3 R1 | 143 (87.2%) | +6.71 pp | 143 / 140 | 11 / 0 | 11/23 | 46 | 48,494 |
| `nvidia/nemotron-3.5-bolt-e4b` | M3 R2 | 145 (88.4%) | +7.93 pp | 145 / 142 | 13 / 0 | 13/23 | 70 | 74,142 |
| `poolside/laguna-xs-2.1` | M0 R0 | 147 (89.6%) | 0.00 pp | 147 / 142 | 0 / 0 | 0/8 | 0 | 0 |
| `poolside/laguna-xs-2.1` | M1 R2 | 145 (88.4%) | -1.22 pp | 145 / 141 | 3 / 5 | 1/8 | 208 | 127,206 |
| `poolside/laguna-xs-2.1` | M1-S R1 (消融) | 148 (90.2%) | +0.61 pp | 148 / 143 | 1 / 0 | 1/8 | 8 | 6,187 |
| `poolside/laguna-xs-2.1` | M2 R2 | 151 (92.1%) | +2.44 pp | 151 / 145 | 4 / 0 | 4/8 | 12 | 10,135 |
| `poolside/laguna-xs-2.1` | **M3 R1** | **152 (92.7%)** | **+3.05 pp** | **152 / 146** | **5 / 0** | **5/8** | **16** | **13,610** |
| `poolside/laguna-xs-2.1` | M3 R2 | 152 (92.7%) | +3.05 pp | 152 / 146 | 5 / 0 | 5/8 | 22 | 19,170 |

**关键统计检验与机制观察**：
- **配对 Bootstrap（B=10,000, seed=42）与双侧精确 McNemar 检验（未作多重校正）**：
  - `Nemotron` 上 `M2 R2 vs M0` 为 `+8.54 pp [+4.27, +13.41]`（`p=0.000122`），`M3 R2 vs M0` 为 `+7.93 pp [+4.27, +12.20]`（`p=0.000244`），`M2 R2 vs M1 R2` 配对独对 `10/2`（名义 `p=0.0386`）。
  - `Laguna` 上 `M3 R2 vs M0` 的 Bootstrap 95% 区间为 `[+0.61, +6.10] pp`，但精确 McNemar 检验给出 `p=0.0625`（`M2 R2` 为 `p=0.1250`），说明极少数单向翻转样本下推断对统计方法较为敏感。
- **选择性早停消融（`M1-S R1`）**：在不提供报错信息时，公开测试筛选与早停即可将两款模型的退化数清零（`4→0` 与 `6→0`）；注入具体报错反馈（`M2 R1`）在此基础上各多修复 3 题（两模型单独检验均为 `3/0` 独对、`p=0.25`，属描述性与探索性证据）。
- **相同最大额外调用次数对比（`M2 R2` vs `M3 R1`）**：`Nemotron` 为 `14/23 vs 11/23`（`p=0.375`），`Laguna` 为 `4/8 vs 5/8`（`p=1.000`），均未呈现统计显著优势。在低随机性解码（`temperature=0.0, seed=42`）下，`M2` 首轮未修通样本在第 2 轮输出相同代码哈希的比例在 `Nemotron` 为 `4/13`、在 `Laguna` 为 `3/4`（`HumanEval/93、132、145`）；`M3` 注入的反思文本改变了后续生成条件上下文，在 `Laguna HumanEval/93` 中缓解了重复生成停滞，并在 `HumanEval/130` 上取得了纠错收益。

核心图表：[架构图](results/figures/fig1_architecture.png) | [轮次对比](results/figures/fig2_pass_by_round.png) | [帕累托成本](results/figures/fig3_pareto_cost.png) | [状态转移与 HumanEval+](results/figures/fig4_transitions_and_plus.png)

## 3. 项目结构
- `configs/experiment.yaml`: 统一冻结超参数配置（`temperature=0.0, seed=42, max_rounds=2`）
- `src/`: 数据解析 (`dataset.py`)、代码抽取 (`code_extractor.py`)、API 客户端 (`llm_client.py`)、提示词 (`prompts.py`)、WSL2/Docker 隔离执行器 (`runner.py`) 与 Agent 状态机 (`agent.py`)
- `sandbox/`: 隔离容器 `Dockerfile`（`python:3.11-slim` + `evalplus==0.3.1` + 非特权用户 `sandbox`）与 5 项安全隔离自检 (`selftest.py`)
- `scripts/`: 数据校验 (`prepare_data.py`)、标准答案校验 (`verify_visible_examples.py`)、实验运行 (`run_experiments.py`)、离线评测 (`evaluate_offline.py`)、统计分析 (`analyze_results.py`) 与绘图 (`plot_figures.py`)
- `results/`: 运行轨迹 (`traces/main_v1/`)、隔离自检与校验清单 (`manifests/`)、离线评测 (`evaluation/`)、汇总 CSV (`summary_metrics.csv`)、案例审计 (`case_studies.json`) 与图表 (`figures/`)
- `report/`: 技术报告自动生成脚本 (`build_report.py`)
- `tests/`: 核心单元测试 (`test_core.py`) 与实验结果完整性/守恒/脱敏审计测试 (`test_results_integrity.py`)

## 4. 环境配置与复现流程
1. 安装主环境依赖并运行完整单元测试与结果完整性审计：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pytest tests/ -v
   ```
2. 复制 `.env.example` 为 `.env` 并填入 `NVIDIA_API_KEY=...`（`.env` 已在 `.gitignore` 中排除，切勿提交）。
3. 在 WSL2 Ubuntu-24.04 中构建受限沙箱镜像并完成 5 项隔离自检：
   ```powershell
   wsl.exe -d Ubuntu-24.04 -u root -- docker build -t code-agent-sandbox:v1 <repo_root_in_wsl>/sandbox
   .\.venv\Scripts\python.exe sandbox/selftest.py
   ```
4. 依次完成数据下载校验、公开示例校验、实验运行、离线评测与分析制图：
   ```powershell
   .\.venv\Scripts\python.exe scripts/prepare_data.py
   .\.venv\Scripts\python.exe scripts/verify_visible_examples.py
   .\.venv\Scripts\python.exe scripts/run_experiments.py --run-id main_v1 --methods M0 --resume
   .\.venv\Scripts\python.exe scripts/run_experiments.py --run-id main_v1 --methods M2 M3 --max-rounds 2 --runner docker_wsl --resume
   .\.venv\Scripts\python.exe scripts/run_experiments.py --run-id main_v1 --methods M1 --max-rounds 2 --runner none --resume
   .\.venv\Scripts\python.exe scripts/evaluate_offline.py --run-id main_v1
   .\.venv\Scripts\python.exe scripts/analyze_results.py
   .\.venv\Scripts\python.exe scripts/plot_figures.py
   .\.venv\Scripts\python.exe report/build_report.py
   ```

## 5. 数据、参考文献与 AI 工具声明
- Chen et al., *Evaluating Large Language Models Trained on Code (HumanEval)*, arXiv:2107.03374.
- Madaan et al., *Self-Refine: Iterative Refinement with Self-Feedback*, NeurIPS 2023.
- Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, NeurIPS 2023.
- Liu et al., *Is Your Code Generated by ChatGPT Really Correct? (EvalPlus / HumanEval+)*, NeurIPS 2023.
- Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet*, ICLR 2024.
- 推理模型：`nvidia/nemotron-3.5-bolt-e4b` 与 `poolside/laguna-xs-2.1`（经 NVIDIA NIM API 调用）。
- **AI 工具说明**：本项目的容器隔离封装、分析制图与报告排版脚本在 AI 编程助手协助下编写；全部实验日志（`results/traces/main_v1/`）、离线评测结果（`results/evaluation/`）及统计检验均由真实脚本运行取得并经人工复核与 `pytest` 校验。
