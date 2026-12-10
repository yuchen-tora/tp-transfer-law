# tp-transfer-law：基于双宽度锚点与解析通信剥离的跨 TP 推理延迟迁移模型

本仓库实现并验证了一套轻量、零重型依赖的大模型推理单步延迟跨张量并行（Tensor Parallelism, TP）迁移方法——**双宽度 Anchor + 解析通信剥离迁移模型**（`DualAnchorTransferModel`）。只需在两个较小 TP 宽度（如 TP2、TP4）上做一次纯净单波次实测，配合一次机器级 All-Reduce 微基准标定，即可准确外推目标大卡数（如 TP8）的 Decode 步长、Prefill 耗时与长上下文延迟，并直接导出为 InferaSim `--load-benchmark` 标准格式接入离散事件仿真器（DES）。

完整原理推导、物理机制分析、全量消融与边界讨论（可直接作为技术报告或毕业论文章节底稿）见 [docs/method.md](docs/method.md)。

---

## 核心思路

将任意 TP 宽度 $w$ 下的单步耗时拆解为四个物理项：

$$T(w) = T_{\text{comm}}(w) + T_{\text{kv}}(w) + f + \frac{W}{w}$$

**为什么可以这样拆分？**（完整推导与 HIP trace 实证见 [docs/method.md](docs/method.md) 第 3.1 节）：
- **通信与计算近似串行可加，但通信不服从 $1/w$**：每层 `o_proj` 和 `down_proj` 后的 All-Reduce 位于硬数据依赖关键路径上，且在 TP1 → TP2 存在 0 到非 0 跳变、多卡区间带宽不按 2 倍增长，因此必须先用机器级微基准剥离。
- **剥离通信后，本地算子按 Roofline 自然分为三类**：均分到各卡的 GEMM 权重读取/算力（严格按 $1/w$ 缩减）、可显式解析的 KV 读取项（覆盖 $w > H_{\text{kv}}$ 复制拐点与长上下文斜率下界），以及与卡数无关的固定底座 $f$（轻量复制算子、Graph 回放与内核启动开销）。
- **逐 batch / 逐 length 独立反解**：把不同 batch 间的底层算子切换（如 `wvSplitK → Tensile`）吸收到局部 $(f(b), W(b))$ 中，避免整条曲线硬套同一组常数。

```mermaid
flowchart LR
    A["两个小宽度实测锚点\n(w1 < w2，例如 TP2 / TP4)"] --> B["剥离解析通信与 KV\nT_core(w) = T(w) - T_comm(w) - T_kv(w)"]
    C["机器级 All-Reduce 微基准\n(<=8 MiB Custom AR, >8 MiB RCCL)\n+ 理论 HBM KV 项"] --> B
    B --> D["逐 batch / 逐 length 拆解\nT_core(w) = f + W / w\n附非负护栏 f >= 0, W >= 0"]
    D --> E["加回目标宽度 w' 通信与 KV\n+ Prefill CPU 下发底座护栏"]
    C --> E
    E --> F["目标 TP 单步预测表\n& InferaSim Anchor JSON"]
```

---

## 核心实证亮点（8× AMD Instinct MI355）

以下均为**严格盲测**结果（目标 TP 实测数据从未进入任何拟合或通信标定）：

| 验证场景 | 迁移方向 | 指标 | 原论文基线（Eq. 1 / 附录 B.1 / 二次律） | **本方法（通信剥离双锚点）** |
|---|---|---|---|---|
| Qwen3-32B (vLLM) | TP1+TP2 → TP4 | Decode 中位 / 最大 | 16.71% / 41.34%（附录 B.1: 34.10%） | **1.31%–1.59%** / 5.48%–5.61% |
| Qwen3-32B (vLLM) | TP2+TP4 → TP8 | Decode 中位 / 最大 | 2.61% / 21.98%（附录 B.1: 12.27%） | **1.94%–2.50%** / 6.98%–7.24% |
| Qwen3-32B (vLLM) | TP2+TP4 → TP8 | Prefill 中位 / 最大 | 14.39% / 36.40% | **4.22%** / 10.92% |
| Qwen3-32B (SGLang) | TP2+TP4 → TP8 | Decode 中位（b ≥ 5） | 17.91%（附录 B.1: 18.30%） | **2.93%–3.23%**（b ≥ 5: **1.54%**) |
| Qwen3-32B (SGLang) | TP2+TP4 → TP8 | Prefill 中位 | 16.63% | **3.65%** |
| DeepSeek-V4.1-Flash MoE | TP2+TP4 → TP8 | Decode b = 64 / Prefill 中位 | −11.17% / 4.87% | **−6.08%** / **3.84%** |
| 长上下文外推（32k） | 同 TP (4k, 8k) → 32k | Decode 中位（全套件） | 12%–13%（短锚点最大 40%） | **1.06%–1.99%** |
| 端到端 DES (Qwen3-32B) | TP1+TP2 → TP4/TP8 | 8 卡 SLO 最优 TP 误选率 | 15.7%（附录 B.1: 26.4%） | **3.3%**（TP2+4 锚点仅 **1.7%**） |
| 连续 Prefill 与打包（3 套配置） | TP2+TP4 → TP8 | 2048 拐点 / 留出 768–24K / 打包 | +60.5% 尖峰（旧版） | 尖峰消除（**2.31%–5.58%** 中位），留出与打包 < 6% |
| Chunked Prefill 混合步（180 点） | TP2+TP4 → TP8 | 混合单步中位 / 真实开放回放 TTFT | 19.7%–23.6% / 47.5% | **5.2%** 混合单步 / **4.1%** 开放回放（异步边界） |
| DeepSeek-V4.1-Flash 跨拓扑（TP×DP=8） | 2 小锚点 → 4 种 8 卡拓扑 | 22 工况 TPOT / 吞吐 / 44 组排名翻转 | 25.3% / 13.5% / 20/44（45.5%） | **4.82%** / **3.94%** / **2/44（4.55%）** |

*(注：两个数字区间分别对应本机实测 `aiter-ar` 带宽口径 `local_aiter` 与论文 Table 19 常数口径 `table19`。)*

### 关键实证图表

**1. Dense 模型 Decode 离线消融（Qwen3-32B, vLLM）：** 通信剥离将 TP1+TP2 → TP4/TP8 的通信跳变误差从 7.9% / 11.9% 压低至 1.6% / 3.0%，并在盲测 TP2+TP4 → TP8 上全面压平小 batch 误差。

![Decode Transfer Ablation](docs/figures/fig1_stage1_decode_ablation.png)

**2. 跨引擎与跨架构盲测泛化（TP2+TP4 → TP8）：** 换到 SGLang 后 Eq. 1 与附录 B.1 失效（18% 误差），本方法保持 2.9%–3.2%；在 DeepSeek-V4.1-Flash 稀疏 MoE 上也清晰刻画出小 batch 启动底座与大 batch 优势。

![Cross-Engine and Cross-Architecture Generalization](docs/figures/fig4_stage2_generalization.png)

**3. 端到端 DES 与 8 卡 SLO 选型对照：** 将预测单步表零修改注入 InferaSim DES 后，Qwen3-32B 端到端误差压低至 1%–5%，8 卡 SLO 最优 TP 误选率从 15.7% / 26.4% 降至 3.3%（TP2+4 锚点仅 1.7%）。

![End-to-End DES Verification](docs/figures/fig5_stage3_e2e_des.png)

---

## 目录结构

```text
tp-transfer-law/
├── pyproject.toml                   # 轻量 Python 包定义（仅依赖 NumPy）
├── README.md                        # 本页：快速上手与仓库导览
├── docs/
│   ├── method.md                    # 完整方法文档（物理机理、全量实验与适用边界）
│   └── figures/                     # 5 张实证分析图表（fig1–fig5）
├── profiles/
│   ├── comm_mi355.json              # MI355 2/4/8 卡全原语微基准（AR/AG/RS/A2A，Graph & Eager，8 KiB–64 MiB）
│   └── models.json                  # Qwen3-32B 与 DeepSeek-V4.1-Flash 架构与 MoE/EP 元数据
├── src/tp_transfer_law/
│   ├── schema.py                    # ModelSpec、Topology、实测数据 Schema 与双锚点一致性校验
│   ├── comm.py                      # 全原语解析通信模型（AR / AG+RS / A2A，Graph & Eager）与 KV 模型
│   ├── model.py                     # DualAnchorTransferModel（Prefill 竞争、混合步与 TP×DP 跨拓扑迁移）
│   ├── baselines.py                 # 对比基线（Eq. 1、附录 B.1、朴素 1/w、Prefill 二次律）
│   └── inferasim_bridge.py          # 导出 InferaSim Anchor JSON 与零修改混合步/DP DES 桥接
├── collectors/
│   ├── common.py                    # 公共 Slurm GPU 校验、显存清零与单波次重叠窗口计时
│   ├── bench_collectives.py         # 2/4/8 卡全原语微基准（AR/AG/RS/A2A，Graph & Eager）与画像合并
│   ├── run_bench_collectives.sh     # 通信微基准 Slurm 启动模板（新机型一键标定）
│   ├── sweep.py                     # 统一采集脚本（支持 --image / --model-dir 覆盖）
│   └── run_slurm.sh                 # Slurm 串行采集入口
├── eval/
│   └── evaluate.py                  # 参数化 0 GPU 离线盲测评分与 Anchor 导出 CLI
└── tests/
    └── test_transfer_law.py         # 纯 CPU 单元测试（17 项核心性质、混合步与跨拓扑回归）
```

---

## 快速开始（0 GPU）

### 1. 运行单元测试

```bash
pytest -v
```

### 2. 用已有 MI355 实测数据一键复现全部盲测结果

```bash
PYTHONPATH=src python3 eval/evaluate.py \
  --reproduce-mi355 \
  --bw-source local_aiter \
  --phase1-dir /home/yuchen/simulator/20261207/transfer-law-mechanism/results \
  --stage2-dir /home/yuchen/simulator/20261208/dual-anchor-transfer-law/results
```

如需对照论文 Table 19 通信常数口径，将 `--bw-source` 改为 `table19` 即可。

### 3. 对单组双锚点做盲测并导出 InferaSim Anchor JSON

```bash
PYTHONPATH=src python3 eval/evaluate.py \
  --model-key qwen3_32b_vllm \
  --anchor1 /path/to/tp2/measurements.json \
  --anchor2 /path/to/tp4/measurements.json \
  --target  /path/to/tp8/measurements.json \
  --export-anchor ./out/predicted_tp8_anchor.json
```

### 4. 在新模型或新引擎上采集双锚点（需 GPU 与 Slurm）

```bash
# 仅需采集两个小宽度锚点（如 TP2 和 TP4）即可外推 TP8
sbatch --gres=gpu:2 collectors/run_slurm.sh sglang-qwen32b 2 ./out
sbatch --gres=gpu:4 collectors/run_slurm.sh sglang-qwen32b 4 ./out
```

### 5. 在新机型（如 MI325X）上标定通信并复测

```bash
# 1) 顺序采集 2 / 4 / 8 卡全原语通信微基准（几分钟完成）
IMAGE=<rocm-vllm-image> OUT_DIR=./comm_mi325 sbatch -p <partition> --gres=gpu:2 collectors/run_bench_collectives.sh 2
IMAGE=<rocm-vllm-image> OUT_DIR=./comm_mi325 sbatch -p <partition> --gres=gpu:4 collectors/run_bench_collectives.sh 4
IMAGE=<rocm-vllm-image> OUT_DIR=./comm_mi325 sbatch -p <partition> --gres=gpu:8 collectors/run_bench_collectives.sh 8

# 2) 纯 CPU 合并为硬件通信画像（MI325X HBM 峰值 6000 GB/s）
python3 collectors/bench_collectives.py --merge-profile \
  --in-dir ./comm_mi325 --hardware mi325x --hbm-peak-gbps 6000 \
  --out profiles/comm_mi325.json

# 3) 采集 TP2 / TP4 小锚点与 TP8 留出集（可传入 --image / --model-dir 覆盖），做零改代码盲测
PYTHONPATH=src python3 eval/evaluate.py \
  --comm-profile profiles/comm_mi325.json \
  --model-key qwen3_32b_vllm \
  --anchor1 ./out/vllm-qwen32b-tp2/measurements.json \
  --anchor2 ./out/vllm-qwen32b-tp4/measurements.json \
  --target  ./out/vllm-qwen32b-tp8/measurements.json
```

---

## 延伸阅读

- [docs/method.md](docs/method.md)：完整的方法推导、原迁移律失效归因、跨引擎/跨架构实验分析、与 Origami / EP 负载不均衡模块的职责分工，以及新集群落地规范。
