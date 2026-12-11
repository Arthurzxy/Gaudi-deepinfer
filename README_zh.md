<div align="center">

# Gaudi-deepinfer

**面向 Intel Gaudi2 的高性能 DeepSeek-V4.1-Flash 推理引擎适配。**

[![Hardware](https://img.shields.io/badge/Hardware-Intel%20Gaudi2%20(HL--225)-0071C5)](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html)
![Stack](https://img.shields.io/badge/Gaudi%20Software-1.24.2-0071C5)
![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-4D6BFE)
![Parallelism](https://img.shields.io/badge/Parallelism-DP8%20%2B%20EP8-2563EB)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)
![Status](https://img.shields.io/badge/Status-Developer%20Preview-orange)

[English](README.md) | **简体中文** | [性能实测](#性能实测) | [快速开始](#快速开始)

</div>

Gaudi-deepinfer 将 [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 适配到 Intel Gaudi2 平台，针对 **DeepSeek-V4.1-Flash-1017** 开发 HPU 后端，结合上游推理引擎、Gaudi 专用低精度算子、分布式专家并行、长上下文 Prefill 和投机解码优化，实现完整模型推理。

项目以单节点 **8 × Gaudi2 HL-225（单卡 96 GiB HBM）** 为主要目标，在保留 DeepInfer 核心调度和模型执行框架的基础上提升大模型推理性能，并通过独立参考运行时和精确模式回归，为后续优化提供数值基准。

> **开发者预览版** — 下方所有结果均来自 8 卡 Gaudi2 节点的真机实测（2026-12-11）。

## 性能实测

<div align="center">

| 单请求 32K Prefill | 单请求 128K Prefill | C128 Decode（最佳热轮） |
| :---: | :---: | :---: |
| **3.290 s** | **13.621 s** | **1,500.65 tok/s** |
| 9,960 输入 tok/s | 9,623 输入 tok/s | 2,121.1 稳态 tok/s |

</div>

下列数据均在单节点 8 卡 Gaudi2、Gaudi Software 1.24.2、DeepInfer **Attention DP8 + MoE EP8（CP1）** 环境下实测，代码版本为 `9cc88f1`。表中不包含理论峰值或推算性能。

### Decode — DSpark 投机解码

| 并发数 | 草稿深度（`nextn`） | 单步 p50 (ms) | 单步 p90 (ms) | 窗口 tok/s | 稳态 tok/s | 单卡 HBM 峰值 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | **36.9** | 37.5 | 85.61 | 84.6 | 55.98 GiB |
| 8 | 5 | **54.4** | 54.9 | 396.56 | 498.5 | 59.15 GiB |
| 64 | 3 | **93.0** | 94.1 | 1,011.06 | 1,610.3 | 66.92 GiB |
| 128 | 3 | **122.7** | 124.3 | 1,476.63 | 2,076.0 | 69.21 GiB |

C128 第二个热轮达到 **1,500.65 窗口 tok/s**、**2,121.1 稳态 tok/s**，单步中位延迟为 122.5 ms，记录的 stall 数为 0。

**测试条件：** `distinct128` 提示词语料，每请求输入 128 token、最多生成 128 token，temperature 1.0，top-p 0.95，忽略 EOS，`DEEPINFER_HPU_EXACT=0`，开启原生回放。C1–C8 开启 ZOS，C64–C128 关闭 ZOS。吞吐量为整机聚合值；单步延迟指一次投机解码迭代的耗时，**不等于**每 token 延迟（TPOT）。窗口吞吐与稳态吞吐是不同统计口径，均非包含完整请求生命周期的吞吐。

### Prefill — 长上下文吞吐

| 测试场景 | 热轮墙钟时间 | 输入吞吐 | 单卡 HBM 峰值 |
| :--- | ---: | ---: | ---: |
| 16K × 8 请求 | **9.722 s** | **13,482 tok/s** | 76.86 GiB |
| 32K × 1 请求 | **3.290 s** | **9,960 tok/s** | 75.85 GiB |
| 128K × 1 请求 | **13.621 s** | **9,623 tok/s** | 90.06 GiB |

**测试条件：** realistic 文本，生成 1 token，热轮，YOCO compact 缓存处理，开启序列切分，使用原厂 `libhcl.so`，开启 eager pipeline，集合通信分块大小为 4,096。32K、128K 分别代表 32,768、131,072 个输入 token。表中是热轮墙钟时间，不是冷启动耗时或通用 HTTP 服务 TTFT。

32K 单请求 Prefill 相比上一版本快 **3.73×**（12.263 s → 3.290 s）；128K 单请求相较关闭序列切分的同场景快 **3.99×**（54.336 s → 13.621 s）。

完整测试条件、Run ID 及回归结果见：[性能报告](docs/results/wave6-summary-20261211.md) · [上一版本报告](docs/results/wave5-summary-20261211.md)。

## 核心特性

- **DeepInfer 原生框架适配：** HPU 平台、模型加载、调度器、KV Cache 管理及上游引擎均已在 8 卡 Gaudi2 上实现端到端运行。
- **Gaudi 专用 MoE：** 参考权重路径采用保持数值的 MXFP4→FP8 转换；快速路径采用 N256 紧凑专家布局、分组 GEMM、分块集合通信及共享专家计算与专家并行通信重叠。
- **长上下文 Prefill：** Gaudi 专用 MLA/Indexer、YOCO compact 缓存处理、ZigZag 序列切分及抗专家负载偏斜优化，支持已实测的 128K 场景。
- **低开销 Decode：** DSpark/DFlash 投机解码、计算通信联合图回放（`Ep8JointReplayPlan` / `Ep8ReplayChain`）、面向 SRAM 的算子及自适应零开销调度（ZOS）。
- **正确性优先：** 分离精确路径与高性能路径，提供算子级回归测试和引擎与参考运行时的 logits 对照，性能优化不改变精确模式的既定验收标准。
- **服务与工具链：** OpenAI 兼容 Chat API（流式和非流式）、离线冒烟测试、性能测试工具和逐 rank 集合通信诊断。

## 系统架构

```text
      OpenAI 兼容 Chat API / 离线推理 / 性能测试
                              │
                 DeepInfer 引擎与调度器
                              │
               DeepSeek-V4.1-Flash 模型执行
                              │
        ┌─────────────────────┴─────────────────────┐
        │              Gaudi HPU 后端               │
        │  MLA / Indexer / KV Cache / Engram / mHC  │
        │  FP8 / MXFP4 MoE / DSpark / DFlash        │
        └─────────────────────┬─────────────────────┘
                              │
        ┌─────────────────────┴─────────────────────┐
        │ 精确 / 参考路径      │ 高性能优化路径      │
        │ HPU eager + HCCL    │ TPC/MME + N256      │
        │ 数值回归            │ 原生计算通信图回放  │
        └─────────────────────┴─────────────────────┘
                              │
                  8 × Intel Gaudi2 (HL-225)
                    Attention DP8 · MoE EP8

  gaudi_runtime/ ── 用于引擎正确性验证的独立参考运行时
```

高性能 Prefill 测试使用原厂集合通信库，高性能 Decode 使用修改版原生运行时。本项目是基于 Gaudi Software/PyTorch 的 DeepInfer 适配，而非替代 SynapseAI 的裸金属运行时。

## 已验证配置

| 项目 | 已验证配置 / 状态 |
| :--- | :--- |
| 加速器 | 8 × Intel Gaudi2 HL-225，单卡 96 GiB HBM |
| 拓扑 | 单节点；Attention DP8、MoE EP8、CP1 |
| 模型 | `deepseek-ai/DeepSeek-V4.1-Flash-1017`（文本） |
| 软件 | Gaudi Software 1.24.2、Habana PyTorch 2.13 构建版、Python 3.12、Ubuntu 24.04 |
| 长上下文 | 已实测单请求 128K Prefill，不代表完成 128K 生产服务全量验证 |
| 投机解码 | DSpark/DFlash，已测试 `nextn=3` 和 `5` |
| API | OpenAI 兼容 Chat Completions；服务验证与性能测试分别进行 |

Gaudi3、多节点、其他模型系列及图像输入目前不属于已验证配置。

## 快速开始

### 1. 准备 Gaudi 环境

安装匹配版本的 Intel Gaudi 驱动、固件和 Habana PyTorch 环境。参考[环境版本锁定](docs/environment-lock.md)及[安装记录](docs/s0-install.md)。参考测试主机约有 503 GiB 主机内存及数 TB 本地存储；这是参考测试环境，并非已验证的最低配置。锁定的模型权重文件本身约占用 510 GB 磁盘空间。

```bash
git clone https://github.com/Arthurzxy/Gaudi-deepinfer.git
cd Gaudi-deepinfer

# 将 GAUDI_VENV 指向已安装的 Habana PyTorch 虚拟环境。
export GAUDI_VENV="$HOME/habanalabs-venv"
source tools/gaudi/env.sh
hl-smi
```

### 2. 编译 HPU 引擎

```bash
(cd DeepInfer && DEEPINFER_ACCELERATOR=hpu bash build.sh)
```

保留 Intel 提供的 PyTorch 和 Habana 插件版本；HPU 构建会跳过 CUDA/Ascend 专用 vendor 构建。向已有环境安装依赖前请检查兼容性。

### 3. 准备模型权重

模型权重需单独下载，本仓库不包含模型文件。测试所使用的模型 revision 固定在 [model-lock.json](docs/model-lock.json)。

```bash
export CHECKPOINT="$HOME/models/DeepSeek-V4.1-Flash-1017"

# 可选：使用仓库提供的锁版本下载与校验脚本。
DEST="$CHECKPOINT" bash tools/gaudi/download_model.sh
```

### 4. 运行精确模式离线冒烟测试

首先在原厂 Gaudi 环境下验证基本功能，不加载原生运行时覆盖层，不启用投机解码：

```bash
DEEPINFER_HPU_EXACT=1 PT_HPU_EAGER_PIPELINE_ENABLE=0 \
  PYTHONPATH="$PWD/DeepInfer${PYTHONPATH:+:$PYTHONPATH}" \
  python tools/gaudi/engine_smoke.py \
    --checkpoint "$CHECKPOINT" --dp 8 --ep 8 --max-tokens 16
```

该脚本直接验证 DeepInfer 引擎。完整的参考运行时对照请使用 [tools/gaudi/](tools/gaudi/) 中的权重转换、对照工具，并参考[引擎集成记录](docs/deepinfer-integration.md)。

### 5. 运行高性能 Benchmark

高性能 Decode 使用原生运行时构建和自定义 TPC 算子库。将 `NATIVE_RUNTIME_ROOT` 指向包含 `build-root/latest/` 和 `bridge-pkg/habana_frameworks/torch/lib/` 的安装目录，库的覆盖方式见 [env.sh](tools/gaudi/env.sh)、[env_native.sh](tools/gaudi/env_native.sh)。环境脚本通过覆盖加载库，而非替换系统安装的 Gaudi 库。

```bash
# 原生运行时 Decode，低并发。
USE_ENV_NATIVE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 \
  DSPARK=1 NEXTN=5 PDF_SAMPLING=1 PROMPT_SOURCE=distinct128 \
  PROMPT_TOKENS=128 MAX_TOKENS=128 ROUNDS=3 \
  bash tools/gaudi/run_bench_engine.sh "$CHECKPOINT" c1 c8

# 高并发降低投机草稿深度。
USE_ENV_NATIVE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 \
  DSPARK=1 NEXTN=3 PDF_SAMPLING=1 PROMPT_SOURCE=distinct128 \
  PROMPT_TOKENS=128 MAX_TOKENS=128 ROUNDS=3 \
  bash tools/gaudi/run_bench_engine.sh "$CHECKPOINT" c64 c128
```

长上下文 Prefill 使用干净的 shell 及原厂 Gaudi 软件栈，不加载原生运行时：

```bash
USE_ENV_NATIVE=0 ALLOW_EAGER_PIPELINE=1 DEEPINFER_HPU_EXACT=0 \
  DEEPINFER_HPU_TPC=1 DEEPINFER_HPU_NATIVE_REPLAY=0 \
  DEEPINFER_HPU_PREFILL_SEQ_SPLIT=1 DEEPINFER_HPU_N256_PREFILL_FAST=1 \
  DEEPINFER_HPU_PREFILL_COLLECTIVE_CHUNK=4096 \
  NEXTN=0 PROMPT_SOURCE=realistic MAX_TOKENS=1 ROUNDS=3 \
  bash tools/gaudi/run_bench_engine.sh "$CHECKPOINT" p16k p32k1 p128k1
```

测试脚本将逐 rank trace、配置和报告写入 `$LOG_DIR`（默认 `$HOME/logs`）。请参考[性能报告](docs/results/wave6-summary-20261211.md)核对测试条件及统计口径。具体数值取决于所用的运行时构建、缓存状态和调优配置。

## OpenAI 兼容服务

仓库提供 [serve_openai_api.py](tools/gaudi/serve_openai_api.py) 及[守护进程启动脚本](tools/gaudi/start_chat_api.sh)。启动脚本使用原生运行时覆盖层及限定为 32K 上下文的服务配置，面向专用开发节点，可能创建本地回退 tag。

```bash
export DEEPINFER_API_KEY="$(openssl rand -hex 24)"
HOST=127.0.0.1 PORT=8000 CHECKPOINT="$CHECKPOINT" \
  bash tools/gaudi/start_chat_api.sh start

curl http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $DEEPINFER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"stream":false}'
```

调用时在 `Authorization: Bearer` 请求头中携带已配置的 API Key。服务支持 SSE 流式和非流式响应。请将服务绑定至可信网络接口；生产级认证、TLS、隔离及压力测试不属于当前预览版的验证范围。上文的离线 Benchmark 性能不是 HTTP API 服务等级保证。

## 数值正确性验证

性能报告记录了 `9cc88f1` 下的以下真机验证结果：

| 验证项目 | 结果 |
| :--- | :--- |
| 精确模式 MoE 回归 | **19/19 通过** |
| 精确模式 Attention 回归 | **59/59 通过** |
| 8 卡 DeepInfer 与 `gaudi_runtime` 对照 | **0/9 贪心 token 不一致**；KL 最大值 / 均值 **0.0 / 0.0** |
| 高性能路径文本审计 | **6/6 通过**，覆盖中文、英文及 Python 代码补全 |

精确模式结果是针对本仓库参考运行时及指定测试用例的验证，并不意味着对上游 CUDA 或任意工作负载均达到逐位一致。快速模式独立进行优化和验证；文本审计属于冒烟验证，而非完整模型质量评测。

详见[精确模式回归日志](docs/results/s3-exact-regression-v3-20261211.log)、[性能报告](docs/results/wave6-summary-20261211.md)及[测试工具](tools/gaudi/)。

## 仓库结构

| 路径 | 内容 |
| :--- | :--- |
| [DeepInfer/](DeepInfer/) | 上游推理引擎及 Gaudi 集成 |
| [DeepInfer/deepinfer/hpu_ops/](DeepInfer/deepinfer/hpu_ops/) | Gaudi 模型算子、专家执行及数值处理 |
| [DeepInfer/deepinfer/model_executor/layers/tilelang_ops/hpu/](DeepInfer/deepinfer/model_executor/layers/tilelang_ops/hpu/) | 平台分发算子族的 HPU 实现 |
| [gaudi_runtime/](gaudi_runtime/) | 独立参考运行时及参考服务组件 |
| [tools/gaudi/](tools/gaudi/) | 环境配置、权重转换、冒烟测试、Benchmark 及 API 工具 |
| [tests/](tests/) | 参考运行时与权重格式测试 |
| [docs/](docs/) | 集成记录及依赖/版本锁定 |
| [docs/results/](docs/results/) | 真机性能报告和回归日志 |

## 开发路线图

- [x] 8 卡 HPU 引擎适配及端到端文本生成
- [x] 基于独立参考运行时的精确模式回归
- [x] DSpark 投机解码及 EP8 原生图回放
- [x] 单请求 128K Prefill 和 C128 Decode 实测
- [ ] 完善真实工作负载下的长上下文、服务、质量与稳定性验证
- [ ] 探索多节点扩展及其他 Gaudi 硬件、模型支持

## 参与贡献与致谢

欢迎提交 Issue 和 Pull Request。反馈性能或数值问题时，请提供模型 revision、仓库 commit、Gaudi 软件版本、设备拓扑、精度/运行模式、测试参数及日志，并区分正确性测试和高性能路径的性能数据。

本项目基于 [DeepInfer](https://github.com/deepseek-ai/DeepInfer)，并借鉴 [1Cat-vLLM-Gaudi](https://github.com/1CatAI/1Cat-vLLM-Gaudi)、[vLLM-Gaudi](https://github.com/vllm-project/vllm-gaudi) 及 Intel Gaudi 软件生态。已记录的上游版本见[源码版本锁定](docs/source-lock.md)。[GaudiRT](https://github.com/tracycam/GaudiRT) 是相关的独立 Gaudi2 运行时项目，并非本仓库的必要运行时依赖。

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 发布。内嵌的 DeepInfer 源码保留其自身的 [Apache License 2.0](DeepInfer/LICENSE)。第三方组件、外部运行时/算子产物和模型权重分别遵循其自身许可证。
