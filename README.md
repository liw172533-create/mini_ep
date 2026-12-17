# Mini-EP

一套用纯 **PyTorch + Triton** 自己实现的专家并行（EP）数据通路，可以直接替换 vLLM 的 DeepEP 高吞吐（HT）实现，不依赖 DeepEP 的 CUDA 扩展。

Mini-EP 接管 Qwen3 MoE 层的 Token 分发与合并：Gate/Top-K 之后的 Token 按目的 EP Rank 打包、经 NCCL All-to-All 交换、在本地专家上计算、再把结果原路返回并按槽位加权累加。它不改动 vLLM 与 DeepEP 的安装目录，用几百行可逐行阅读的代码替换 `DeepEPHTAll2AllManager / DeepEPHTPrepareAndFinalize` 这一层，并在真实 Qwen3-30B-A3B、TP2/DP2/EP4 的四卡配置下与原生 DeepEP 做到**逐元素严格零误差**。

## 核心链路

```text
模型激活 → 原生 Gate/Top-K → 按目的 Rank 稳定打包
→ NCCL A2A1：Tokens、全局 Expert IDs、FP32 routing weights
→ Expert packing / gate-up / SiLU 后乘 up
→ down FP32 累加 × FP32 routing weight
→ 转回 tokens.dtype → A2A2 返回
→ restore_index 恢复分支，保留 dtype 舍入
→ owner 内 slot 升序 FP32 累加 → owner 部分和按模型 dtype 舍入
→ EP rank 升序 FP32 合并 → 模型 dtype 输出
```

关键数值约定：路由权重只乘一次（Combine 接口不接收权重）；down 用 FP32 累加、FP32 加权后再转传输 dtype；返回 dtype 默认跟随输入 dtype（BF16 模型回 BF16，FP32 输入回 FP32）。FP16 模型激活被显式拒绝。

## 目录结构

| 路径 | 内容 |
|---|---|
| [mini_ep/model/moe.py](mini_ep/model/moe.py) | `ep_forward`：pack → A2A → experts → 返回 A2A → combine 的完整链路 |
| [mini_ep/distributed/all_to_all.py](mini_ep/distributed/all_to_all.py) | 同步 NCCL 变长/定容 All-to-All 封装与 split 交换 |
| [mini_ep/distributed/dispatch.py](mini_ep/distributed/dispatch.py) | 按目的 Rank 的稳定打包、restore 索引与定容 padding |
| [mini_ep/distributed/topology.py](mini_ep/distributed/topology.py) | 均匀专家放置与本地专家映射 |
| [mini_ep/kernels/grouped_gemm/triton_impl.py](mini_ep/kernels/grouped_gemm/triton_impl.py) | 分专家 Triton GEMM（FP32 accumulator，融合加权与转换） |
| [mini_ep/kernels/dispatch_triton.py](mini_ep/kernels/dispatch_triton.py) / [combine_triton.py](mini_ep/kernels/combine_triton.py) / [swiglu_triton.py](mini_ep/kernels/swiglu_triton.py) | 打包、加权合并、SwiGLU Kernel |
| [mini_ep/model/expert.py](mini_ep/model/expert.py) | Grouped 与逐专家 loop 两种本地专家实现 |
| [mini_ep/integration/plugin.py](mini_ep/integration/plugin.py) | vLLM 插件入口：替换 `FusedMoEFactory` 注入 Runner，不改 vLLM 源码 |
| [mini_ep/integration/runner.py](mini_ep/integration/runner.py) | `MiniEPRunner`：TP/DP 输入归属、拓扑校验、调用 `ep_forward` |
| [reference/](reference) | 纯 PyTorch 参考实现（不依赖 Triton/NCCL），用于 CPU 回归 |
| [validation/](validation) | 四阶段验收（native_check / compare / teacher / free）与语料、后端探针 |
| [test/deepep_alignment.py](test/deepep_alignment.py) | 整模型严格零误差验收主入口 |
| [benchmarks/](benchmarks) | 端到端延迟、阶段采样与工作负载定义 |

## 环境要求

- Python 3.12、PyTorch 2.13.0 + CUDA 13.0、Triton 3.7.1
- `vllm==0.29.0`（插件依赖其内部 `FusedMoEFactory` / `MoERunner`，版本不符会直接报错）
- 4 张 H100 80GB、NCCL 2.30.7、driver 580.65.06
- 模型：Qwen3-30B-A3B BF16（48 层、hidden 2048、128 Experts、Top-8）

## 安装

```bash
python3 -m pip install --no-deps --no-build-isolation -e .
python3 -m unittest discover -s checks -p 'test_*.py'   # CPU 侧单元测试
```

## 运行

四卡 demo（`--backend miniep` 用 Mini-EP，`native` 用 vLLM 原生 DeepEP 作对照）：

```bash
torchrun --standalone --nproc-per-node=4 test/demo.py \
  --model "$MODEL_PATH" --backend miniep --output results/demo
```

整模型严格零误差验收：

```bash
NCCL_NVLS_ENABLE=0 python3 test/deepep_alignment.py \
  --model "$MODEL_PATH" --output results/deepep-full
```

真实零行层 API 检查（48 层原生 DeepEP，四 Rank 各 768 次对照）：

```bash
torchrun --standalone --nproc-per-node=4 checks/deepep_empty_rank.py \
  --model "$MODEL_PATH" --output results/deepep-empty
```

性能测量（warmup 3 / 测量 5 / 三次独立启动，可选阶段采样）：

```bash
python3 benchmarks/deepep_latency.py --model "$MODEL_PATH" \
  --checkpoint-manifest results/deepep-full/checkpoint.json \
  --output results/deepep-latency --trials 3 --warmup 3 --repeats 5 --profile-stages
```

## 环境变量

| 变量 | 取值 | 作用 |
|---|---|---|
| `MINIEP_BACKEND` | `native` / `miniep` | 选择后端，默认 `native` |
| `MINIEP_RETURN_DTYPE` | `auto` / `fp32` / `bf16` / `fp16` | 第二次 A2A 的返回 dtype，默认跟随输入；非 auto 仅供诊断 |
| `MINIEP_MODEL_FAMILY` | `qwen3_moe` / `qwen3_5_moe` | 注入的模型族，默认 `qwen3_moe` |
| `VLLM_MOE_SKIP_PADDING` | 必须为 `0` | 保持原生 padding 语义 |
| `NCCL_NVLS_ENABLE` | 本环境下为 `0` | 规避节点 NVLS 初始化问题，非后端回退 |

## 验证结果

验收对每个候选同时执行 `native_check`、逐层 `compare`、teacher-forced 全词表 logits、自由生成四阶段，要求数值、shape、dtype、device、路由 IDs/slot/FP32 权重、实际返回 dtype/字节以及四 Rank/48 层/全部请求全覆盖，同值 NaN/Inf 也判失败。

| 配置 | 唯一请求 | 生成 Token | 严格零误差 |
|---|---:|---:|---|
| 同 DP / 不同 DP 输入，seed13 三次独立启动 | 128×4 | 8192×4 | 通过 |
| 边界（不均衡、空闲侧、请求先后完成等） | 26 | 1426 | 通过 |
| 长 prefill、256-token decode | 16 | 4096 | 通过 |
| seed37 / seed123 | 128×2 | 8192×2 | 通过 |
| 六种性能工作负载 | 92 | 9490 | 通过 |
| **合计** | **902** | **64164** | **通过** |

## 性能概览

同一 H100 节点、同一权重与输入、固定 CPU 配额，Mini-EP 与原生 DeepEP HT 六配置对照（每端三次独立启动，交替顺序，15 个样本取中位数）：

| 用例 | 端到端延迟比 M/D | 生成吞吐比 M/D |
|---|---:|---:|
| decode_b1 | 1.073 | 0.932 |
| decode_b4 | 1.057 | 0.946 |
| decode_b32 | 1.258 | 0.795 |
| prefill_b1_long | 1.041 | 0.961 |
| prefill_b4_short | 1.245 | 0.803 |
| prefill_b4_long | 1.258 | 0.795 |

即：Mini-EP 端到端延迟为原生 DeepEP 的 1.041～1.258 倍，生成吞吐为其 0.795～0.961。它是显式展开分支、独立 payload 的 NCCL 调用与同步链路，差距不能归因于返回 dtype 一项；阶段采样显示小批量主要耗时在 A2A1 与返回通信，长 prefill 在 Expert 与返回通信。

## 文档

- [DEEPEP_REPORT.md](DEEPEP_REPORT.md)：完整精度矩阵、正式计时、阶段瓶颈与可复现路径
- [EXACT_ALIGNMENT.md](EXACT_ALIGNMENT.md)：严格零误差验收方案与门禁细节
- [PERFORMANCE.md](PERFORMANCE.md)：性能测量口径、公平配置与工作负载
- [RETURN_TRANSPORT.md](RETURN_TRANSPORT.md)：第二次 All-to-All 的返回类型与加权规则
- [SOURCE_AUDIT.md](SOURCE_AUDIT.md)：源码与执行校验清单
- [EXACT_ALIGNMENT_RESULTS.json](EXACT_ALIGNMENT_RESULTS.json) / [RETURN_TRANSPORT_RESULTS.json](RETURN_TRANSPORT_RESULTS.json) / [SOURCE_MAP.json](SOURCE_MAP.json)：原始结果与源码指纹

## 限制

- 结论只覆盖报告中的二进制、模型、H100 拓扑与配置：Qwen3-30B-A3B BF16、TP2/DP2/EP4、eager、同步调度、Triton experts、无量化/EPLB/DBO/prefix cache。
- 依赖 vLLM 0.29.0 内部 API（`FusedMoEFactory`、`MoERunner`），升级 vLLM 需同步调整。
- 不做通信-计算 overlap：没有 Nsight Timeline 证据，也不推断 DeepEP 内部阶段的拆分与通信字节。
- FP16 模型、其他模型/硬件/DeepEP 版本、Qwen3.5 的新 DeepEP 精度路径不在已验证范围内。
