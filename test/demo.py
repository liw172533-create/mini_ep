"""Router → Dispatch → 假专家计算 → Combine.

运行:
    cd /home/liw/miniep
    course2/.venv/bin/python mini_ep/test/demo.py
"""

import sys
from pathlib import Path

# 让脚本能 import mini_ep 包: 把 mini_ep 的上一级目录加入搜索路径
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model.router import TopKRouter
from distributed.dispach import dispatch_reference, combine_reference


def main() -> None:
    torch.manual_seed(17)

    # 超参数: 16 个 token, 每个 8 维; 4 个专家, 每个 token 选 top_k=2 个
    num_tokens, hidden_size, num_experts, top_k = 16, 8, 4, 2

    # ---------------------------------------------------------------
    # ① 生成输入 + Router: 决定每个 token 去哪几个专家
    # ---------------------------------------------------------------
    router = TopKRouter(hidden_size, num_experts, top_k)
    tokens = torch.randn(num_tokens, hidden_size)          # [16, 8]
    routing = router(tokens)                               # expert_ids [16,2], routing_weights [16,2]

    # ---------------------------------------------------------------
    # ② Dispatch: 按专家把 token 行打包成连续块 (starts=num_assignments=32 行)
    # ---------------------------------------------------------------
    dispatch = dispatch_reference(
        tokens, routing.expert_ids, routing.routing_weights, num_experts
    )

    # ---------------------------------------------------------------
    # ③ 假专家: 用 expert_offsets 切出每个专家的连续块, 乘 (专家id+1) 假装专家算完
    # ---------------------------------------------------------------
    outputs = torch.empty_like(dispatch.packed_tokens)
    for e in range(num_experts):
        lo, hi = int(dispatch.expert_offsets[e]), int(dispatch.expert_offsets[e + 1])
        outputs[lo:hi] = dispatch.packed_tokens[lo:hi] * (e + 1)

    # ---------------------------------------------------------------
    # ④ Combine: 还原原始 token 顺序, 并按路由权重加权求和
    # ---------------------------------------------------------------
    combined = combine_reference(outputs, dispatch)        # [16, 8]

    # ---------------------------------------------------------------
    # 验证: expected[t] = Σ_slot w[t,s] · tokens[t] · (expert_id+1)
    # ---------------------------------------------------------------
    expected = torch.zeros_like(tokens)
    for t in range(num_tokens):
        for s in range(top_k):
            expected[t] += routing.routing_weights[t, s] * tokens[t] * (routing.expert_ids[t, s] + 1)
    err = (combined - expected).abs().max().item()

    print(f"packed: {tuple(dispatch.packed_tokens.shape)}  →  combined: {tuple(combined.shape)}")
    print(f"每专家行数: {dispatch.tokens_per_expert.tolist()}, offsets: {dispatch.expert_offsets.tolist()}")
    print(f"验证 max_err = {err:.3e} ->", "PASS" if err < 1e-5 else "FAIL")


if __name__ == "__main__":
    main()