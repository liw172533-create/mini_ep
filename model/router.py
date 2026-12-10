from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

@dataclass
class RouterOutput:
    logits : torch.Tensor               # (batch_size, num_experts) shape[T,E] 每个token对不同专家的打分
    expert_ids : torch.Tensor           # (batch_size, top_k) shape[T,K] 每个token的路由权重最大的k个专家的id
    routing_weights : torch.Tensor      # (batch_size, top_k) shape[T,K] 每个token的路由权重最大的k个专家的路由权重
    tokens_per_expert : torch.Tensor    # (num_experts) shape[E] 每个专家被路由的token数量


class TopKRouter(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        if hidden_size <= 0 or num_experts <= 0 or not 1 <= top_k <= num_experts:
            raise ValueError("需要 hidden_size > 0、num_experts > 0 且 1 <= top_k <= num_experts")
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts,bias=False)

    def forward(self, tokens: torch.Tensor) -> RouterOutput:
        if tokens.ndim != 2 or tokens.shape[1] != self.hidden_size:
            raise ValueError(
                "tokens must have shape [num_tokens, hidden_size] with "
                f"hidden_size={self.hidden_size}, got {tuple(tokens.shape)}"
            )
        # 算出每个token对不同专家的打分
        logits = self.gate(tokens)
        # 对每个token的打分进行softmax，得到概率分布,用float32
        routing_probs = torch.softmax(logits.float(),  dim=-1)
        # 对每个token的概率分布进行topk，得到每个token的路由权重
        routing_weights, expert_ids = torch.topk(routing_probs, k = self.top_k, dim=-1)
        # 对每个token的k个路由权重进行归一化
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        # 统计 T×K 条分支；未被选中的 Expert 保留零计数。
        tokens_per_expert = torch.bincount(
            expert_ids.reshape(-1), minlength=self.num_experts
        )
        # RouterOutput
        return RouterOutput(
            logits=logits,
            expert_ids=expert_ids,
            routing_weights=routing_weights,
            tokens_per_expert=tokens_per_expert
        )

if __name__ == "__main__":          # 加在文件末尾
    torch.manual_seed(0)
    r = TopKRouter(hidden_size=8, num_experts=4, top_k=2)
    out = r(torch.randn(5, 8))
    print("expert_ids:", out.expert_ids.shape)          # 应为 torch.Size([5, 2])
    print("weights 和:", out.routing_weights.sum(-1))        # 应全接近 1.0
    print("counts   :", out.tokens_per_expert, out.tokens_per_expert.sum())  # 应为 10