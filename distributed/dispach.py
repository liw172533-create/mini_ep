from __future__ import annotations
from dataclasses import dataclass
import torch

_INTEGER_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True)
class DispatchOutput:
    packed_tokens: torch.Tensor   # (num_tokens*top_k, hidden_size) 先按topk展开，然后按专家排序后打包的token 
    packed_expert_ids: torch.Tensor  # (num_tokens*top_k) 标识上面打包后每个token的专家id
    packed_token_indices: torch.Tensor  # (num_tokens*top_k) 标识上面打包后每个token的原始token索引   
    packed_route_slots: torch.Tensor  # (num_tokens*top_k) 标识上面打包后每个token的路由槽位
    packed_routing_weights: torch.Tensor  # (num_tokens*top_k) 标识上面打包后每个token的路由槽位的专家权重
    tokens_per_expert: torch.Tensor  # (num_experts) 每个专家要处理的token数量 加起来等于num_tokens*top_k 
    expert_offsets: torch.Tensor     # (num_experts+1) 每个专家处理的token的起始索引，索引packed_tokens的行
    restore_index: torch.Tensor      # (num_tokens*top_k) 恢复原始token的索引，索引packed_tokens的行
    num_tokens: int
    top_k: int

    @property
    def num_assignments(self) -> int:
        return self.num_tokens * self.top_k

def _validate_dispatch_inputs(
    tokens: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    num_experts: int,
) -> None:
    if tokens.ndim != 2:
        raise ValueError(
            "tokens must have shape [num_tokens, hidden_size], got "
            f"{tuple(tokens.shape)}"
        )
    if tokens.shape[1] <= 0:
        raise ValueError(f"hidden_size must be positive, got {tokens.shape[1]}")
    if not tokens.is_floating_point():
        raise TypeError(
            f"tokens must use a floating-point dtype, got {tokens.dtype}"
        )
    if expert_ids.ndim != 2:
        raise ValueError(
            "expert_ids must have shape [num_tokens, top_k], got "
            f"{tuple(expert_ids.shape)}"
        )
    if expert_ids.shape != routing_weights.shape:
        raise ValueError(
            "expert_ids and routing_weights must have the same shape, got "
            f"{tuple(expert_ids.shape)} and {tuple(routing_weights.shape)}"
        )
    if expert_ids.shape[0] != tokens.shape[0]:
        raise ValueError(
            "routing metadata must have one row per Token, got "
            f"{expert_ids.shape[0]} rows for {tokens.shape[0]} Tokens"
        )
    if expert_ids.shape[1] <= 0:
        raise ValueError(f"top_k must be positive, got {expert_ids.shape[1]}")
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if expert_ids.shape[1] > num_experts:
        raise ValueError(
            f"top_k ({expert_ids.shape[1]}) cannot exceed num_experts "
            f"({num_experts})"
        )
    if expert_ids.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"expert_ids must use int32 or int64, got {expert_ids.dtype}")
    if not routing_weights.is_floating_point():
        raise TypeError(
            "routing_weights must use a floating-point dtype, got "
            f"{routing_weights.dtype}"
        )
    if (
        expert_ids.device != tokens.device
        or routing_weights.device != tokens.device
    ):
        raise ValueError("tokens and routing metadata must be on the same device")
    if expert_ids.numel() > 0:
        smallest_id = int(expert_ids.min().item())
        largest_id = int(expert_ids.max().item())
        if smallest_id < 0 or largest_id >= num_experts:
            raise ValueError(
                f"expert IDs must be in [0, {num_experts}), got range "
                f"[{smallest_id}, {largest_id}]"
            )


def dispatch_reference(
    tokens: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    num_experts: int,
) -> DispatchOutput:
    _validate_dispatch_inputs(tokens, expert_ids, routing_weights, num_experts)

    num_tokens, hidden_size = tokens.shape
    top_k = expert_ids.shape[1]
    device = tokens.device

    '''(num_experts=4, top_k=2):
    tokens     = [[1,2],[3,4],[5,6]]
    expert_ids = [[2,0],[1,2],[0,1]]        # T0选E2和E0, T1选E1和E2...
    weights    = [[.25,.75],[.60,.40],[.20,.80]]
    '''

    # 先按topk展开，[num_tokens*top_k] : [token0_slot0, token0_slot1, ..., token0_slot(top_k-1) , ...,tokenn_slot0, tokenn_slot1, ..., tokenn_slot(top_k-1)]
    flat_expert_ids = expert_ids.reshape(-1)  #[2,0,1,2,0,1]
    flat_routing_weights = routing_weights.reshape(-1)  #[.25,.75,.60,.40,.20,.80]
    flat_token_indices = torch.arange(
        num_tokens, device=device, dtype=torch.int64
    ).repeat_interleave(top_k)  #[0,0,1,1,2,2]
    flat_route_slots = torch.arange(
        top_k, device=device, dtype=torch.int64
    ).repeat(num_tokens)  #[0,1,0,1,0,1]

    # 按专家排序
    pack_index = torch.argsort(flat_expert_ids, stable=True)  #[1,4,2,5,0,3]
    # 恢复原始token的索引
    restore_index = torch.argsort(pack_index)  #[4,0,2,5,1,3]

    # 打包后的token索引
    packed_token_indices = flat_token_indices.index_select(0, pack_index)  #[0,2,1,2,0,1]
    packed_tokens = tokens.index_select(0, packed_token_indices).contiguous() #[[1,2],[5,6],[3,4],[5,6],[1,2],[3,4]]
    packed_expert_ids = flat_expert_ids.index_select(0, pack_index)  #[0,0,1,1,2,2]
    packed_route_slots = flat_route_slots.index_select(0, pack_index)  #[1,0,0,1,0,1]
    packed_routing_weights = flat_routing_weights.index_select(0, pack_index) #[.75,.20,.60,.80,.25,.40]

    tokens_per_expert = torch.bincount(flat_expert_ids, minlength=num_experts)  #[2,2,2,0]
    expert_offsets = torch.empty(
        num_experts + 1, device=device, dtype=torch.int64
    )  #[0,2,4,6,6]
    expert_offsets[0] = 0
    torch.cumsum(tokens_per_expert, dim=0, out=expert_offsets[1:]) 

    packed_tokens = packed_tokens.reshape(-1, hidden_size) 
    
    return DispatchOutput(
        packed_tokens=packed_tokens,
        packed_expert_ids=packed_expert_ids,
        packed_token_indices=packed_token_indices,
        packed_route_slots=packed_route_slots,
        packed_routing_weights=packed_routing_weights,
        tokens_per_expert=tokens_per_expert,
        expert_offsets=expert_offsets,
        restore_index=restore_index,
        num_tokens=num_tokens,
        top_k=top_k,
    )

def combine_reference(
    packed_expert_outputs: torch.Tensor,
    dispatch: DispatchOutput,
) -> torch.Tensor:
    if packed_expert_outputs.ndim != 2:
            raise ValueError(
                "packed_expert_outputs must have shape "
                "[num_assignments, hidden_size], got "
                f"{tuple(packed_expert_outputs.shape)}"
            )
    if packed_expert_outputs.shape != dispatch.packed_tokens.shape:
        raise ValueError(
            "packed_expert_outputs must match packed_tokens shape, got "
            f"{tuple(packed_expert_outputs.shape)} and "
            f"{tuple(dispatch.packed_tokens.shape)}"
        )
    if packed_expert_outputs.device != dispatch.packed_tokens.device:
        raise ValueError(
            "packed_expert_outputs and Dispatch metadata must share a device"
        )
    
    hidden_size = packed_expert_outputs.shape[1]
    token_major_outputs = packed_expert_outputs.index_select(
        0, dispatch.restore_index
    ).reshape(dispatch.num_tokens, dispatch.top_k, hidden_size)
    token_major_weights = dispatch.packed_routing_weights.index_select(
        0, dispatch.restore_index
    ).reshape(dispatch.num_tokens, dispatch.top_k, 1)

    return (token_major_outputs* token_major_weights.to(dtype=packed_expert_outputs.dtype)).sum(dim=1)

