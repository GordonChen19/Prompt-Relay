"""Wan-equivalent Prompt Relay over MiniMax H3 joint attention."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .config import PromptRelayConfig, ResolvedPromptRelaySchedule, resolve_schedule


@dataclass(frozen=True)
class AttentionState:
    video_rows: torch.Tensor
    frame_ids: torch.Tensor
    other_rows: torch.Tensor
    key_segment_ids: torch.Tensor
    schedule: ResolvedPromptRelaySchedule
    sequence_length: int


def token_segment_ids(
    tokenizer,
    config: PromptRelayConfig,
    num_text_tokens: int,
) -> torch.Tensor:
    """Map H3 text rows to local-prompt IDs; global/media rows remain ``-1``."""

    text, spans = config.full_prompt_and_spans
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    input_ids = encoded["input_ids"]
    if len(offsets) != len(input_ids) or num_text_tokens < len(offsets):
        raise ValueError(
            "H3 prompt embeddings do not match the complete, untruncated prompt"
        )

    prefix_length = num_text_tokens - len(offsets)
    segment_ids = torch.full((num_text_tokens,), -1, dtype=torch.long)
    for token_index, (token_start, token_end) in enumerate(offsets):
        matches = [
            index
            for index, (span_start, span_end) in enumerate(spans)
            if token_start < span_end and token_end > span_start
        ]
        if len(matches) > 1:
            raise ValueError(
                "A tokenizer token crosses two local prompts; revise the prompt "
                "boundary"
            )
        if not matches:
            continue

        segment_index = matches[0]
        span_start, span_end = spans[segment_index]
        outside = (
            text[token_start:min(token_end, span_start)]
            + text[max(token_start, span_end):token_end]
        )
        if outside.strip():
            raise ValueError(
                "A tokenizer token crosses global and local prompt content; "
                "revise the prompt boundary"
            )
        segment_ids[prefix_length + token_index] = segment_index

    for index in range(len(spans)):
        if not torch.any(segment_ids == index):
            raise ValueError(f"local_prompts[{index}] has no encoded tokens")
    return segment_ids


def prepare_attention_state(
    *,
    position_ids: torch.Tensor,
    video_indices: torch.Tensor,
    text_indices: torch.Tensor,
    num_condition_video_rows: int,
    num_latent_frames: int,
    tokenizer,
    config: PromptRelayConfig,
) -> AttentionState:
    """Resolve H3 packed rows and construct a Wan-compatible relay schedule."""

    positions = position_ids.detach().cpu()
    video_rows = video_indices.detach().cpu()[num_condition_video_rows:]
    text_rows = text_indices.detach().cpu()
    sequence_length = positions.shape[0]
    if video_rows.numel() == 0:
        raise ValueError("H3 layout has no generated-video rows")

    times = positions[video_rows, 0]
    _, frame_ids = torch.unique_consecutive(times, return_inverse=True)
    if int(frame_ids.max()) + 1 != num_latent_frames:
        raise ValueError(
            "H3 generated-video rows do not match the internal-frame grid"
        )

    other_mask = torch.ones(sequence_length, dtype=torch.bool)
    other_mask[video_rows] = False
    key_segment_ids = torch.full((sequence_length,), -1, dtype=torch.long)
    key_segment_ids[text_rows] = token_segment_ids(
        tokenizer, config, len(text_rows)
    )
    return AttentionState(
        video_rows=video_rows,
        frame_ids=frame_ids,
        other_rows=other_mask.nonzero().flatten(),
        key_segment_ids=key_segment_ids,
        schedule=resolve_schedule(config, num_latent_frames),
        sequence_length=sequence_length,
    )


def _segment_costs(
    frame_ids: torch.Tensor,
    schedule: ResolvedPromptRelaySchedule,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Return float32 costs shaped ``[video queries, local prompts]``."""

    frames = frame_ids.to(device=device, dtype=torch.float32)[:, None]
    starts = torch.tensor(
        [start for start, _ in schedule.intervals],
        device=device,
        dtype=torch.float32,
    )[None]
    ends = torch.tensor(
        [end for _, end in schedule.intervals],
        device=device,
        dtype=torch.float32,
    )[None]

    if schedule.mode == "hard":
        inside = (frames >= starts) & (frames < ends)
        return torch.where(
            inside,
            torch.zeros_like(frames + starts),
            torch.full_like(frames + starts, 1e9),
        )

    midpoints = torch.tensor(
        schedule.midpoints, device=device, dtype=torch.float32
    )[None]
    windows = torch.tensor(
        schedule.inner_windows, device=device, dtype=torch.float32
    )[None]
    distance = (frames - midpoints).abs()
    return torch.relu(distance - windows).square() / (2.0 * schedule.sigma**2)


def _torch_flash_attention_with_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run PyTorch's FlashAttention kernel and return output plus per-row LSE."""

    if query.device.type != "cuda":
        query_heads = query.float().transpose(1, 2)
        key_heads = key.float().transpose(1, 2)
        value_heads = value.float().transpose(1, 2)
        scores = torch.matmul(
            query_heads, key_heads.transpose(-2, -1)
        ) / math.sqrt(query.shape[-1])
        lse = torch.logsumexp(scores, dim=-1).transpose(1, 2)
        output = torch.matmul(torch.softmax(scores, dim=-1), value_heads)
        return output.transpose(1, 2).to(query.dtype), lse

    try:
        flash_attention = torch.ops.aten._scaled_dot_product_flash_attention.default
    except AttributeError as exc:
        raise RuntimeError(
            "Prompt Relay requires PyTorch's built-in FlashAttention operator; "
            "install a supported PyTorch build with CUDA FlashAttention"
        ) from exc

    result = flash_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=0.0,
        is_causal=False,
        return_debug_mask=False,
        scale=None,
    )
    output, lse, *_ = result
    output = output.transpose(1, 2)
    lse = lse.transpose(1, 2)
    if lse.shape != query.shape[:3]:
        raise ValueError(
            "PyTorch FlashAttention returned an unexpected LSE shape "
            f"{tuple(lse.shape)} for queries shaped {tuple(query.shape)}"
        )
    return output, lse.float()


def _merge_attention_lse(
    output_a: torch.Tensor,
    lse_a: torch.Tensor,
    output_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Incrementally merge disjoint key groups using their softmax LSEs."""

    log_z = torch.logaddexp(lse_a.float(), lse_b.float())
    weight_a = torch.exp(lse_a.float() - log_z).unsqueeze(-1)
    weight_b = torch.exp(lse_b.float() - log_z).unsqueeze(-1)
    output = (
        output_a.float() * weight_a + output_b.float() * weight_b
    ).to(output_a.dtype)
    return output, log_z


def relay_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    state: AttentionState,
    query_chunk_size: int = 128,
    parallel_config=None,
) -> torch.Tensor:
    """Compute Relay branches inside one native Ulysses communication wrapper."""

    if query.ndim != 4 or key.shape != query.shape or value.shape != query.shape:
        raise ValueError("Expected matching [B, L, H, D] Q/K/V tensors")
    if query.shape[0] != 1:
        raise ValueError("H3 Prompt Relay requires one packed request per rank")
    if type(query_chunk_size) is not int or query_chunk_size <= 0:
        raise ValueError("query_chunk_size must be a positive integer")

    device = query.device
    reverse_ulysses = None
    if parallel_config is not None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "Prompt Relay context parallelism requires an initialized "
                "torch.distributed process group"
            )
        cp_config = getattr(parallel_config, "context_parallel_config", None)
        mesh = getattr(cp_config, "_ulysses_mesh", None)
        if cp_config is None or mesh is None:
            raise ValueError("Invalid Diffusers context-parallel configuration")
        if not getattr(cp_config, "ulysses_anything", False):
            raise ValueError(
                "Prompt Relay distributed attention requires "
                "ContextParallelConfig(ulysses_anything=True)"
            )
        if getattr(cp_config, "ring_degree", 1) != 1:
            raise ValueError("Prompt Relay currently requires ring_degree=1")

        from diffusers.models.attention_dispatch import (
            all_to_all_single_any_o_async,
            all_to_all_single_any_qkv_async,
            ulysses_anything_metadata,
        )

        group = mesh.get_group()
        metadata = ulysses_anything_metadata(query)
        # Keep the native Ulysses-Anything wrapper: one Q/K/V redistribution
        # before all attention groups and one reverse redistribution afterward.
        query_wait = all_to_all_single_any_qkv_async(query, group, **metadata)
        key_wait = all_to_all_single_any_qkv_async(key, group, **metadata)
        value_wait = all_to_all_single_any_qkv_async(value, group, **metadata)
        query, key, value = query_wait(), key_wait(), value_wait()
        reverse_ulysses = lambda result: all_to_all_single_any_o_async(
            result, group, **metadata
        )()

    if query.shape[1] != state.sequence_length:
        raise ValueError(
            "Redistributed H3 rows do not match the complete packed sequence"
        )

    frame_lookup = torch.full(
        (state.sequence_length,), -1, device=device, dtype=torch.long
    )
    frame_lookup[state.video_rows.to(device)] = state.frame_ids.to(device)
    key_segment_ids = state.key_segment_ids.to(device)
    video_queries = (frame_lookup >= 0).nonzero().flatten()
    text_queries = (key_segment_ids >= 0).nonzero().flatten()
    other_queries = ((frame_lookup < 0) & (key_segment_ids < 0)).nonzero().flatten()
    video_keys = (frame_lookup >= 0).nonzero().flatten()
    text_keys = (key_segment_ids >= 0).nonzero().flatten()
    nonvideo_keys = frame_lookup < 0
    nontext_keys = key_segment_ids < 0
    output = torch.empty_like(query)

    def padded_queries(indices):
        selected = query[:, indices]
        if selected.shape[1] == 0:
            selected = query.new_zeros(1, 1, query.shape[2], query.shape[3])
        return selected

    # Video queries: start with the unpenalized keys, then merge one FlashAttention
    # result per local-prompt segment. The penalty is constant across a segment's
    # keys, so adjust only that group's LSE and keep its attention output intact.
    video_query = padded_queries(video_queries)
    running_video_output, running_video_lse = _torch_flash_attention_with_lse(
        video_query, key[:, nontext_keys], value[:, nontext_keys]
    )
    text_key_segments = key_segment_ids[text_keys]
    video_query_costs = _segment_costs(
        frame_lookup[video_queries], state.schedule, device=device
    )
    prompt_segment_ids = torch.unique(text_key_segments).detach().cpu().tolist()
    for segment_id in prompt_segment_ids:
        segment_keys = text_keys[text_key_segments == segment_id]
        group_output, group_lse = _torch_flash_attention_with_lse(
            video_query, key[:, segment_keys], value[:, segment_keys]
        )
        adjusted_lse = group_lse - video_query_costs[:, segment_id][None, :, None]
        running_video_output, running_video_lse = _merge_attention_lse(
            running_video_output,
            running_video_lse,
            group_output,
            adjusted_lse,
        )
        del group_output, group_lse, adjusted_lse
    if len(video_queries):
        output[:, video_queries] = running_video_output

    # Local-text queries: start with all unpenalized non-video keys, then merge
    # one FlashAttention result per latent-frame group. Frame penalties are
    # constant across the keys in that frame, so only each group's LSE changes.
    text_query = padded_queries(text_queries)
    running_text_output, running_text_lse = _torch_flash_attention_with_lse(
        text_query, key[:, nonvideo_keys], value[:, nonvideo_keys]
    )
    if len(text_queries):
        text_query_segments = key_segment_ids[text_queries]
        video_key_frames = frame_lookup[video_keys]
        latent_frame_ids = (
            torch.unique(video_key_frames).detach().cpu().tolist()
        )
        for frame_id in latent_frame_ids:
            frame_keys = video_keys[video_key_frames == frame_id]
            group_output, group_lse = _torch_flash_attention_with_lse(
                text_query, key[:, frame_keys], value[:, frame_keys]
            )
            frame_cost = _segment_costs(
                torch.tensor([frame_id], device=device),
                state.schedule,
                device=device,
            )[0, text_query_segments]
            adjusted_lse = group_lse - frame_cost[None, :, None]
            running_text_output, running_text_lse = _merge_attention_lse(
                running_text_output,
                running_text_lse,
                group_output,
                adjusted_lse,
            )
            del group_output, group_lse, adjusted_lse, frame_cost
        output[:, text_queries] = running_text_output[:, :len(text_queries)]

    # Global text, audio, and other rows retain native attention over the full
    # sequence. No branch uses manual query chunking.
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    other_out = dispatch_attention_fn(
        padded_queries(other_queries), key, value, dropout_p=0.0,
        is_causal=False, backend="native",
    )
    if len(other_queries):
        output[:, other_queries] = other_out[:, :len(other_queries)]

    return reverse_ulysses(output) if reverse_ulysses is not None else output


class MiniMaxH3PromptRelayAttnProcessor:
    """Diffusers attention processor for H3 transformer blocks."""

    _attention_backend = "native"

    def __init__(
        self,
        state: AttentionState,
        query_chunk_size: int = 128,
        parallel_config=None,
    ):
        self.state = state
        self.query_chunk_size = query_chunk_size
        self._parallel_config = parallel_config

    def __call__(
        self,
        attn,
        hidden_states,
        rotary_emb=None,
        attention_mask=None,
    ):
        from diffusers.models.transformers.transformer_minimax_h3 import (
            _apply_rotary_emb,
        )

        if attention_mask is not None:
            raise ValueError(
                "H3 Prompt Relay expects the native unpadded packed sequence"
            )
        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query, key, value = (
            tensor.unflatten(-1, (attn.heads, -1))
            for tensor in (query, key, value)
        )
        query, key = attn.norm_q(query), attn.norm_k(key)
        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)
        hidden_states = relay_attention(
            query,
            key,
            value,
            self.state,
            self.query_chunk_size,
            self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        return attn.to_out[1](attn.to_out[0](hidden_states))


@contextmanager
def use_prompt_relay_attention(
    transformer,
    state: AttentionState,
    query_chunk_size: int = 128,
):
    """Install relay processors for one denoising invocation, then restore them."""

    attentions = [block.attn for block in transformer.transformer_blocks]
    original_processors = [attention.processor for attention in attentions]
    try:
        for attention, original in zip(attentions, original_processors):
            attention.set_processor(
                MiniMaxH3PromptRelayAttnProcessor(
                    state,
                    query_chunk_size,
                    getattr(original, "_parallel_config", None),
                )
            )
        yield
    finally:
        for attention, processor in zip(attentions, original_processors):
            attention.set_processor(processor)
