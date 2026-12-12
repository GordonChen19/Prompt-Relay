import unittest
from unittest import mock

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"PyTorch is required for attention tests: {error}")

import h3_prompt_relay.attention as relay_attention_module
from h3_prompt_relay.attention import (
    AttentionState,
    _segment_costs,
    relay_attention,
    token_segment_ids,
    use_prompt_relay_attention,
)
from h3_prompt_relay.config import PromptRelayConfig, resolve_schedule


class CharacterTokenizer:
    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }


def make_state(mode="hard", zero_penalty=False):
    config = PromptRelayConfig.from_mapping(
        {
            "global_prompt": "global",
            "local_prompts": ["first", "second"],
            "frame_intervals": (
                [[0, 4], [0, 4]] if zero_penalty else [[0, 3], [2, 4]]
            ),
            "mode": mode,
            "sigma": 1.0,
        }
    )
    return AttentionState(
        video_rows=torch.tensor([0, 1, 2, 3]),
        frame_ids=torch.tensor([0, 1, 2, 3]),
        other_rows=torch.tensor([4, 5, 6]),
        key_segment_ids=torch.tensor([-1, -1, -1, -1, -1, 0, 1]),
        schedule=resolve_schedule(config, 4),
        sequence_length=7,
    )


class PromptRelayAttentionTests(unittest.TestCase):
    @staticmethod
    def dense_attention_with_lse(query, key, value):
        query_heads = query.transpose(1, 2).float()
        key_heads = key.transpose(1, 2).float()
        value_heads = value.transpose(1, 2).float()
        scores = torch.matmul(
            query_heads, key_heads.transpose(-2, -1)
        ) / query.shape[-1] ** 0.5
        lse = torch.logsumexp(scores, dim=-1).transpose(1, 2)
        output = torch.matmul(torch.softmax(scores, dim=-1), value_heads)
        return output.transpose(1, 2).to(query.dtype), lse

    @staticmethod
    def dense_relay_reference(query, key, value, state):
        device = query.device
        sequence_length = query.shape[1]
        frame_lookup = torch.full(
            (sequence_length,), -1, device=device, dtype=torch.long
        )
        frame_lookup[state.video_rows.to(device)] = state.frame_ids.to(device)
        segments = state.key_segment_ids.to(device)
        video_queries = (frame_lookup >= 0).nonzero().flatten()
        text_queries = (segments >= 0).nonzero().flatten()
        video_keys = (frame_lookup >= 0).nonzero().flatten()
        text_keys = (segments >= 0).nonzero().flatten()
        bias = torch.zeros(
            sequence_length, sequence_length, device=device, dtype=torch.float32
        )
        if len(video_queries):
            costs = _segment_costs(
                frame_lookup[video_queries], state.schedule, device=device
            )
            bias[video_queries[:, None], text_keys[None, :]] = -costs[
                :, segments[text_keys]
            ]
        if len(text_queries):
            costs = _segment_costs(
                frame_lookup[video_keys], state.schedule, device=device
            )[:, segments[text_queries]].transpose(0, 1)
            bias[text_queries[:, None], video_keys[None, :]] = -costs
        scores = torch.matmul(
            query.float().transpose(1, 2),
            key.float().transpose(1, 2).transpose(-2, -1),
        ) / query.shape[-1] ** 0.5
        probabilities = torch.softmax(scores + bias[None, None], dim=-1)
        result = torch.matmul(probabilities, value.float().transpose(1, 2))
        return result.transpose(1, 2).to(query.dtype)

    def test_grouped_flash_lse_matches_dense_hard_soft_and_zero_penalties(self):
        torch.manual_seed(29)
        query, key, value = [torch.randn(1, 7, 2, 16) for _ in range(3)]
        for mode, zero_penalty in (
            ("hard", False),
            ("gaussian", False),
            ("hard", True),
        ):
            with self.subTest(mode=mode, zero_penalty=zero_penalty):
                state = make_state(mode, zero_penalty=zero_penalty)
                with mock.patch.object(
                    relay_attention_module,
                    "_torch_flash_attention_with_lse",
                    side_effect=self.dense_attention_with_lse,
                ):
                    actual = relay_attention(
                        query, key, value, state, query_chunk_size=2
                    )
                expected = self.dense_relay_reference(query, key, value, state)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA FlashAttention is unavailable")
    def test_builtin_flash_grouping_matches_dense_attention_on_cuda(self):
        torch.manual_seed(31)
        query, key, value = [
            torch.randn(1, 7, 2, 16, device="cuda", dtype=torch.float16) * 0.5
            for _ in range(3)
        ]
        for mode, zero_penalty in (
            ("hard", False),
            ("gaussian", False),
            ("hard", True),
        ):
            with self.subTest(mode=mode, zero_penalty=zero_penalty):
                state = make_state(mode, zero_penalty=zero_penalty)
                actual = relay_attention(query, key, value, state)
                expected = self.dense_relay_reference(query, key, value, state)
                torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)

    def test_hard_overlap_enables_both_local_prompts(self):
        state = make_state("hard")
        query = torch.zeros(1, 7, 1, 2)
        key = torch.zeros_like(query)
        value = torch.zeros_like(query)
        value[:, 5, :, 0] = 1
        value[:, 6, :, 1] = 1
        output = relay_attention(query, key, value, state, query_chunk_size=2)

        self.assertGreater(output[0, 2, 0, 0].item(), 0.1)
        self.assertGreater(output[0, 2, 0, 1].item(), 0.1)
        self.assertGreater(
            output[0, 0, 0, 0].item(),
            output[0, 0, 0, 1].item() * 100,
        )

    def test_gaussian_cost_matches_wan_formula(self):
        config = PromptRelayConfig.from_mapping(
            {
                "global_prompt": "global",
                "local_prompts": ["event"],
                "frame_intervals": [[0, 8]],
                "mode": "gaussian",
                "sigma": 1.0,
            }
        )
        schedule = resolve_schedule(config, 8)
        frames = torch.arange(10)
        actual = _segment_costs(frames, schedule, device=torch.device("cpu"))
        expected = torch.relu((frames.float() - 4).abs() - 4).square() / 2
        torch.testing.assert_close(actual[:, 0], expected)
        self.assertGreater(actual[9, 0].item(), 0.0)

    def test_non_video_queries_keep_native_attention(self):
        torch.manual_seed(7)
        state = make_state("gaussian")
        query, key, value = [torch.randn(1, 7, 2, 4) for _ in range(3)]
        actual = relay_attention(query, key, value, state, query_chunk_size=2)
        native = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
        ).transpose(1, 2)
        torch.testing.assert_close(
            actual[:, 4:5], native[:, 4:5]
        )

    def test_repeated_local_text_maps_to_distinct_token_rows(self):
        config = PromptRelayConfig.from_mapping(
            {
                "global_prompt": "same",
                "local_prompts": ["same", "same"],
            }
        )
        text = config.full_prompt
        ids = token_segment_ids(CharacterTokenizer(), config, len(text) + 3)
        self.assertTrue(torch.any(ids == 0))
        self.assertTrue(torch.any(ids == 1))
        self.assertTrue(torch.all(ids[:3] == -1))

    def test_attention_processors_are_restored_after_exception(self):
        class FakeAttention:
            def __init__(self, processor):
                self.processor = processor

            def set_processor(self, processor):
                self.processor = processor

        original = object()
        attention = FakeAttention(original)
        transformer = type(
            "Transformer",
            (),
            {"transformer_blocks": [type("Block", (), {"attn": attention})()]},
        )()
        state = make_state("gaussian")
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with use_prompt_relay_attention(transformer, state):
                self.assertIsNot(attention.processor, original)
                raise RuntimeError("intentional")
        self.assertIs(attention.processor, original)

    def test_parallel_config_is_forwarded_and_processor_is_restored(self):
        class OriginalProcessor:
            _parallel_config = object()

        class FakeAttention:
            def __init__(self, processor):
                self.processor = processor

            def set_processor(self, processor):
                self.processor = processor

        original = OriginalProcessor()
        attention = FakeAttention(original)
        transformer = type(
            "Transformer",
            (),
            {"transformer_blocks": [type("Block", (), {"attn": attention})()]},
        )()
        with use_prompt_relay_attention(transformer, make_state("gaussian")):
            self.assertIs(
                attention.processor._parallel_config,
                original._parallel_config,
            )
        self.assertIs(attention.processor, original)


if __name__ == "__main__":
    unittest.main()
