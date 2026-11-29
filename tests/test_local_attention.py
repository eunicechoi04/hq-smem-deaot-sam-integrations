import unittest
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "dmaot"))

from dmaot.networks.layers.attention import (
    LocalGatedPropagation,
    MultiheadLocalAttentionV3,
)


def dense_reference(module, q, k, v):
    n, c, height, width = q.shape
    if module.use_linear:
        q = module.linear_Q(q)
        k = module.linear_K(k)
        v = module.linear_V(v)
    window_area = module.window_size * module.window_size
    hidden_dim = c // module.num_head
    relative_emb = module.relative_emb_k(q).view(
        n, module.num_head, window_area, height * width
    )
    padded_local_mask, _ = module.compute_mask(height, width, device=q.device)
    qk_mask = (~padded_local_mask).float()
    q = (q / module.T).view(n, module.num_head, hidden_dim, height * width)
    k = k.view(n, module.num_head, hidden_dim, height * width)
    v = v.view(n, module.num_head, hidden_dim, height * width)
    qk = q.transpose(-1, -2) @ k
    pad_pixel = module.max_dis * module.dilation
    padded_qk = F.pad(
        qk.view(n, module.num_head, height * width, height, width),
        (pad_pixel, pad_pixel, pad_pixel, pad_pixel),
        value=-1e8,
    )
    padded_qk = padded_qk - qk_mask * 1e8
    valid = padded_local_mask.expand(n, module.num_head, -1, -1, -1)
    padded_qk[valid] += relative_emb.transpose(-1, -2).reshape(-1)
    padded_qk = module.dropout(padded_qk)
    local_qk = padded_qk[valid]
    global_qk = padded_qk[:, :, :, module.max_dis:-module.max_dis,
                          module.max_dis:-module.max_dis].reshape(
                              n, module.num_head, height * width, height * width
                          )
    local_attn = torch.softmax(
        local_qk.reshape(n, module.num_head, height * width, window_area),
        dim=3,
    )
    global_attn = torch.softmax(global_qk, dim=3)
    agg_bias = torch.einsum(
        "bhnw,hcw->nbhc", local_attn, module.relative_emb_v
    ).reshape(height * width, n, c)
    agg_value = (global_attn @ v.transpose(-2, -1)).permute(2, 0, 1, 3)
    agg_value = agg_value.reshape(height * width, n, c)
    output = module.projection(agg_value + agg_bias)
    return output, local_attn


class LocalAttentionTests(unittest.TestCase):
    def test_local_window_aggregation_matches_dense_reference(self):
        torch.manual_seed(7)
        module = MultiheadLocalAttentionV3(
            d_model=8,
            num_head=2,
            dropout=0.0,
            max_dis=1,
        ).eval()
        q = torch.randn(1, 8, 3, 4)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        expected_output, expected_attention = dense_reference(module, q, k, v)
        actual_output, actual_attention = module(q, k, v)

        torch.testing.assert_close(actual_output, expected_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_attention, expected_attention, rtol=1e-5, atol=1e-6)

    def test_local_gated_values_match_dense_reference(self):
        torch.manual_seed(11)
        height, width = 3, 4
        token_count = height * width
        module = LocalGatedPropagation(
            d_qk=4,
            d_vu=4,
            num_head=2,
            max_dis=1,
            dilation=1,
            use_linear=False,
            enable_corr=False,
            d_att=2,
            expand_ratio=2,
        ).eval()
        q = torch.randn(1, 4, height, width)
        k = torch.randn_like(q)
        v = torch.randn(1, 8, height, width)
        u = torch.randn(token_count, 1, 8)

        actual_output, local_attention = module(q, k, v, u, (height, width))
        global_attention = torch.zeros(1, 2, token_count, token_count)
        query_grid = torch.arange(token_count).reshape(height, width)
        window_index = 0
        for offset_y in range(-1, 2):
            for offset_x in range(-1, 2):
                for y in range(height):
                    for x in range(width):
                        key_y = y + offset_y
                        key_x = x + offset_x
                        if 0 <= key_y < height and 0 <= key_x < width:
                            query_index = query_grid[y, x]
                            key_index = query_grid[key_y, key_x]
                            global_attention[:, :, query_index, key_index] = (
                                local_attention[:, :, window_index, query_index]
                            )
                window_index += 1

        values = v.view(1, 2, 4, token_count)
        dense_aggregate = (
            global_attention @ values.transpose(-2, -1)
        ).permute(2, 0, 1, 3).reshape(token_count, 1, 8)
        expected_output = dense_aggregate * u
        expected_output = module.dw_conv(expected_output, (height, width))
        expected_output = module.projection(expected_output)
        torch.testing.assert_close(actual_output, expected_output, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
