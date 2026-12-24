"""Port the contiguous mixed-batch slices onto vllm-ascend v0.30.0.post2 for an A3 run."""

import pathlib

root = pathlib.Path("/root/va/vllm-ascend-src/vllm_ascend/ops")


def patch(path, replacements):
    text = path.read_text()
    for old, new in replacements:
        count = text.count(old)
        assert count == 1, (path.name, count, old[:70])
        text = text.replace(old, new)
    path.write_text(text)
    print("patched", path.name, len(replacements))


SLICE_HELPER = '''def _contiguous_spec_token_slices(m, spec_sequence_masks_cpu, num_spec_decodes):
    """Token ranges of the spec and non-spec requests when each is a contiguous block of rows."""
    num_reqs = spec_sequence_masks_cpu.numel()
    query_start_loc_cpu = m.query_start_loc_cpu
    if not 0 < num_spec_decodes < num_reqs or int(query_start_loc_cpu[-1]) != m.num_actual_tokens:
        return None, None
    if bool(spec_sequence_masks_cpu[:num_spec_decodes].all()):
        num_spec_tokens = int(query_start_loc_cpu[num_spec_decodes])
        return slice(0, num_spec_tokens), slice(num_spec_tokens, m.num_actual_tokens)
    num_non_spec_reqs = num_reqs - num_spec_decodes
    num_non_spec_tokens = int(query_start_loc_cpu[num_non_spec_reqs])
    if bool(spec_sequence_masks_cpu[num_non_spec_reqs:].all()):
        return slice(num_non_spec_tokens, m.num_actual_tokens), slice(0, num_non_spec_tokens)
    return None, None


def _stable_argsort_for_npu('''

patch(
    root / "gdn_attn_builder.py",
    [
        ("def _stable_argsort_for_npu(", SLICE_HELPER),
        (
            "        if spec_sequence_masks is None:\n"
            "            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = split_decodes_and_prefills(",  # noqa: E501
            "        spec_token_slice = non_spec_token_slice = None\n"
            "        if spec_sequence_masks is None:\n"
            "            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = split_decodes_and_prefills(",  # noqa: E501
        ),
        (
            "                non_spec_token_indx = index[:num_non_spec_tokens]\n"
            "                spec_token_indx = index[num_non_spec_tokens:]\n",
            "                non_spec_token_indx = index[:num_non_spec_tokens]\n"
            "                spec_token_indx = index[num_non_spec_tokens:]\n"
            "                spec_token_slice, non_spec_token_slice = _contiguous_spec_token_slices(\n"
            "                    m, spec_sequence_masks_cpu, num_spec_decodes\n"
            "                )\n",
        ),
        (
            "            num_accepted_tokens=num_accepted_tokens,\n        )\n",
            "            num_accepted_tokens=num_accepted_tokens,\n        )\n"
            "        attn_metadata.spec_token_slice = spec_token_slice\n"
            "        attn_metadata.non_spec_token_slice = non_spec_token_slice\n",
        ),
    ],
)

ROWS_HELPER = '''_PRINTED_SLICES = set()


def _mixed_batch_rows(x, dim=0, *, rows, index):
    """Rows of a mixed batch: a view when the rows are contiguous, else a gather."""
    if rows is not None:
        return x.narrow(dim, rows.start, rows.stop - rows.start)
    return x.index_select(dim, index)


@lru_cache(maxsize=1)'''

patch(
    root / "gdn.py",
    [
        ("@lru_cache(maxsize=1)\ndef _get_fla_gdn_prefill_op():", ROWS_HELPER + "\ndef _get_fla_gdn_prefill_op():"),
        (
            "        spec_token_indx = attn_metadata.spec_token_indx\n"
            "        non_spec_token_indx = attn_metadata.non_spec_token_indx\n",
            "        spec_token_indx = attn_metadata.spec_token_indx\n"
            "        non_spec_token_indx = attn_metadata.non_spec_token_indx\n"
            "        spec_token_slice = getattr(attn_metadata, \"spec_token_slice\", None)\n"
            "        non_spec_token_slice = getattr(attn_metadata, \"non_spec_token_slice\", None)\n",
        ),
        (
            "                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)\n"
            "                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)\n",
            "                mixed_qkv_spec = _mixed_batch_rows(mixed_qkv, 0, rows=spec_token_slice, index=spec_token_indx)\n"  # noqa: E501
            "                mixed_qkv_non_spec = _mixed_batch_rows(\n"
            "                    mixed_qkv, 0, rows=non_spec_token_slice, index=non_spec_token_indx\n"
            "                )\n",
        ),
        (
            "                g_spec = g.index_select(1, spec_token_indx)\n"
            "                beta_spec = beta.index_select(1, spec_token_indx)\n"
            "                g_non_spec = g.index_select(1, non_spec_token_indx)\n"
            "                beta_non_spec = beta.index_select(1, non_spec_token_indx)\n",
            "                g_spec = _mixed_batch_rows(g, 1, rows=spec_token_slice, index=spec_token_indx)\n"
            "                beta_spec = _mixed_batch_rows(beta, 1, rows=spec_token_slice, index=spec_token_indx)\n"
            "                g_non_spec = _mixed_batch_rows(g, 1, rows=non_spec_token_slice, index=non_spec_token_indx)\n"  # noqa: E501
            "                beta_non_spec = _mixed_batch_rows(\n"
            "                    beta, 1, rows=non_spec_token_slice, index=non_spec_token_indx\n"
            "                )\n",
        ),
        (
            "        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:\n"
            "            merged_out = torch.empty(\n",
            "        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:\n"
            "            if spec_token_slice is not None:\n"
            "                if (spec_token_slice, non_spec_token_slice) not in _PRINTED_SLICES:\n"
            "                    _PRINTED_SLICES.add((spec_token_slice, non_spec_token_slice))\n"
            "                    print(\n"
            "                        f\"GDN contiguous mixed batch: spec rows {spec_token_slice}, \"\n"
            "                        f\"other rows {non_spec_token_slice}\",\n"
            "                        flush=True,\n"
            "                    )\n"
            "                core_attn_out[spec_token_slice] = core_attn_out_spec.squeeze(0)\n"
            "                core_attn_out[non_spec_token_slice] = core_attn_out_non_spec.squeeze(0)\n"
            "            else:\n"
            "                merged_out = torch.empty(\n",
        ),
    ],
)

# The gather merge moved into the else branch; indent its body one level.
text = (root / "gdn.py").read_text()
old_body = (
    "                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),\n"
    "                dtype=core_attn_out_non_spec.dtype,\n"
    "                device=core_attn_out_non_spec.device,\n"
    "            )\n"
    "            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)\n"
    "            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)\n"
    "            core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)\n"
)
new_body = "".join("    " + line if line.strip() else line for line in old_body.splitlines(keepends=True))
assert text.count(old_body) == 1, text.count(old_body)
(root / "gdn.py").write_text(text.replace(old_body, new_body))
print("reindented merge")
