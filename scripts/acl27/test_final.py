"""CPU contract tests. Run with PYTHONPATH and STREAMMEM_ROOT set to the repo root."""

import json, os, tempfile, ast
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
import final_common as c
import final_vl, final_gemma, stimuli
from final_store import Store


def parts():
    old = c.OVO
    with tempfile.TemporaryDirectory() as root:
        base = Path(root) / "data"
        (base / "videomme").mkdir(parents=True)
        fake = base / "videomme/vmme_stream.jsonl"
        fake.write_text(
            "".join(
                json.dumps(
                    dict(
                        video_rel=str(i // 3),
                        id=i,
                        options=list("ABCD"),
                        gt=1,
                        realtime=i // 3 + 11,
                    )
                )
                + "\n"
                for i in range(2700)
            )
        )
        c.OVO = Path(root)
        c.paths.LVB_QFILE = str(
            c.ROOT / "experiments/ovo_bench/question_files/lvb_full_stream.template.jsonl"
        )
        for job, (_, count, policies) in c.JOBS.items():
            seen = [k for p in range(count) for k in c.split(job, "main", p)[0]]
            assert len(seen) == len(set(seen)) == {"12": 900, "9c": 30}.get(job, 103)
            assert len(c.split(job, "smoke", 0)[0]) == 1
            try:
                c.split(job, "main", count)
            except AssertionError:
                pass
            else:
                raise AssertionError("out-of-range part accepted")
        c.OVO = old
    for k in (0, 1, 33):
        a, x = stimuli.frame_pairs(k, 5)
        b, y = stimuli.frame_pairs(k, 5, reverse=True)
        assert np.array_equal(x[:16], y[:16]) and not np.array_equal(x[16:], y[16:])
        assert a.pop("activity") != b.pop("activity") and a == b


def store_contract():
    for policy in ["base", "sum", "rescore", "arrival", "rand", "recent"]:
        s = Store(policy, 1, [0], 1, "cpu", budget=7, window=2)
        for k in range(8):
            w = torch.arange(min(7, 1 + k * 2) + 2).view(1, -1).float()
            n = s.step(2, {0: [w]}, lambda i, cols: None)
            assert n == min(7, 3 + 2 * k)
            if k == 2:
                assert s.old[0].tolist()[0][:2] == dict(
                    base=[1, 2],
                    sum=[2, 4],
                    rescore=[1, 2],
                    arrival=[1, 2],
                    recent=[1, 2],
                ).get(policy, s.old[0].tolist()[0][:2])
        assert sum(s.summary()["age"]["retained"]) == 4
        if policy == "recent":
            assert s.ids[0].tolist() == [[11, 12, 13, 14]]
    # Check the exact selection of gemma1.py on synthetic reader attention including shared KV.
    src = (c.OVO / "gemma1.py").read_text()
    stream = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "stream"
    )

    class Cache:
        def __init__(self, *args):
            self.n = {0: 0, 1: 0}
            self.bk = {i: torch.empty(1, 2, 0, 1) for i in self.n}

        def prune_sliding(self):
            pass

        def gather(self, i, cols):
            self.bk[i] = self.bk[i].gather(2, cols[None, :, :, None])
            self.n[i] = cols.size(1)

    cap = {}

    def fwd(ids, f, a, C):
        for i in C.n:
            C.n[i] += len(ids)
            C.bk[i] = torch.cat(
                [
                    C.bk[i],
                    torch.arange(a, a + len(ids)).view(1, 1, -1, 1).expand(1, 2, -1, 1),
                ],
                2,
            )
        if cap.get("on"):
            cap["W"] = {
                r: torch.rand(1, 4, len(ids), C.n[0]).bfloat16() for r in range(3)
            }

    env = dict(
        torch=torch,
        PRE=[0, 1],
        GC=Cache,
        OWN_G=[0, 1],
        READERS={0: [0], 1: [1, 2]},
        WN=1024,
        NH=4,
        CAP=cap,
        DEV="cpu",
        fwd=fwd,
    )
    exec(compile(ast.Module(body=[stream], type_ignores=[]), "gemma1", "exec"), env)
    ids = [list(range(100 + i % 3)) for i in range(85)]
    torch.manual_seed(8)
    expected = env["stream"](ids, ids, "ours", 8192)[0]
    torch.manual_seed(8)
    actual, s = final_gemma.streamed(SimpleNamespace(**env), ids, ids, "base")
    for i in actual.n:
        assert torch.equal(expected.bk[i], actual.bk[i])


def tiny_vl():
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextModel,
        Qwen3VLTextConfig,
    )

    cfg = Qwen3VLTextConfig(
        vocab_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=64,
        head_dim=16,
        intermediate_size=128,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 3, 3],
            "mrope_interleaved": True,
        },
    )
    torch.manual_seed(10)
    lm = Qwen3VLTextModel(cfg).eval()
    prefix = torch.tensor([[2, 3]])
    chunks = []
    for i in range(9):
        ids = torch.tensor([[4, 5, 5, 6]])
        pos = torch.arange(i * 4 + 2, i * 4 + 6).view(1, 1, 4).expand(3, 1, -1)
        chunks.append((ids, pos, ids == 5, torch.randn(4, 2, 64)))
    probe = final_vl.QwenVL.__new__(final_vl.QwenVL)
    probe.lm = lm
    probe.prefix = prefix
    probe.model = SimpleNamespace(config=SimpleNamespace(video_token_id=5))
    before = (
        lm.config._attn_implementation,
        lm.embed_tokens.weight.dtype,
        torch.get_float32_matmul_precision(),
    )
    metrics = probe.verify(chunks)
    assert metrics["chunked_exact"] and metrics["fp32_sdpa"] < 1e-4
    assert before == (
        lm.config._attn_implementation,
        lm.embed_tokens.weight.dtype,
        torch.get_float32_matmul_precision(),
    )
    import copy
    from unittest.mock import patch

    probe.lm = copy.deepcopy(lm).bfloat16()
    probe.lm.set_attn_implementation("eager")
    bf_chunks = [(i, p, m, f.bfloat16()) for i, p, m, f in chunks]
    assert probe.verify(bf_chunks)["chunked_exact"]
    assert probe.lm.config._attn_implementation == "eager"
    assert probe.lm.embed_tokens.weight.dtype == torch.bfloat16
    probe.lm = lm
    for values in [(0.09817, 8.14e-6), (0.09817, 0.001), (0.2, 8.14e-6)]:
        with patch.object(probe, "_compare", side_effect=values):
            try:
                probe.verify(chunks)
            except AssertionError:
                assert values[0] >= 0.15 or values[1] >= 1e-4
            else:
                assert values[0] < 0.15 and values[1] < 1e-4

    def corrupt(*a, **kw):
        cache, store = original(*a, **kw)
        cache.layers[-1].values[0, 0, 0, 0] += 1
        return cache, store

    original = final_vl.stream
    with patch.object(final_vl, "stream", corrupt):
        try:
            probe.verify(chunks)
        except AssertionError as e:
            assert "chunked KV mismatch" in str(e)
        else:
            raise AssertionError("corrupt streamed cache accepted")
    ref = lm(input_ids=prefix, use_cache=True).past_key_values
    for ids, pos, mask, features in chunks[:2]:
        e = lm.embed_tokens(ids)
        e[mask] = features[0]
        lm(
            inputs_embeds=e,
            position_ids=pos,
            past_key_values=ref,
            use_cache=True,
            visual_pos_masks=mask,
            deepstack_visual_embeds=list(features[1:]),
        )
    for p in c.JOBS["11"][2]:
        cache, s = final_vl.stream(lm, prefix, chunks[:2], p, 1, budget=14, window=4)
        for a, b in zip(cache.layers, ref.layers):
            assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
        cache, s = final_vl.stream(lm, prefix, chunks, p, 1, budget=14, window=4)
        assert s.evictions and cache.get_seq_length() == 14
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=lm), lm_head=torch.nn.Linear(64, 64)
        )

        def score():
            return final_vl.suffix_scores(
                model, cache, prefix, 38, [[1], [2], [3], [4]]
            )

        assert score() == score() and cache.get_seq_length() == 14
    q = torch.randn(1, 4, 3, 8)
    k = torch.randn(1, 2, 7, 8)
    r = (
        (q @ k.repeat_interleave(2, 1).transpose(-1, -2))
        .masked_fill(torch.ones(3, 7, dtype=torch.bool).triu(5), -torch.inf)
        .softmax(-1)
    )
    torch.testing.assert_close(
        final_vl.grouped_mass(q, k, 1), r.view(2, 2, 3, 7).sum((1, 2))
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with torch.no_grad():
        parts()
        store_contract()
        tiny_vl()
    print(
        "PASS partitions, reversed stimuli, Gemma parity, causal grouped attention, Qwen3-VL eviction and QA isolation"
    )
