"""Job 11. Qwen3-VL text decoder with true stream positions and DeepStack features."""

import copy, math, os, time
import numpy as np
import torch
from final_common import JOBS, OVO
from final_store import Store


def dims(w, h):
    # Same token-count and aspect-ratio selection as m38lib.dims.
    _, _, hh, ww = min(
        (abs(math.log((x / y) / (w / h))), -x * y, y, x)
        for y in range(1, 64)
        for x in range(1, 64)
        if 98 <= x * y <= 112
    )
    return ww * 32, hh * 32


def grouped_mass(q, k, scale):
    # Reconstruct causal attention after Q/K normalization and multimodal RoPE.
    # Queries [1,QH,L,D] and cache [1,KVH,N,D] include the incoming chunk.
    _, h, n, d = k.shape
    l = q.shape[-2]
    logits = q[0].reshape(h, -1, d).float() @ k[0].float().transpose(-1, -2)
    logits = logits.view(h, -1, l, n).mul_(scale)
    logits.masked_fill_(
        torch.ones(l, n, dtype=torch.bool, device=k.device).triu(n - l + 1), -torch.inf
    )
    return logits.softmax(-1).sum((1, 2))


def capture(mod, args, kw, out):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    x = kw["hidden_states"]
    q = mod.q_norm(mod.q_proj(x).view(*x.shape[:-1], -1, mod.head_dim)).transpose(1, 2)
    q, _ = apply_rotary_pos_emb(q, q, *kw["position_embeddings"])
    k = kw["past_key_values"].layers[mod.layer_idx].keys
    return grouped_mass(q, k, mod.scaling)


def gather_cache(cache, i, cols):
    layer = cache.layers[i]
    for name in ("keys", "values"):
        x = getattr(layer, name)
        setattr(
            layer,
            name,
            x.gather(2, cols[None, :, :, None].expand(1, -1, -1, x.size(-1))),
        )


def stream(lm, prefix, chunks, policy, seed, smoke=False, budget=8192, window=1024):
    from transformers import DynamicCache

    cache = DynamicCache(config=lm.config)
    lm(input_ids=prefix, past_key_values=cache, use_cache=True)
    layers = range(len(lm.layers))
    store = Store(
        policy,
        prefix.size(1),
        layers,
        lm.config.num_key_value_heads,
        prefix.device,
        budget,
        window,
        seed,
    )
    votes = {}

    def hook(mod, args, kw, out):
        votes[mod.layer_idx] = [capture(mod, args, kw, out)]

    handles = []
    if policy not in ("rand", "recent"):
        handles = [
            layer.self_attn.register_forward_hook(hook, with_kwargs=True)
            for layer in lm.layers
        ]
    try:
        for step, (ids, pos, mask, features) in enumerate(chunks):
            votes.clear()
            embeds = lm.embed_tokens(ids)
            pooled, *deep = features.to(embeds.device).unbind(0)
            embeds[mask] = pooled
            lm(
                inputs_embeds=embeds,
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
                visual_pos_masks=mask,
                deepstack_visual_embeds=deep,
            )
            size = store.step(
                ids.size(1), votes, lambda i, c: gather_cache(cache, i, c)
            )
            assert size <= budget and all(
                cache.layers[i].keys.size(2) == size for i in layers
            )
            if smoke and step == 0:
                assert size == store.end
    finally:
        for h in handles:
            h.remove()
    return cache, store


def suffix_scores(model, cache, sid, next_pos, letters):
    n = cache.get_seq_length()
    positions = (
        (next_pos + torch.arange(sid.size(1), device=sid.device))
        .view(1, 1, -1)
        .expand(3, 1, -1)
    )
    try:
        h = model.model.language_model(
            input_ids=sid, position_ids=positions, past_key_values=cache, use_cache=True
        ).last_hidden_state[0, -1]
        logits = model.lm_head(h).float()
        return [torch.logsumexp(logits[ix], 0).item() for ix in letters]
    finally:
        cache.crop(n)


class QwenVL:
    def __init__(self):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        path = os.environ["QWEN_VL_MODEL"]
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="cuda",
        ).eval()
        self.lm = self.model.model.language_model
        assert len(self.lm.layers) == 36 and self.lm.config.num_key_value_heads == 8
        self.tok = self.proc.tokenizer
        self.letters = [
            sorted(
                {self.tok.encode(s + c, add_special_tokens=False)[0] for s in ("", " ")}
            )
            for c in "ABCD"
        ]
        content = [
            dict(
                type="text",
                text="The following is a video stream, shown in time order.",
            ),
            dict(type="video"),
            dict(type="text", text="@@Q@@"),
        ]
        chat = self.proc.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
        )
        before, self.post = chat.split("@@Q@@")
        self.marker = "<|vision_start|><|video_pad|><|vision_end|>"
        assert before.endswith(self.marker)
        self.prefix = self.tokens(before[: -len(self.marker)])

    def tokens(self, s):
        return self.tok(
            s, add_special_tokens=False, return_tensors="pt"
        ).input_ids.cuda()

    def prepare(self, q, smoke):
        from decord import VideoReader, cpu
        from transformers.video_utils import VideoMetadata

        w, h = dims(q["w"], q["h"])
        vr = VideoReader(q["video"], ctx=cpu(0), width=w, height=h)
        fps = vr.get_avg_fps()
        n = int(q["realtime"] + 0.500001)
        if smoke:
            n = min(n, 180)
        chunks = []
        offset = self.prefix.size(1)
        for begin in range(0, n, 24):
            ks = range(begin, min(n, begin + 24))
            fr = vr.get_batch(
                [min(len(vr) - 1, round(fps * (k + d))) for k in ks for d in (0, 0.5)]
            ).asnumpy()
            meta = [
                VideoMetadata(
                    total_num_frames=2 * n + 1,
                    fps=2.0,
                    frames_indices=[2 * k, 2 * k + 1],
                    duration=n + 0.5,
                    video_backend="decord",
                )
                for k in ks
            ]
            batch = self.proc(
                text=[self.marker * len(ks)],
                videos=list(np.split(fr, len(ks))),
                video_metadata=meta,
                do_sample_frames=False,
                size={"shortest_edge": 4096, "longest_edge": 400000000},
                return_tensors="pt",
            )
            grid = batch.video_grid_thw
            assert len(grid) == len(ks) and (grid[:, 0] == 1).all()
            pos, _ = self.model.model.get_rope_index(
                batch.input_ids, batch.mm_token_type_ids, video_grid_thw=grid
            )
            pos += offset
            offset = int(pos.max()) + 1
            feats = self.model.model.get_video_features(
                batch.pixel_values_videos.cuda(), grid.cuda(), return_dict=True
            )
            packed = torch.stack(
                [torch.cat(feats.pooler_output), *feats.deepstack_features]
            ).cpu()
            ends = (
                (batch.input_ids[0] == self.model.config.vision_end_token_id)
                .nonzero()
                .flatten()
                .tolist()
            )
            assert len(ends) == len(ks) and ends[-1] + 1 == batch.input_ids.size(1)
            a = b = 0
            for end in ends:
                ids = batch.input_ids[:, a : end + 1].cuda()
                mask = ids == self.model.config.video_token_id
                count = int(mask.sum())
                assert 98 <= count <= 112
                chunks.append(
                    (ids, pos[:, :, a : end + 1].cuda(), mask, packed[:, b : b + count])
                )
                a = end + 1
                b += count
            assert b == packed.size(1)
        return chunks, offset

    def _compare(self, lm, short, *, exact):
        # Compare against one native prefill, with the same multimodal positions.
        ids = torch.cat([self.prefix] + [x[0] for x in short], 1)
        pos = torch.cat(
            [
                torch.arange(self.prefix.size(1), device=ids.device)
                .view(1, 1, -1)
                .expand(3, 1, -1)
            ]
            + [x[1] for x in short],
            2,
        )
        mask = ids == self.model.config.video_token_id
        embeds = lm.embed_tokens(ids)
        pooled, *deep = torch.cat([x[3] for x in short], 1).to(embeds).unbind(0)
        embeds[mask] = pooled
        ref = lm(
            inputs_embeds=embeds,
            position_ids=pos,
            visual_pos_masks=mask,
            deepstack_visual_embeds=deep,
            use_cache=True,
        ).past_key_values
        cached, store = stream(lm, self.prefix, short, "base", 0, True)
        assert not store.evictions and cached.get_seq_length() == ids.size(1)
        if exact:
            # Native chunked control: same matrix shapes, no scoring or Store.
            from transformers import DynamicCache

            native = DynamicCache(config=lm.config)
            lm(input_ids=self.prefix, past_key_values=native, use_cache=True)
            for tokens, positions, visual, features in short:
                x = lm.embed_tokens(tokens)
                pooled, *extra = features.to(x).unbind(0)
                x[visual] = pooled
                lm(
                    inputs_embeds=x,
                    position_ids=positions,
                    past_key_values=native,
                    use_cache=True,
                    visual_pos_masks=visual,
                    deepstack_visual_embeds=extra,
                )
        diffs = []
        for i, (a, b) in enumerate(zip(ref.layers, cached.layers, strict=True)):
            for k in ("keys", "values"):
                tensor = getattr(b, k)
                if exact:
                    assert torch.equal(getattr(native.layers[i], k), tensor), (
                        "chunked KV mismatch",
                        i,
                        k,
                    )
                x, y = getattr(a, k).float(), tensor.float()
                assert x.shape == y.shape
                error = float((x - y).norm() / x.norm().clamp_min(1e-8))
                assert math.isfinite(error), (i, k, error)
                diffs.append(error)
        return max(diffs)

    def verify(self, chunks):
        short = chunks[:3]
        assert len(short) == 3
        native_error = self._compare(self.lm, short, exact=True)
        print(
            "Job 11 exact native chunked parity passed, production prefill max relative L2",
            native_error,
            flush=True,
        )
        # BF16 prefill vs chunks changes GEMM shapes and FA2 reductions.
        # Recheck the same input in FP32 without touching the production model.
        backend = self.lm.config._attn_implementation
        dtype = self.lm.embed_tokens.weight.dtype
        fp = copy.deepcopy(self.lm).float()
        fp.set_attn_implementation("sdpa")
        assert fp.config._attn_implementation == "sdpa"
        assert (
            self.lm.config._attn_implementation == backend
            and self.lm.embed_tokens.weight.dtype == dtype
        )
        fp_chunks = [(i, p, m, f.float()) for i, p, m, f in short]
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            fp_error = self._compare(fp, fp_chunks, exact=False)
        finally:
            torch.set_float32_matmul_precision(precision)
        print("Job 11 FP32 SDPA prefill max relative L2", fp_error, flush=True)
        assert fp_error < 1e-4, ("FP32 parity", fp_error)
        assert native_error < 0.15, ("production prefill drift", native_error)
        return dict(production=native_error, fp32_sdpa=fp_error, chunked_exact=True)

    def run(self, v, qs, smoke):
        chunks, offset = self.prepare(qs[0], smoke)
        check = self.verify(chunks) if smoke else None
        seed = int(
            __import__("json").loads((OVO / "r47_seed_index.json").read_text())[v]
        )
        out = {}
        for p in JOBS["11"][2]:
            t = time.monotonic()
            cache, store = stream(self.lm, self.prefix, chunks, p, seed, smoke)
            answers = []
            for q in qs:
                scores = []
                for k in range(4):
                    opts = q["options"][k:] + q["options"][:k]
                    text = (
                        "\n"
                        + q["question"]
                        + "\n"
                        + "\n".join(f"{c}. {s}" for c, s in zip("ABCD", opts))
                        + "\nAnswer with the option's letter from the given choices directly."
                        + self.post
                    )
                    scores.append(
                        suffix_scores(
                            self.model, cache, self.tokens(text), offset, self.letters
                        )
                    )
                answers.append(dict(id=q["id"], gt=q["gt"], logits=scores))
            out[p] = dict(
                answers={"end": answers},
                seconds=time.monotonic() - t,
                **store.summary(),
            )
            del cache, store
        return dict(
            chunks=len(chunks),
            seed=seed,
            policies=out,
            decoder_relative_error=check,
            store_layers=list(range(36)),
        )
