"""CUDA-graph decode loop for Qwen3-TTS (qwen-tts 0.1.1), replacing HF generate().

One graph replay = one 80 ms codec frame:
    code predictor (2-token prefill + 14 decode steps, each sampled)  -> codebooks 1..15
    sum of the 16 codebook embeddings + tts_pad                      -> next talker input
    talker decode step (28 layers, static KV cache)                  -> logits
    repetition penalty / suppress / min_new_tokens / temperature / top-k sampling -> next codebook 0
Everything stays on the GPU; the host only reads the finished frame. The talker KV
cache is static (MAX_LEN positions) and attention reads only the first `bucket`
positions, with one graph captured per power-of-two bucket.

Sampling is the same as HF generate() with the qwen-tts settings (same processors in
the same order); categorical draws use the exponential-race trick
(argmax(p / Exp(1)) ~ Categorical(p)), which is what torch.multinomial does for one
sample, so the distribution is identical (the random stream is not).
The prompt embeddings are built by the library's own Qwen3TTSForConditionalGeneration
.generate() (we intercept its call to talker.generate), so prompts are byte-identical.
"""
import os
import math

import torch
import torch.nn.functional as F


class _Captured(Exception):
    pass


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rms(x, w, eps):
    dt = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(dt)


def _layer_fn(x, ln1, wqkv, qn, kn, wo, ln2, wgu, wd, cos, sin, kc, vc, idx, mask, nh, nkv, hd, eps, scale, kv_len):
    """One pre-norm Qwen3 decoder layer with a static KV cache (same math as the HF modules).
    x (1,S,D); cos/sin (S,hd); kc/vc (1,nkv,Lmax,hd); idx (S,) cache slots to write; mask (1,1,S,kv_len) bool.
    GQA without repeating K/V: the `rep` query heads of each kv group are folded into the query axis
    (head h -> kv group h // rep, as HF repeat_kv)."""
    S = x.shape[1]
    rep = nh // nkv
    h = _rms(x, ln1, eps)
    qkv = F.linear(h, wqkv)
    q, k, v = qkv.split([nh * hd, nkv * hd, nkv * hd], dim=-1)
    q = _rms(q.view(1, S, nh, hd), qn, eps).transpose(1, 2)
    k = _rms(k.view(1, S, nkv, hd), kn, eps).transpose(1, 2)
    v = v.view(1, S, nkv, hd).transpose(1, 2)
    c, s_ = cos[None, None], sin[None, None]
    q = q * c + _rotate_half(q) * s_
    k = k * c + _rotate_half(k) * s_
    kc.index_copy_(2, idx, k)
    vc.index_copy_(2, idx, v)
    K, V = kc[:, :, :kv_len], vc[:, :, :kv_len]
    qg = q.reshape(1, nkv, rep * S, hd)
    mg = mask if S == 1 else mask.repeat(1, 1, rep, 1)
    o = F.scaled_dot_product_attention(qg, K, V, attn_mask=mg, scale=scale)
    o = o.reshape(1, nh, S, hd).transpose(1, 2).reshape(1, S, nh * hd)
    x = x + F.linear(o, wo)
    h = _rms(x, ln2, eps)
    g, u = F.linear(h, wgu).chunk(2, dim=-1)
    return x + F.linear(F.silu(g) * u, wd)


class FastGenerator:
    def __init__(self, model, max_len=4096, min_bucket=256, compile=True):
        self.m = model
        self.talker = model.talker
        self.tm = self.talker.model
        self.cp = self.talker.code_predictor
        tc = model.config.talker_config
        cpc = tc.code_predictor_config
        self.dev = self.talker.device
        self.dtype = self.tm.norm.weight.dtype
        self.ngroups = tc.num_code_groups
        self.eos = tc.codec_eos_token_id
        self.vocab = tc.vocab_size
        self.max_len = max_len
        self.buckets = []
        b = min_bucket
        while b < max_len:
            self.buckets.append(b)
            b *= 2
        self.buckets.append(max_len)

        def kv(nl, nkv, hd, L):
            return (torch.zeros(nl, 1, nkv, L, hd, device=self.dev, dtype=self.dtype),
                    torch.zeros(nl, 1, nkv, L, hd, device=self.dev, dtype=self.dtype))

        self.t_hd, self.t_nkv, self.t_nh = tc.head_dim, tc.num_key_value_heads, tc.num_attention_heads
        self.c_hd, self.c_nkv, self.c_nh = cpc.head_dim, cpc.num_key_value_heads, cpc.num_attention_heads
        self.tk, self.tv = kv(tc.num_hidden_layers, self.t_nkv, self.t_hd, max_len)
        self.ck, self.cv = kv(cpc.num_hidden_layers, self.c_nkv, self.c_hd, self.ngroups + 1)

        # rope tables, computed with the modules' own rotary code (fp32 -> model dtype, as HF does)
        with torch.no_grad():
            pos = torch.arange(max_len, device=self.dev)
            x = torch.zeros(1, device=self.dev, dtype=self.dtype)
            cos, sin = self.tm.rotary_emb(x, pos.view(1, 1, -1).expand(3, 1, -1))  # (3,1,L,hd)
            # text-only: the 3 mrope components have identical positions -> section selection is a no-op
            assert torch.equal(cos[0], cos[1]) and torch.equal(cos[0], cos[2])
            self.t_cos, self.t_sin = cos[0, 0].contiguous(), sin[0, 0].contiguous()  # (L, hd)
            cpos = torch.arange(self.ngroups + 1, device=self.dev).view(1, -1)
            ccos, csin = self.cp.model.rotary_emb(x, cpos)  # (1, L, hd)
            self.c_cos, self.c_sin = ccos[0].contiguous(), csin[0].contiguous()

        # static I/O buffers for the decode graph
        D = tc.hidden_size
        self.past_hidden = torch.zeros(1, 1, D, device=self.dev, dtype=self.dtype)
        self.code0 = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)    # talker position written this step
        self.step = torch.zeros(1, dtype=torch.long, device=self.dev)   # number of code0 tokens sampled so far
        self.seen = torch.zeros(self.vocab, dtype=torch.bool, device=self.dev)
        self.pad_embed = torch.zeros(1, 1, D, device=self.dev, dtype=self.dtype)
        # text still to be fed after the prompt (dual-track streaming input / voice-clone ICL prompt):
        # decode step n (n = step - 1) adds trail[n] while n < trail_len, else pad_embed (as the HF talker does)
        self.max_trail = 512
        self.trail = torch.zeros(self.max_trail, D, device=self.dev, dtype=self.dtype)
        self.trail_len = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.frame = torch.zeros(self.ngroups, dtype=torch.long, device=self.dev)
        self.ar = torch.arange(max_len, device=self.dev)
        suppress = torch.zeros(self.vocab, dtype=torch.bool, device=self.dev)
        suppress[self.vocab - 1024:] = True
        suppress[self.eos] = False
        self.suppress = suppress
        self.graphs = {}
        self.params = None
        self._cp_idx = torch.arange(self.ngroups + 1, device=self.dev)
        self._cp_mask = (self._cp_idx[None, :] <= self._cp_idx[:, None]).view(1, 1, self.ngroups + 1, -1)
        self._prep_layers()
        self.compiled = compile
        if compile:
            import torch._dynamo as dynamo
            dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
            self._layer_c = torch.compile(_layer_fn, dynamic=False, fullgraph=True)

    # ------------------------------------------------------------------ sampling
    @staticmethod
    def _sample(logits, temperature, top_k):
        """logits: (1, V) float32 -> (1,) long. HF TemperatureLogitsWarper -> TopKLogitsWarper -> softmax -> draw."""
        logits = logits / temperature
        if top_k and top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        q = torch.empty_like(probs).exponential_(1.0)
        return torch.argmax(probs / q, dim=-1)

    def _talker_sample(self, logits):
        p = self.params
        if p["repetition_penalty"] != 1.0:
            rp = p["repetition_penalty"]
            pen = torch.where(logits < 0, logits * rp, logits / rp)
            logits = torch.where(self.seen, pen, logits)
        logits = logits.masked_fill(self.suppress, float("-inf"))
        eos_block = self.step < p["min_new_tokens"]  # (1,) bool
        logits[:, self.eos] = torch.where(eos_block, torch.full_like(logits[:, self.eos], float("-inf")),
                                          logits[:, self.eos])
        if not p["do_sample"]:
            return torch.argmax(logits, dim=-1)
        return self._sample(logits, p["temperature"], p["top_k"])

    def _cp_sample(self, logits):
        p = self.params
        if not p["subtalker_dosample"]:
            return torch.argmax(logits, dim=-1)
        return self._sample(logits, p["subtalker_temperature"], p["subtalker_top_k"])

    # ------------------------------------------------------------------ layers
    def _prep_layers(self):
        """Fuse q/k/v and gate/up projections into single matrices. The modules' weights become views
        into the fused tensors, so no extra memory is used and the HF path keeps working."""
        def fuse(mods):
            w = torch.cat([m_.weight.data for m_ in mods], 0)
            off = 0
            for m_ in mods:
                n = m_.weight.shape[0]
                m_.weight = torch.nn.Parameter(w[off:off + n], requires_grad=False)
                off += n
            return w

        def prep(layer):
            a, mlp = layer.self_attn, layer.mlp
            assert a.q_proj.bias is None and a.k_proj.bias is None and a.v_proj.bias is None
            return (layer.input_layernorm.weight, fuse([a.q_proj, a.k_proj, a.v_proj]), a.q_norm.weight,
                    a.k_norm.weight, a.o_proj.weight, layer.post_attention_layernorm.weight,
                    fuse([mlp.gate_proj, mlp.up_proj]), mlp.down_proj.weight)

        with torch.no_grad():
            self.t_w = [prep(l_) for l_ in self.tm.layers]
            self.c_w = [prep(l_) for l_ in self.cp.model.layers]
        self.t_eps = self.tm.layers[0].input_layernorm.variance_epsilon
        self.c_eps = self.cp.model.layers[0].input_layernorm.variance_epsilon
        self.t_scale = self.tm.layers[0].self_attn.scaling
        self.c_scale = self.cp.model.layers[0].self_attn.scaling

    def _talker_forward(self, x, write_idx, kv_len, mask):
        cos, sin = self.t_cos.index_select(0, write_idx), self.t_sin.index_select(0, write_idx)
        fn = self._layer_c if (self.compiled and x.shape[1] == 1) else _layer_fn
        for i, w in enumerate(self.t_w):
            x = fn(x, *w, cos, sin, self.tk[i], self.tv[i], write_idx, mask,
                   self.t_nh, self.t_nkv, self.t_hd, self.t_eps, self.t_scale, kv_len)
        return self.tm.norm(x)

    def _cp_forward(self, x, start):
        S = x.shape[1]
        idx = self._cp_idx[start:start + S]
        cos, sin = self.c_cos[start:start + S], self.c_sin[start:start + S]
        mask = self._cp_mask[:, :, start:start + S]
        fn = self._layer_c if self.compiled else _layer_fn
        L = self.ngroups + 1
        for i, w in enumerate(self.c_w):
            x = fn(x, *w, cos, sin, self.ck[i], self.cv[i], idx, mask,
                   self.c_nh, self.c_nkv, self.c_hd, self.c_eps, self.c_scale, L)
        return self.cp.model.norm(x)

    # ------------------------------------------------------------------ one frame
    def _decode_step(self, kv_len):
        """Reads past_hidden/code0/pos/step/seen; writes frame, past_hidden, code0; advances pos/step."""
        cp = self.cp
        e0 = self.tm.codec_embedding(self.code0).view(1, 1, -1)
        x = cp.small_to_mtp_projection(torch.cat((self.past_hidden, e0), dim=1))
        h = self._cp_forward(x, 0)
        c = self._cp_sample(cp.lm_head[0](h[:, -1]).float())
        codes, embs = [c], []
        for i in range(1, self.ngroups - 1):
            e = cp.model.codec_embedding[i - 1](c).view(1, 1, -1)
            embs.append(e)
            h = self._cp_forward(cp.small_to_mtp_projection(e), i + 1)
            c = self._cp_sample(cp.lm_head[i](h[:, -1]).float())
            codes.append(c)
        embs.append(cp.model.codec_embedding[self.ngroups - 2](c).view(1, 1, -1))
        n = self.step - 1
        t = self.trail.index_select(0, n.clamp(0, self.max_trail - 1)).view(1, 1, -1)
        inp = torch.cat([e0] + embs, dim=1).sum(1, keepdim=True) + torch.where((n < self.trail_len).view(1, 1, 1), t,
                                                                               self.pad_embed)
        self.frame.copy_(torch.cat([self.code0] + codes))
        mask = (self.ar[:kv_len] <= self.pos).view(1, 1, 1, kv_len)
        h = self._talker_forward(inp, self.pos, kv_len, mask=mask)
        self.past_hidden.copy_(h)
        logits = self.talker.codec_head(h[:, -1]).float()
        nxt = self._talker_sample(logits)
        self.code0.copy_(nxt)
        self.seen.index_fill_(0, nxt, True)
        self.pos.add_(1)
        self.step.add_(1)

    # ------------------------------------------------------------------ public
    def set_params(self, gen_kwargs):
        p = dict(do_sample=bool(gen_kwargs.get("do_sample", True)), top_k=int(gen_kwargs.get("top_k", 50)),
                 top_p=float(gen_kwargs.get("top_p", 1.0)), temperature=float(os.environ.get("TTS_TEMPERATURE") or gen_kwargs.get("temperature", 0.9)),
                 repetition_penalty=float(gen_kwargs.get("repetition_penalty", 1.05)),
                 subtalker_dosample=bool(gen_kwargs.get("subtalker_dosample", True)),
                 subtalker_top_k=int(gen_kwargs.get("subtalker_top_k", 50)),
                 subtalker_top_p=float(gen_kwargs.get("subtalker_top_p", 1.0)),
                 subtalker_temperature=float(os.environ.get("TTS_SUB_TEMPERATURE") or gen_kwargs.get("subtalker_temperature", 0.9)),
                 min_new_tokens=2)
        if p["top_p"] < 1.0 or p["subtalker_top_p"] < 1.0:
            raise NotImplementedError("top_p < 1 not implemented in the fast path")
        if p != self.params:
            self.params = p
            self.graphs = {}

    @torch.inference_mode()
    def capture(self):
        """Capture one decode graph per KV bucket (call after set_params)."""
        self.graphs = {}
        pool = None
        saved = [t.clone() for t in (self.past_hidden, self.code0, self.pos, self.step, self.seen)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for b in self.buckets:  # warm-up outside capture: compile every shape, cuBLAS workspaces
                for _ in range(2):
                    self.pos.fill_(0)
                    self._decode_step(b)
        torch.cuda.current_stream().wait_stream(s)
        for b in self.buckets:
            g = torch.cuda.CUDAGraph()
            self.pos.fill_(0)
            with torch.cuda.graph(g, pool=pool):
                self._decode_step(b)
            pool = g.pool()
            self.graphs[b] = g
        for t, v in zip((self.past_hidden, self.code0, self.pos, self.step, self.seen), saved):
            t.copy_(v)
        torch.cuda.synchronize()

    def build_prompt(self, **generate_kwargs):
        """Run the library's prompt construction, intercepting talker.generate()."""
        box = {}

        def grab(**kw):
            box.update(kw)
            raise _Captured()

        orig = self.talker.generate
        self.talker.generate = grab
        try:
            self.m.generate(**generate_kwargs)
        except _Captured:
            pass
        finally:
            self.talker.generate = orig
        return box

    @torch.inference_mode()
    def generate(self, max_new_tokens, **generate_kwargs):
        """Yields codec frames as GPU tensors of shape (16,) (a fresh copy each), stops at EOS."""
        box = self.build_prompt(max_new_tokens=max_new_tokens, **generate_kwargs)
        embeds = box["inputs_embeds"]
        assert embeds.shape[0] == 1 and bool(box["attention_mask"].all())
        S = embeds.shape[1]
        max_new = min(max_new_tokens, self.max_len - S)
        if max_new <= 0:
            return
        self.pad_embed.copy_(box["tts_pad_embed"].view(1, 1, -1))
        trail = box["trailing_text_hidden"][0]  # (T, D)
        if trail.shape[0] > self.max_trail:
            raise ValueError(f"trailing text too long ({trail.shape[0]} > {self.max_trail})")
        self.trail[:trail.shape[0]].copy_(trail)
        self.trail_len.fill_(trail.shape[0])
        # prefill (eager, variable length)
        idx = self.ar[:S]
        h = self._talker_forward(embeds, idx, S, (idx[None, :] <= idx[:, None]).view(1, 1, S, S))
        self.past_hidden.copy_(h[:, -1:])
        self.seen.zero_()
        self.step.zero_()
        logits = self.talker.codec_head(h[:, -1]).float()
        tok = self._talker_sample(logits)
        self.code0.copy_(tok)
        self.seen.index_fill_(0, tok, True)
        self.step.fill_(1)
        self.pos.fill_(S)
        n = 0
        tok_host = int(tok)
        # HF counts sampled code0 tokens (max_new_tokens); each frame after the first token costs one more
        while tok_host != self.eos and n < max_new - 1:
            p = S + n
            b = next(x for x in self.buckets if x > p)
            self.graphs[b].replay()
            n += 1
            frame = self.frame.clone()
            tok_host = int(self.code0)  # sync point: one per 80 ms frame
            yield frame
