"""Gate 0. Run with ComfyUI's Python, no server or GPU required."""
import importlib
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMFY = ROOT.parents[1]
sys.path[:0] = [str(COMFY), str(ROOT.parent)]
import comfy.options
comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0], "--cpu", "--disable-comfy-compiler"]
import torch
import torch.nn.functional as F
from safetensors import safe_open
import comfy.model_base as mb
import comfy.model_patcher as mp
import comfy.nested_tensor
import comfy.ops
import folder_paths
from comfy.ldm.minimax import model as h3

pack = importlib.import_module(ROOT.name)
core, tail, mathu = pack.adapter_core, pack.audio_tail, pack.math_utils
torch.set_num_threads(2)
CPU = torch.device("cpu")
CFG = dict(num_blocks=6, core_start=2, core_end=4, d_model=64, lora_rank=5, lora_alpha=5,
           recur_lora_rank=3, recur_lora_alpha=3, ram_rank=7, audio_ram_rank=4, max_loops=4)


def tiny(dtype=torch.float32, pdd_steps=1):
    dm = h3.MiniMaxH3Model(hidden_size=64, num_layers=6, num_attention_heads=4, pdd_steps=pdd_steps,
          attention_head_dim=16, ffn_hidden_size=128, token_refiner_num_layers=1,
          time_embed_dim=8, adaln_curve_grid=11, text_dim=48, rope_inv_freq_len=2,
          dtype=dtype, device=CPU, operations=comfy.ops.disable_weight_init)
    for name, p in dm.named_parameters():
        if "norm" in name:
            p.uniform_(0.85, 1.15)
        else:
            p.normal_(0, 0.055)
    dm.rope.inv_freq.copy_(torch.tensor([1., 0.04]))
    dm.adaln_t_table.normal_()
    return dm.eval().requires_grad_(False)


class Base(mb.MiniMaxH3):
    _cond_latents = staticmethod(mb.MiniMaxH3._cond_latents)

    def __init__(self, dm):
        torch.nn.Module.__init__(self)
        self.concat_keys = ()
        self.adm_channels = 0
        self.latent_shapes = None
        self.diffusion_model = dm
        self.device = CPU

    def get_dtype_inference(self):
        return self.diffusion_model.dtype

    def audio_scale(self):
        return 1.


def patcher(dm):
    return mp.ModelPatcher(Base(dm), CPU, CPU)


def layout_data():
    keys = [dict(resolved_frame_index=0, latent=torch.randn(1,24,1,4,6),
                 audio_latent=torch.randn(1,32,2,2))]
    refs = [dict(kind="image", latent_h=4, latent_w=4, latent=torch.randn(1,24,1,4,4)),
            dict(kind="audio", ref_audio_t=3, audio_latent=torch.randn(1,32,2,3))]
    return h3.PackedLayout(4, 2, 4, 6, 8, keys, refs), keys, refs


def loop_weights():
    state = {k: torch.randn(n) * 0.4 for k, n in (
        ("loop_out_alpha", (4,64)), ("audio_out_alpha", (4,)), ("reentry_mix_logits", (4,)),
        ("lora_pass_scale", (4,)), ("recur_pass_scale", (4,)), ("xsa_gate_logits", (2,)))}
    for i in (2, 3):
        for group, rank in (("core",5), ("recur",3)):
            for key, a, b in (("to_q",64,64), ("to_k",64,64), ("to_v",64,64),
                              ("to_out",64,64), ("ff_proj",64,256), ("ff_out",128,64)):
                if group == "recur" and key.startswith("ff"):
                    continue
                prefix = f"{group}_lora.branches.b{i}_{key}."
                state[prefix + "lora_a.weight"] = torch.randn(rank,a)*0.09
                state[prefix + "lora_b.weight"] = torch.randn(b,rank)*0.09
        for prefix, rank in (("",7), ("audio_",4)):
            stem = f"{prefix}ram_blocks.{i}."
            state[stem+"loop_bias"] = torch.randn(4,rank)*0.12
            state[stem+"down.weight"] = torch.randn(rank,64)*0.1
            state[stem+"up.weight"] = torch.randn(128,rank)*0.1
    return state


def pi_weights():
    state = {}
    for key, shape in {"audio_proj_out.weight": (32,64), "audio_proj_out.bias": (32,),
                       "proj_out.weight": (96,64), "proj_out.bias": (96,),
                       "norm_out.norm.weight": (64,), "norm_out.linear.weight": (128,8),
                       "norm_out.linear.bias": (128,)}.items():
        state[key] = torch.randn(shape)*0.08
    for i in range(6):
        prefix = f"transformer_blocks.{i}."
        state[prefix+"adaln_proj.linear.weight"] = torch.randn(1152,8)*0.1
        for part, a, b in (("attn.to_out.0",64,64), ("ff.net.0.proj",64,256), ("ff.net.2",128,64)):
            state[prefix+part+".lora_A.weight"] = torch.randn(64,a)*0.04
            state[prefix+part+".lora_B.weight"] = torch.randn(b,64)*0.04
    return state


def parity(label, actual, expected, limit=1e-5):
    error = (actual.float()-expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
    print(f"{label}: relative L2={float(error):.9g}, max abs={(actual-expected).abs().max().item():.9g}")
    assert error < limit, label


def header(file):
    with safe_open(file, framework="pt", device="cpu") as f:
        return {k: torch.empty(f.get_slice(k).get_shape(), device="meta") for k in f.keys()}


def reference_block(block, x, emb, rows, angles, branches=(), gate=None, cache=None, store=None):
    # Out-of-place Diffusers order, no production block/LoRA/rope/cache helpers.
    s, m, g, fs, fm, fg = [v[rows] for v in block.adaln_proj(emb)]
    norm = block.norm1(x) * (1 + m) + s
    att = block.attn

    def branch(y, name, inp):
        for state, prefix, scale in branches:
            key = prefix + name
            if key + ".lora_a.weight" in state:
                a = state[key + ".lora_a.weight"]
                b = state[key + ".lora_b.weight"]
                y = y + ((inp @ a.T) @ b.T) * scale
        return y

    def rotate(y):
        w = angles.shape[1] // 2
        part = y[:, :, :2*w]
        one, two = part.chunk(2, -1)
        ortho = torch.cat((-two, one), -1)
        rotated = part * angles.cos()[:, None] + ortho * angles.sin()[:, None]
        return torch.cat((rotated, y[:, :, 2*w:]), -1)

    q, k, v = [branch(t, "to_"+key, norm).reshape(-1,4,16)
               for t,key in zip(att.qkv_proj(norm).chunk(3,-1),"qkv")]
    q, k = rotate(att.q_norm(q)), rotate(att.k_norm(k))
    if store is not None:
        idx, layers = store
        layers.append((k[idx], v[idx]))
    if cache is not None:
        k, v = torch.cat((cache[0], k)), torch.cat((cache[1], v))
    out = F.scaled_dot_product_attention(*(t.transpose(0,1)[None] for t in (q,k,v)))[0].transpose(0,1)
    if gate is not None:
        positions, weight = gate
        mask = torch.zeros(len(x),1,1)
        mask[positions] = 1.
        dot = (out*v).sum(-1,True)
        out = out - mask * weight * dot / v.square().sum(-1,True).clamp_min(1e-6) * v
    out = out.flatten(1)
    x = x + g * branch(att.out_proj(out), "to_out", out)
    n = block.norm2(x) * (1+fm) + fs
    gate, up = block.mlp.fc1(n).chunk(2,-1)
    # Adapter B is stored in [up, gate] order.
    up, gate = branch(torch.cat((up,gate),-1), "ff_proj", n).chunk(2,-1)
    act = F.silu(gate) * up
    return x + fg * branch(block.mlp.fc2(act), "ff_out", act)


def reference_loop(dm, state, x, layout, emb, seg):
    rows = torch.cat([torch.full((b-a,), row) for a,b,row in seg])
    angles = dm.rope_freqs(layout.position_ids, CPU)
    for i in (0,1):
        x = reference_block(dm.blocks[i], x, emb, rows, angles)
    entry = x
    aud = layout.audio_pos
    rms = lambda t: (t.square().mean(-1,True) + 1e-6).sqrt()
    for r in range(3):
        if r:
            dn = cur-prev
            dn = dn/rms(dn)
            anchor = torch.lerp(entry, cur, state["reentry_mix_logits"][r].sigmoid())
            anchor = anchor * (rms(entry)/rms(anchor))
            x = anchor
        for i in (2,3):
            branches = [(state, f"core_lora.branches.b{i}_", state["lora_pass_scale"][r]*0.8)]
            gate = None
            if r:
                branches.append((state, f"recur_lora.branches.b{i}_", state["recur_pass_scale"][r]*0.8))
                for group, idx in (("ram", torch.arange(len(x))), ("audio_ram",aud)):
                    stem = f"{group}_blocks.{i}."
                    down = dn[idx] @ state[stem+"down.weight"].T
                    u = F.silu(down + state[stem+"loop_bias"][r])
                    gamma, beta = (0.5*(u @ state[stem+"up.weight"].T).tanh()).chunk(2,-1)
                    x = x.index_copy(0,idx,x[idx]*(1+gamma)+beta)
                gate = (layout.img_pos, state["xsa_gate_logits"][i-2].sigmoid())
            x = reference_block(dm.blocks[i], x, emb, rows, angles, branches, gate)
        if r == 0:
            prev, cur = entry, x
        else:
            weights = state["loop_out_alpha"][r].tanh().expand_as(x).clone()
            weights[aud] = state["audio_out_alpha"][r].tanh()
            prev, cur = cur, cur + 1.2*weights*(x-anchor)
    for i in (4,5):
        cur = reference_block(dm.blocks[i], cur, emb, rows, angles)
    return cur


def reference_audio(dm, video, audio, context, payload, sigmas):
    layout = payload["layout"]
    idx = layout.audio_pos
    other = torch.ones(layout.seq_len,dtype=torch.bool)
    other[idx] = False
    angles = dm.rope_freqs(layout.position_ids,CPU)
    tags = torch.cat([torch.full((b-a,),h3.SEG_TAG[k]) for a,b,k in layout.segments])
    tags[:4] = payload["text_token_tags"].flatten()
    target = torch.cat([torch.full((b-a,),int(k=="audio")) for a,b,k in layout.segments])
    cache, trace = [], []
    for step, (s, nxt) in enumerate(zip(sigmas,sigmas[1:])):
        # Compute fresh embeddings even on later passes, then select only the audio rows.
        full = dm._embed_and_pack(video,audio,context,layout,payload,{})
        select = idx if step else torch.arange(len(full))
        h = full[select]
        t = dm._time_embedding([1.,1.-s],CPU,torch.float32)
        for i, block in enumerate(dm.blocks):
            h = reference_block(block,h,t,(target*3+tags)[select],angles[select],
                                cache=cache[i] if step else None, store=None if step else (other,cache))
        shift, scale = dm.final_layer.adaln_proj(t)
        x = dm.final_layer.norm(h[target[select].bool()]) * (1+scale[1]) + shift[1]
        velocity = dm.final_layer.audio_out(x).reshape(2,-1,32).permute(2,0,1)[None]
        audio = audio + (s-nxt) * velocity
        trace.append(audio)
    return trace


class Gate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5070)

    def test_workflows(self):
        workflows = sorted((ROOT/"workflows").glob("*.json"))
        self.assertEqual(len(workflows),3)
        for file in workflows:
            graph = json.loads(file.read_text(encoding="utf-8"))
            nodes = {n["id"]:n for n in graph["nodes"]}
            for link,source,slot,dest,index,kind in graph["links"]:
                a,b = nodes[source]["outputs"][slot],nodes[dest]["inputs"][index]
                self.assertIn(link,a["links"])
                self.assertEqual(link,b["link"])
                self.assertEqual(kind,a["type"])
                self.assertEqual(kind,b["type"])
            print(file.name, len(nodes),len(graph["links"]))

    def test_headers(self):
        directory = Path(folder_paths.models_dir) / "minimax_h3_looped"
        required = [
            directory / "looped_adapter/looped_h3_config.json",
            directory / "looped_adapter/looped_h3_adapter.safetensors",
            directory / "pih3_step23_aligned/diffusion_pytorch_model.safetensors",
        ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            self.skipTest(f"Official 0.55 GiB Looped-H3 adapters not present yet ({len(missing)} missing); download adapters to run full 16/16 header verification.")
        cfg = json.loads(required[0].read_text())
        lo = header(required[1])
        pi = header(required[2])
        dm = h3.MiniMaxH3Model(time_embed_dim=8, adaln_curve_grid=11, device="meta",
                               operations=comfy.ops.disable_weight_init)
        _, _, blocks = core.read_loop(dm, lo, cfg)
        heads, pairs = core.read_pi(dm, pi)
        counts = len(lo), len(pi), len(blocks), len(heads), sum(map(len, pairs.values()))
        self.assertEqual(counts, (422,357,16,57,150))
        # Match each exact target path on the full Comfy schema as well.
        self.assertEqual(len(dm.blocks),50)
        for name in ("looped_adapter/looped_h3_adapter.safetensors",
                     "pih3_step23_aligned/diffusion_pytorch_model.safetensors"):
            self.assertTrue(Path(pack.resolve("minimax_h3_looped/"+name)).samefile(directory/name))
        print("headers", counts, "missing/extra/shape errors = 0")

    def test_import(self):
        self.assertEqual(len(pack.NODE_CLASS_MAPPINGS), 5)
        for name, node in pack.NODE_CLASS_MAPPINGS.items():
            self.assertTrue(node.INPUT_TYPES()["required"] and node.RETURN_TYPES)
            self.assertTrue(callable(getattr(node(), node.FUNCTION)))
            self.assertIn(name, pack.NODE_DISPLAY_NAME_MAPPINGS)
            print(name, node.RETURN_TYPES)

    def test_loop(self):
        dm, state = tiny(), loop_weights()
        layout, _, _ = layout_data()
        h = torch.randn(layout.seq_len,64)
        saved = h.clone()
        emb = torch.randn(2,8)
        seg = [(a,b,h3.SEG_TAG[k]+3*(k=="audio")) for a,b,k in layout.segments]
        expected = reference_loop(dm,state,h,layout,emb,seg)
        base = patcher(dm)
        clone = core.LoopedH3Patcher.apply(base,state,config=CFG,mlp_chunk_tokens=7,
                                           loops=3,lora_scale=0.8,alpha_mult=1.2)
        self.assertFalse(base.object_patches)
        clone.patch_model(load_weights=False)
        try:
            self.assertEqual(len(dm.blocks),6)
            self.assertIs(clone.model.get_dynamic_vram__units()[0][0], dm.blocks[2])
            actual = dm._run_blocks(h,emb,seg,layout,{})
            parity("R3",actual,expected)
            self.assertTrue(torch.equal(h,saved))
        finally:
            clone.unpatch_model()
        self.assertFalse(hasattr(base.model,"get_dynamic_vram__units"))

    def test_pi(self):
        dm, state = tiny(), pi_weights()
        base = patcher(dm)
        pristine = {k:v.clone() for k,v in dm.state_dict().items()}
        ref = tiny()
        ref.load_state_dict(pristine)
        for i, block in enumerate(ref.blocks):
            stem = f"transformer_blocks.{i}."
            block.adaln_proj.linear.weight.copy_(state[stem+"adaln_proj.linear.weight"])
            for name, mod in (("attn.to_out.0",block.attn.out_proj), ("ff.net.0.proj",block.mlp.fc1),
                              ("ff.net.2",block.mlp.fc2)):
                w = state[stem+name+".lora_B.weight"] @ state[stem+name+".lora_A.weight"]
                if "proj" in name:
                    w = w.roll(128,0)
                mod.weight.add_(w*0.75)
        for key, module in (("norm_out.linear",ref.final_layer.adaln_proj.linear),
                            ("norm_out.norm",ref.final_layer.norm), ("proj_out",ref.final_layer.video_out),
                            ("audio_proj_out",ref.final_layer.audio_out)):
            for name, p in module.named_parameters():
                p.copy_(state[key+"."+name])
        layout,_,_ = layout_data()
        x = torch.randn(layout.seq_len,64)
        seg = [(a,b,h3.SEG_TAG[k]) for a,b,k in layout.segments]
        emb = torch.randn(1,8)
        def project(net, opts):
            h = net._run_blocks(x.clone(),emb,seg,layout,opts)
            v,a = net.final_layer(h,emb,(0,5,0),(5,12,0),0,None,([1,0],[1,0]))
            return torch.cat([h.flatten(),v.flatten(),a.flatten()])
        expected = project(ref,{})
        for mode in ("residual_branch","comfy_patch"):
            clone = core.PiH3AlignedPatcher.apply(base,state,0.75,mode,7)
            self.assertFalse(base.patches or base.model_options["transformer_options"])
            clone.patch_model(device_to=CPU)
            try:
                parity(mode,project(dm,clone.model_options["transformer_options"]),expected)
            finally:
                clone.unpatch_model(device_to=CPU)
            self.assertTrue(all(torch.equal(pristine[k],v) for k,v in dm.state_dict().items()))

    def test_audio(self):
        dm = tiny()
        layout, keys, refs = layout_data()
        video, z = torch.randn(1,24,2,4,6), torch.randn(1,32,2,8)
        context = torch.randn(1,4,64)
        payload = dict(layout=layout, text_token_tags=torch.tensor([[1,0,0,1]]),
                       **mb.MiniMaxH3._cond_latents(keys,refs))
        sigmas = [mathu.shift_sigma(3/7*(4-i)/4,3.) for i in range(5)]
        audio = mathu.unpack_stage1_audio_latent(z)
        self.assertTrue(torch.equal(audio, z*(1.-sigmas[0])))
        print("carry coefficient",1-sigmas[0],"max abs vs 4/13",float((audio-z*(4/13)).abs().max()))
        ref = reference_audio(dm,video,audio,context,payload,sigmas)
        trace = []
        tail.integrate(dm,video,audio,context,payload,{},sigmas,"gpu_bf16","euler",7,
                       {"fp8":False},lambda:None,trace)
        self.assertEqual(len(trace),4)
        for i,(x,y) in enumerate(zip(trace,ref)):
            parity(f"audio {i}",x,y)
        av = {"samples":comfy.nested_tensor.NestedTensor((video,z))}
        positive = [[context,dict(minimax_token_tags=payload["text_token_tags"],
                                 minimax_keyframes=keys,minimax_refs=refs)]]
        out, info = tail.clean_audio_tail(patcher(dm),positive,av,av,steps=4,kv_mode="gpu_bf16")
        print(info)
        parity("node nested + extra_conds",out["samples"],ref[-1])

    def test_kv(self):
        layout,_,_ = layout_data()
        x = torch.randn(1,4,layout.seq_len,16)
        mask = torch.ones(layout.seq_len,dtype=torch.bool)
        mask[layout.audio_pos] = False
        for mode in ("gpu_int8","cpu_int8","cpu_fp8"):
            kv = tail.SplitKV(layout,mode,CPU)
            kv.save(x,x)
            a = x[:,:,layout.audio_pos]
            got, _ = kv.restore(0,a,a)
            self.assertTrue(torch.equal(got[:,:,:len(kv.keep)],x[:,:,kv.keep]))
            self.assertTrue(torch.equal(got[:,:,-a.shape[2]:],a))
            clean = x[:,:,kv.video]
            approx = got[:,:,len(kv.keep):mask.sum()]
            db = 20*math.log10(float(clean.norm()/(clean-approx).norm()))
            self.assertGreater(db,35)
            print(mode, "video SQNR dB",db,"protected rows",kv.keep.numel())
        big = torch.randn(1,8,8192,64)
        q,s = mathu.quantize_kv_tensor(big)
        self.assertEqual(tuple(s.shape),(1,8,1,64))
        db = 20*math.log10(float(big.norm()/(big-q.float()*s).norm()))
        print("8192-token SQNR dB",db)
        self.assertGreater(db,35)

    def test_fp16(self):
        x = torch.randn(40,5376).half()*3000
        self.assertTrue(torch.isfinite(mathu.fp32_rms(x)).all())
        y = x.view(40,42,128)
        result = mathu.apply_video_only_gated_xsa(y,y,0.4,torch.arange(10,40))
        self.assertTrue(torch.isfinite(result).all() and torch.equal(y[:10],result[:10]))
        dm = tiny(torch.float16)
        layout,keys,refs = layout_data()
        payload = dict(layout=layout,**mb.MiniMaxH3._cond_latents(keys,refs))
        video, audio = torch.randn(1,24,2,4,6), torch.randn(1,32,2,8)
        context = torch.randn(1,4,64).half()
        run = core.LoopedH3Patcher.apply(patcher(dm),loop_weights(),config=CFG)
        seg = [(a,b,h3.SEG_TAG[k]) for a,b,k in layout.segments]
        h = run.get_model_object("diffusion_model._run_blocks")(
            torch.randn(layout.seq_len,64).half(),torch.randn(1,8),seg,layout,{})
        self.assertTrue(torch.isfinite(h).all())
        for mode in ("gpu_fp8","cpu_int8","full_recompute"):
            out,q = tail.integrate(dm,video,audio,context,payload,{},[1.,0.8,0.54,0.32,0.],
                                   mode,"ab2_variable",7,{"fp8":False},lambda:None)
            self.assertTrue(torch.isfinite(out).all())
            print("fp16",mode,q,"nonfinite",int((~torch.isfinite(out)).sum()))

    def test_ab2(self):
        errors = []
        for n in (32,64,128):
            x = torch.tensor(1.)
            f = dt = None
            t = [1-mathu.shift_sigma(1-i/n,3.) for i in range(n+1)]
            for a,b in zip(t,t[1:]):
                x,f,dt = mathu.variable_ab2_step(x,x,f,b-a,dt),x,b-a
            errors.append(abs(float(x)-math.e))
        orders = [math.log2(a/b) for a,b in zip(errors,errors[1:])]
        print("AB2 errors",errors,"orders",orders)
        self.assertGreater(min(orders),1.85)

    def test_grain(self):
        x = (0.02*torch.randn(17,32,48,3)+torch.rand(1,32,48,3)).clamp(0,1)
        fn = pack.postprocess.temporal_hf_grain_stabilize_chunked
        out = fn(x,chunk_frames=3)
        diff = (out-fn(x,chunk_frames=48)).abs().max()
        print("grain",list(out.shape),float(out.min()),float(out.max()),"seam max",float(diff))
        self.assertTrue(out.shape == x.shape and out.min() >= 0 and out.max() <= 1)
        self.assertLess(float(diff),1e-6)
        self.assertFalse(torch.equal(x,out))

    def test_auto(self):
        from types import SimpleNamespace
        # 50 layers at 56 heads x 128 with 40000 video tokens.
        dm = SimpleNamespace(blocks=[SimpleNamespace(attn=SimpleNamespace(heads=56,head_dim=128))]*50,
                             hidden_size=5376)
        layout = SimpleNamespace(segments=[(0,200,"text"),(200,600,"audio"),(600,40600,"video")],
                                 seq_len=40600,audio_pos=torch.arange(200,600))
        def choose(gpu, ram, proxy, mode="auto"):
            return tail.choose_mode(mode,dict(free_vram=gpu*2**30,free_ram=ram*2**30),
                                    dm,layout,torch.float16,proxy)
        for gpu,ram,n,expected in [(80,8,4000,"gpu_bf16"),(48,8,4000,"gpu_int8"),
                (10,8,4000,"proxy_gpu_int8"),(10,40,None,"cpu_int8"),
                (3,8,4000,"proxy_recompute"),(3,8,None,"full_recompute")]:
            self.assertEqual(choose(gpu,ram,n),expected)
        with self.assertLogs(level="WARNING"):
            self.assertEqual(choose(3,8,None,"proxy_gpu_fp8"),"full_recompute")
        print("auto 6/6, missing proxy fallback OK")

    def test_pdd(self):
        model = patcher(tiny(pdd_steps=4))
        positive = [[torch.randn(1,4,64),{}]]
        video = {"samples":torch.randn(1,24,2,4,6)}
        out,_ = tail.clean_audio_tail(model,positive,video,start_mode="v2a_fresh",steps=4,
                                      kv_mode="gpu_bf16")
        self.assertEqual(tuple(out["samples"].shape),(1,32,2,8))
        self.assertTrue(torch.isfinite(out["samples"]).all())

    def test_proxy(self):
        class VAE:
            def encode(self,pixels):
                self.shape = tuple(pixels.shape)
                return torch.zeros(1,24,2,2,4)
        vae = VAE()
        video = torch.randn(1,24,2,4,8)
        saved = video.clone()
        model = patcher(tiny())
        _, keys, refs = layout_data()
        positive = [[torch.randn(1,4,48),dict(minimax_keyframes=keys,minimax_refs=refs)]]
        params = dict(model=model,positive=positive,video_latent={"samples":video},
                      video_images=torch.rand(5,64,128,3),video_vae=vae,start_mode="v2a_fresh",
                      steps=3,proxy_short_edge=32,seed=99)
        for mode in ("proxy_gpu_int8","proxy_recompute"):
            one, info = tail.clean_audio_tail(**params,kv_mode=mode)
            two, _ = tail.clean_audio_tail(**params,kv_mode=mode)
            self.assertTrue(torch.equal(one["samples"],two["samples"]))
            self.assertEqual(one["samples"].shape,(1,32,2,8))
            self.assertTrue(torch.equal(saved,video))
            self.assertEqual(vae.shape,(5,32,64,3))
            print(mode,"fresh deterministic; source unchanged")

    def test_precision(self):
        dm = tiny()
        layer = dm.blocks[1].mlp.fc1
        layer._full_precision_mm = False
        with self.assertRaises(ArithmeticError):
            with mathu.full_precision_mm_context(dm,True):
                self.assertTrue(layer._full_precision_mm)
                raise ArithmeticError()
        self.assertFalse(layer._full_precision_mm)
        profile = mathu.detect_hardware_profile(CPU)
        self.assertFalse(profile["fp8"])
        self.assertTrue(profile["free_ram"] >= 0)
        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            empty = torch.zeros((1,4,7,16),dtype=dtype)
            for mode in ("int8","fp8","native"):
                q,s = mathu.quantize_kv_tensor(empty,mode)
                self.assertTrue(torch.equal(empty,mathu.dequantize_kv_tensor(q,s,dtype)))
        print("precision restored + 9 zero KV cases")

    def test_ablation(self):
        dm = tiny()
        layout,_,_ = layout_data()
        x = torch.randn(layout.seq_len,64)
        emb = torch.randn(1,8)
        seg = [(a,b,h3.SEG_TAG[k]) for a,b,k in layout.segments]
        state = loop_weights()
        def run(mode, weights, loops=3):
            clone = core.LoopedH3Patcher.apply(patcher(dm),weights,config=CFG,loops=loops,ablation_mode=mode)
            return clone.get_model_object("diffusion_model._run_blocks")(x,emb,seg,layout,{})
        self.assertTrue(torch.equal(run("core_lora_only",state),run("full",state,1)))
        self.assertTrue(torch.equal(run("fixed_gate_no_lora",state),
                                    run("fixed_gate_no_lora",{k:v*0 for k,v in state.items()})))
        sig = pack.nodes.MiniMaxH3LoopedSigmas().execute()
        self.assertTrue(torch.equal(sig[0],torch.cat((sig[1],sig[2][1:]))))
        print("ablations and schedule",sig[0].tolist())

    def test_zero(self):
        dm = tiny()
        layout, _, _ = layout_data()
        h = torch.randn(layout.seq_len,64)
        emb = torch.randn(2,8)
        seg = [(a,b,h3.SEG_TAG[k]) for a,b,k in layout.segments]
        expected = dm._run_blocks(h.clone(), emb, seg, layout, {})
        patch = core.LoopedH3Patcher.apply(patcher(dm), {k: v*0 for k,v in loop_weights().items()},
                                          config=CFG, loops=1)
        actual = patch.get_model_object("diffusion_model._run_blocks")(h,emb,seg,layout,{})
        parity("zero R1", actual, expected, 1e-6)
        self.assertLess((actual-expected).abs().max().item(), 1e-6)


if __name__ == "__main__":
    with torch.inference_mode():
        unittest.main(argv=["gate"], verbosity=2)
