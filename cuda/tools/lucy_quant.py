#!/usr/bin/env python3
"""Lucy-VQ GPU quantizer (LQ5 5.125bpw & L2D4 4.125bpw 2D Pair-256 half2-LUT)."""
import argparse, ctypes, json, math, os, struct, time
import numpy as np

def main():
    ap = argparse.ArgumentParser(description='Convert FP8 MoE safetensors to Lucy-VQ (.lvq)')
    ap.add_argument('--model-dir', required=True, help='Path to FP8 safetensors model directory')
    ap.add_argument('--out', required=True, help='Output .lvq file path')
    ap.add_argument('--profile', choices=['lq5', 'l2d4'], default='lq5')
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--lib', default=os.path.join(os.path.dirname(__file__), 'liblucy_quant.so'))
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model_dir, 'config.json')))
    tc = cfg.get('text_config', cfg)
    num_layers = int(tc['num_hidden_layers'])
    num_experts = int(tc['num_experts'])
    H = int(tc['hidden_size'])
    INTER = int(tc['moe_intermediate_size'])
    prof_id = 1 if args.profile == 'lq5' else 2
    bpg = 82 if prof_id == 1 else 66

    lib = ctypes.CDLL(args.lib)
    lib.lucy_quant_get_cb256_bytes.argtypes = [ctypes.c_void_p]
    lib.lucy_quant_fp8_tensor_gpu.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]

    idx = json.load(open(os.path.join(args.model_dir, 'model.safetensors.index.json')))['weight_map']
    shards, hdrs = {}, {}
    for fn in set(idx.values()):
        f = open(os.path.join(args.model_dir, fn), 'rb')
        hl = struct.unpack('<Q', f.read(8))[0]
        hdrs[fn] = json.loads(f.read(hl))
        shards[fn] = (f, 8 + hl)

    def read_raw(k):
        fn = idx[k]; f, base = shards[fn]
        s, e = hdrs[fn][k]['data_offsets']
        f.seek(base + s); return f.read(e - s)

    cb_bytes = b''
    if prof_id == 2:
        cb = (ctypes.c_uint8 * 1024)(); lib.lucy_quant_get_cb256_bytes(cb)
        cb_bytes = bytes(cb)

    hdr = bytearray(4096)
    struct.pack_into('<8s10I', hdr, 0,
        b'LUCYVQ01', 1, prof_id, num_layers, num_experts, H, INTER, 128, 64, bpg, len(cb_bytes))
    if cb_bytes: hdr[256:256+len(cb_bytes)] = cb_bytes

    fp8_buf = np.empty((num_experts, INTER * H), dtype=np.uint8)
    sc_buf = np.empty((num_experts, (INTER // 128) * (H // 128)), dtype=np.float32)
    out_buf = np.empty((num_experts * (INTER * H // 128) * bpg,), dtype=np.uint8)
    tot_sig, tot_err, t0 = 0.0, 0.0, time.time()

    with open(args.out, 'wb') as fout:
        fout.write(hdr)
        for l in range(num_layers):
            for proj, N, K in [('gate_proj', INTER, H), ('up_proj', INTER, H), ('down_proj', H, INTER)]:
                for e in range(num_experts):
                    k = f'model.language_model.layers.{l}.mlp.experts.{e}.{proj}.weight'
                    fp8_buf[e] = np.frombuffer(read_raw(k), dtype=np.uint8)
                    sc_buf[e] = np.frombuffer(read_raw(k + '_scale_inv'), dtype=np.float32)
                s_v, e_v = ctypes.c_double(), ctypes.c_double()
                rc = lib.lucy_quant_fp8_tensor_gpu(
                    args.device, prof_id, fp8_buf.ctypes.data, sc_buf.ctypes.data, out_buf.ctypes.data,
                    num_experts, N, K, ctypes.byref(s_v), ctypes.byref(e_v))
                assert rc == 0
                fout.write(out_buf.data)
                tot_sig += s_v.value; tot_err += e_v.value
            if l in (0, num_layers // 2, num_layers - 1):
                db = 10.0 * math.log10(tot_sig / max(tot_err, 1e-30))
                print(f'Layer {l+1}/{num_layers} ({time.time()-t0:.1f}s) | cum W-SQNR={db:.2f}dB', flush=True)
    for f, _ in shards.values(): f.close()
    print(f'Done: {args.out} | Global W-SQNR={10.0*math.log10(tot_sig/max(tot_err,1e-30)):.3f}dB')

if __name__ == '__main__':
    main()
