"""Truck: 입력 뷰 수에 따른 feed-forward GS 품질과 VRAM. COLMAP 포즈 입력과 pose-free를 모두 잰다."""
import gc, json, os, time
from gs_eval_common import *

COLMAP_DIR = "/workspace/data/tandt/truck"
OUT = "/workspace/results/view_scaling_eval_fixed"
PROCESS_RES = 480
CONTEXT_COUNTS = [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 180, 219]

os.makedirs(OUT, exist_ok=True)
files, extr, intr = load_scene(COLMAP_DIR)
test, pool = split(len(files))
pick = lambda idx: [files[i] for i in idx]
print(f"total {len(files)} | test {len(test)} (fixed) | pool {len(pool)}")

model, ev = GSModel(), Evaluator()
results = []
for posed in (False, True):
    for V in CONTEXT_COUNTS:
        ctx = uniform(pool, V)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        row = {"context_views": V, "posed": posed}
        g = None
        try:
            t0 = time.time()
            g, cam, K, hw = model.infer(pick(ctx), *((extr[ctx], intr[ctx]) if posed else ()),
                                        process_res=PROCESS_RES)
            torch.cuda.synchronize()
            dt = time.time() - t0
            p, s, l = ev(g, apply_sim3(extr[test], fit_sim3(extr[ctx], cam)), K, hw, pick(test))
            row.update(H=hw[0], W=hw[1], n_gaussians=g.means.shape[1],
                       peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                       infer_time_s=round(dt, 2), PSNR=round(p, 3), SSIM=round(s, 4),
                       LPIPS=round(l, 4), status="ok")
        except torch.cuda.OutOfMemoryError:
            row["status"] = "OOM"
            row["gpu_used_by_others_gb"] = round(
                (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
                 - torch.cuda.memory_reserved()) / 1e9, 2)
        del g
        results.append(row)
        print(row, flush=True)
        json.dump(results, open(f"{OUT}/results.json", "w"), indent=2)
