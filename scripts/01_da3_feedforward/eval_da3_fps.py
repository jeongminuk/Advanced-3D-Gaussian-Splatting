"""Truck, FPS 12장, COLMAP 포즈 입력 (DA3 논문 NVS 평가와 비슷한 설정)"""
import json, os
from gs_eval_common import *

COLMAP_DIR = "/workspace/data/tandt/truck"
OUT        = "/workspace/results/eval_da3_fps_fixed"
N_CTX, PROCESS_RES = 12, 480
POSED   = True          # True: COLMAP 포즈 입력, False: pose-free
SAMPLER = "fps"     # "uniform" | "fps"

os.makedirs(OUT, exist_ok=True)
files, extr, intr = load_scene(COLMAP_DIR)
test, pool = split(len(files))
ctx = fps(pool, extr, N_CTX) if SAMPLER == "fps" else uniform(pool, N_CTX)
print(f"total {len(files)} | test {len(test)} | context {sorted(ctx.tolist())}")

model, ev = GSModel(), Evaluator()
pick = lambda idx: [files[i] for i in idx]
g, cam, K, hw = model.infer(pick(ctx), *((extr[ctx], intr[ctx]) if POSED else ()), process_res=PROCESS_RES)
sim3 = fit_sim3(extr[ctx], cam)                    # COLMAP -> Gaussian 좌표계

res = {"scene": os.path.basename(COLMAP_DIR), "context_views": N_CTX, "sampler": SAMPLER,
       "posed": POSED, "H": hw[0], "W": hw[1], "n_gaussians": g.means.shape[1]}
for tag, idx in (("context", ctx), ("test", test)):
    p, s, l = ev(g, apply_sim3(extr[idx], sim3), K, hw, pick(idx), save=f"{OUT}/{tag}")
    res[tag] = {"PSNR": round(p, 3), "SSIM": round(s, 4), "LPIPS": round(l, 4)}
    print(f"{tag:8s} PSNR {p:.3f}  SSIM {s:.4f}  LPIPS {l:.4f}")
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
