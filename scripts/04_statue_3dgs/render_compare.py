"""(gsplat 컨테이너, gsplat/examples에서 실행) 여러 모델을 같은 카메라 경로로 천천히 렌더링한 비교 영상.

첫 번째 모델의 카메라를 보간해 경로를 만들고, 같은 이름의 카메라로 구한 Sim(3)로
다른 모델의 좌표계에 옮긴다. 그래서 모든 칸이 매 프레임 같은 시점을 보여준다.

python render_compare.py OUT.mp4 SECONDS PANEL_W "라벨=데이터폴더=결과폴더" ...   (--frames DIR: 칸별 원본 프레임 영상도 저장)
"""
import os, sys
import numpy as np, torch, torch.nn.functional as F
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, RotationSpline
sys.path.insert(0, os.getcwd())
from datasets.colmap import Parser
from gsplat.rendering import rasterization

dev, FPS = "cuda", 30
args = sys.argv[1:]
raw = args[args.index("--frames") + 1] if "--frames" in args else None
if raw: i = args.index("--frames"); del args[i:i + 2]
out, secs, pw = args[0], float(args[1]), int(args[2])
runs = [a.split("=") for a in args[3:]]


def load(data, res):
    p = Parser(data, factor=1, normalize=True, test_every=8)
    s = torch.load(f"{res}/ckpts/ckpt_29999_rank0.pt", map_location=dev, weights_only=False)["splats"]
    g = (s["means"], F.normalize(s["quats"], dim=-1), torch.exp(s["scales"]), torch.sigmoid(s["opacities"]),
         torch.cat([s["sh0"], s["shN"]], 1))
    return p, g


def sim3(A, B):
    """같은 카메라의 c2w 두 벌 A -> B"""
    a, b = A[:, :3, 3], B[:, :3, 3]
    x, y = a - a.mean(0), b - b.mean(0)
    U, _, Vt = np.linalg.svd(y.T @ x)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    s = (y * (x @ R.T)).sum() / (x ** 2).sum()
    return s, R, b.mean(0) - s * R @ a.mean(0)


M = [load(d, r) for _, d, r in runs]
ref = M[0][0]
order = np.argsort(ref.image_names)
C = ref.camtoworlds[order][5:-5]
n = int(secs * FPS)
u, uq = np.arange(len(C)), np.linspace(0, len(C) - 1, n)
pos = CubicSpline(u, gaussian_filter1d(C[:, :3, 3], 1.5, axis=0, mode="nearest"))(uq)      # 손떨림을 줄인 경로
q = Rotation.from_matrix(C[:, :3, :3]).as_quat()
for i in range(1, len(q)): q[i] *= np.sign(q[i] @ q[i - 1]) or 1
q = gaussian_filter1d(q, 1.5, axis=0, mode="nearest")
rot = RotationSpline(u, Rotation.from_quat(q))(uq).as_matrix()
Kr = ref.Ks_dict[ref.camera_ids[0]]; W, H = ref.imsize_dict[ref.camera_ids[0]]
ph = int(round(pw * H / W / 2) * 2)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(14, pw // 26)) \
    if os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") else ImageFont.load_default(max(14, pw // 26))

paths = []
for p, _ in M:
    idx = {k: i for i, k in enumerate(p.image_names)}
    common = [k for k in ref.image_names if k in idx]
    A = np.array([ref.camtoworlds[ref.image_names.index(k)] for k in common])
    B = np.array([p.camtoworlds[idx[k]] for k in common])
    s, R, t = sim3(A, B)
    E = np.tile(np.eye(4), (n, 1, 1)); E[:, :3, :3] = R @ rot; E[:, :3, 3] = s * pos @ R.T + t
    err = np.linalg.norm(s * A[:, :3, 3] @ R.T + t - B[:, :3, 3], axis=1).mean() / np.linalg.norm(np.ptp(B[:, :3, 3], 0))
    print(f"align scale {s:.4f} residual {100 * err:.3f}%  cams {len(common)}")
    paths.append(np.linalg.inv(E))

w = imageio.get_writer(out, fps=FPS, codec="libx264", quality=None, macro_block_size=2,
                       output_params=["-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
wr = [imageio.get_writer(f"{raw}/{lab.replace(' ', '_')}.mp4", fps=FPS, codec="libx264", quality=None, macro_block_size=2,
                         output_params=["-crf", "16", "-pix_fmt", "yuv420p"]) for lab, _, _ in runs] if raw else []
K = torch.tensor(Kr, dtype=torch.float32, device=dev)[None]
for f in range(n):
    tiles = []
    for j, (_, g) in enumerate(M):
        with torch.no_grad():
            im, _, _ = rasterization(*g, torch.tensor(paths[j][f], dtype=torch.float32, device=dev)[None], K, W, H,
                                     sh_degree=3, near_plane=0.01, far_plane=1e10, packed=False, rasterize_mode="classic")
        a = (im[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        if raw: wr[j].append_data(a[: H // 2 * 2, : W // 2 * 2])
        t = Image.fromarray(a).resize((pw, ph), Image.LANCZOS)
        d = ImageDraw.Draw(t, "RGBA"); x0, y0, x1, y1 = d.textbbox((14, 10), runs[j][0], font=font)
        d.rectangle((x0 - 8, y0 - 6, x1 + 8, y1 + 6), fill=(0, 0, 0, 150)); d.text((14, 10), runs[j][0], font=font, fill="white")
        tiles.append(np.asarray(t))
    w.append_data(np.concatenate(tiles, 1))
w.close(); [x.close() for x in wr]
print("saved", out, n, "frames")
