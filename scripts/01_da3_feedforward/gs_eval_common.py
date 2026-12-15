"""
gs_eval_common.py
DA3 feed-forward Gaussian을 held-out 뷰에서 평가하는 공통 코드.

예전 평가 스크립트의 두 가지 오류를 여기서 바로잡는다.

1) 카메라와 Gaussian의 scale 불일치
   Nested 모델은 depth와 extrinsics에만 metric scale_factor를 곱하고 Gaussian에는
   곱하지 않는다. 포즈를 입력하면 Gaussian 쪽에는 pose_scale도 곱해진다.
   pred.extrinsics 대신, Gaussian을 만들 때 실제로 쓰인 카메라를 gs_adapter 입력에서
   가져와 그 좌표계에서 렌더링한다.

2) COLMAP intrinsic의 해상도 불일치
   tandt의 cameras.bin은 원본 해상도(1957x1091) 기준이지만 images/는 그 절반이다.
   ColmapHandler는 이를 보정하지 않아 focal이 약 2배로 들어갔다. 실제 이미지 크기로 환산한다.
"""
import os

import numpy as np
import torch
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from depth_anything_3.api import DepthAnything3
from depth_anything_3.model.utils.gs_renderer import render_3dgs
from depth_anything_3.utils.pose_align import batch_align_poses_umeyama
from depth_anything_3.utils.read_write_model import read_model

MODEL_DIR = "/workspace/models/DA3NESTED-GIANT-LARGE-1.1"


# ---------- 데이터 ----------
def load_scene(colmap_dir):
    """파일명 순으로 (이미지 경로, w2c (N,4,4), K (N,3,3)). K는 실제 이미지 크기 기준."""
    cams, images, _ = read_model(os.path.join(colmap_dir, "sparse", "0"))
    files, extr, intr = [], [], []
    for im in sorted(images.values(), key=lambda x: x.name):
        path = os.path.join(colmap_dir, "images", im.name)
        if not os.path.exists(path):
            continue
        cam = cams[im.camera_id]
        assert cam.model == "PINHOLE", cam.model
        fx, fy, cx, cy = cam.params
        w, h = Image.open(path).size
        sx, sy = w / cam.width, h / cam.height
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = im.qvec2rotmat(), im.tvec
        files.append(path)
        extr.append(E)
        intr.append([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
    return files, np.array(extr), np.array(intr)


def split(n, test_every=8):
    test = np.arange(0, n, test_every)
    return test, np.setdiff1d(np.arange(n), test)


def uniform(pool, k):
    return pool[np.linspace(0, len(pool) - 1, k).round().astype(int)]


def fps(pool, extr, k):
    """카메라 위치 기준 farthest point sampling (시작점 0 고정)."""
    c = centers(extr[pool])
    sel, dist = [0], np.linalg.norm(c - c[0], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(dist))
        sel.append(j)
        dist = np.minimum(dist, np.linalg.norm(c - c[j], axis=1))
    return pool[np.array(sel)]


# ---------- 좌표 정렬 ----------
def centers(E):
    return np.einsum("nij,nj->ni", E[:, :3, :3].transpose(0, 2, 1), -E[:, :3, 3])


def fit_sim3(src, dst):
    """같은 카메라의 w2c 두 벌에서 src world -> dst world Sim(3)를 구한다."""
    s, d = centers(src), centers(dst)
    ms, md = s.mean(0), d.mean(0)
    S, D = s - ms, d - md
    if len(src) >= 3:
        M = D.T @ S / len(s)                              # Umeyama: 카메라 위치
    else:                                                 # 2장은 위치만으로 회전이 안 정해짐
        M = np.einsum("nji,njk->ik", dst[:, :3, :3], src[:, :3, :3])
    U, _, Vt = np.linalg.svd(M)
    F = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ F @ Vt
    c = (D * (S @ R.T)).sum() / (S ** 2).sum()
    return c, R, md - c * R @ ms


def apply_sim3(E, sim3):
    c, R, t = sim3
    out = np.tile(np.eye(4), (len(E), 1, 1))
    out[:, :3, :3] = E[:, :3, :3] @ R.T
    out[:, :3, 3] = c * E[:, :3, 3] - out[:, :3, :3] @ t
    return out


# ---------- 추론 ----------
class GSModel:
    def __init__(self, model_dir=MODEL_DIR):
        self.model = DepthAnything3.from_pretrained(model_dir).to("cuda")
        self._cam = {}
        adapters = [m for m in self.model.modules() if type(m).__name__ == "GaussianAdapter"]
        assert len(adapters) == 1
        adapters[0].register_forward_pre_hook(self._grab, with_kwargs=True)

    def _grab(self, _module, _args, kw):
        E = kw["extrinsics"].detach().float()
        gt = kw.get("gt_extrinsics")
        scale = 1.0
        if gt is not None:                                # gs_adapter.py 1.2)와 같은 계산
            _, _, ps = batch_align_poses_umeyama(gt.detach().float(), E)
            scale = float(ps[0].clamp(1 / 3.0, 3.0))
        E = E[0].cpu().numpy().astype(np.float64)
        E[:, :3, 3] *= scale
        self._cam = {"w2c": E, "K": kw["intrinsics"][0].detach().float().cpu().numpy()}

    def _check_inputs(self, extr, K_in):
        """입력 카메라가 DA3 예측과 크게 다르면 경고 출력 (focal 해상도, W2C/C2W 혼동 등)."""
        ratio = K_in[0, 0] / self._cam["K"][:, 0, 0].mean()
        if abs(ratio - 1) > 0.1:
            print(f"[경고] 입력 focal이 DA3 예측의 {ratio:.2f}배입니다. K의 기준 해상도를 확인하세요.")
        cam = self._cam["w2c"]
        rel = apply_sim3(np.asarray(extr), fit_sim3(np.asarray(extr), cam))[:, :3, :3]
        cos = (np.einsum("nij,nij->n", rel, cam[:, :3, :3]) - 1) / 2
        err = np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()
        if err > 2:
            print(f"[경고] 입력 포즈와 DA3 예측의 회전 차이가 평균 {err:.1f}°입니다. W2C인지, K가 맞는지 확인하세요.")

    def infer(self, files, extr=None, intr=None, process_res=480):
        """반환: gaussians, Gaussian 좌표계의 입력 카메라 w2c, 렌더링 K, (H, W)"""
        kw = {} if extr is None else {"extrinsics": extr, "intrinsics": intr}
        pred = self.model.inference(
            image=list(files), infer_gs=True, process_res=process_res,
            process_res_method="upper_bound_resize", **kw)
        H, W = pred.processed_images.shape[1:3]
        if extr is not None:
            self._check_inputs(extr, np.asarray(pred.intrinsics)[0])
        # 포즈를 줬으면 입력 K(처리 해상도로 환산됨), 안 줬으면 DA3가 예측한 K의 평균
        K = self._cam["K"].mean(0) if extr is None else np.asarray(pred.intrinsics)[0]
        return pred.gaussians, self._cam["w2c"], K, (H, W)


# ---------- 평가 ----------
class Evaluator:
    def __init__(self, lpips_net="alex"):
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).cuda()
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type=lpips_net, normalize=True).cuda()

    @torch.no_grad()
    def __call__(self, g, w2c, K, hw, files, save=None):
        """w2c: Gaussian 좌표계의 평가 카메라. 반환: PSNR, SSIM, LPIPS 평균"""
        H, W = hw
        Kn = torch.tensor(np.asarray(K) / np.array([[W], [H], [1]])).float().cuda()[None]
        out = []
        for i, (E, f) in enumerate(zip(w2c, files)):
            rd, _ = render_3dgs(extrinsics=torch.tensor(E[None]).float().cuda(), intrinsics=Kn,
                                image_shape=(H, W), gaussian=g, num_view=1)
            rd = rd.clamp(0, 1)
            gt = np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.LANCZOS)).copy()
            gt = torch.from_numpy(gt).float().cuda().permute(2, 0, 1)[None] / 255.0
            out.append([self.psnr(rd, gt).item(), self.ssim(rd, gt).item(), self.lpips(rd, gt).item()])
            if save and i < 3:
                pair = torch.cat([gt, rd], -1)[0].permute(1, 2, 0).cpu().numpy()   # 왼쪽 GT, 오른쪽 렌더
                Image.fromarray((pair * 255).astype(np.uint8)).save(f"{save}_{i}.png")
        return np.mean(out, 0)
