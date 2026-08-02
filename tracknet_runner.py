"""TrackNetV3 inference wrapper for soccer ball tracking."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

TRACKNET_ROOT = Path(__file__).resolve().parent / "tracknetv3"
if str(TRACKNET_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACKNET_ROOT))

from dataset import Shuttlecock_Trajectory_Dataset, Video_IterableDataset  # noqa: E402
from utils.general import COOR_TH, HEIGHT, WIDTH, generate_frames, get_model, to_img, to_img_format  # noqa: E402


def get_ensemble_weight(seq_len: int, eval_mode: str) -> torch.Tensor:
    if eval_mode == "average":
        return torch.ones(seq_len) / seq_len
    if eval_mode == "weight":
        weight = torch.ones(seq_len)
        for i in range((seq_len + 1) // 2):
            weight[i] = i + 1
            weight[seq_len - i - 1] = i + 1
        return weight / weight.sum()
    raise ValueError(f"Invalid eval_mode: {eval_mode}")


def predict_location(heatmap: np.ndarray) -> tuple[int, int, int, int]:
    if np.amax(heatmap) == 0:
        return 0, 0, 0, 0
    cnts, _ = cv2.findContours(heatmap.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(ctr) for ctr in cnts]
    max_idx = max(range(len(rects)), key=lambda i: rects[i][2] * rects[i][3])
    return rects[max_idx]


def generate_inpaint_mask(pred_dict: dict, th_h: float = 30) -> list:
    y = np.array(pred_dict["Y"])
    vis_pred = np.array(pred_dict["Visibility"])
    inpaint_mask = np.zeros_like(y)
    i = 0
    j = 0
    while j < len(vis_pred):
        while i < len(vis_pred) - 1 and vis_pred[i] == 1:
            i += 1
        j = i
        while j < len(vis_pred) - 1 and vis_pred[j] == 0:
            j += 1
        if j == i:
            break
        if i == 0 and y[j] > th_h:
            inpaint_mask[:j] = 1
        elif (i > 1 and y[i - 1] > th_h) and (j < len(vis_pred) and y[j] > th_h):
            inpaint_mask[i:j] = 1
        i = j
    return inpaint_mask.tolist()


def tracknet_predict_coords(indices, y_pred=None, c_pred=None, img_scaler=(1, 1)) -> dict:
    pred_dict: dict = {"Frame": [], "X": [], "Y": [], "Visibility": []}
    batch_size, seq_len = indices.shape[0], indices.shape[1]
    indices = indices.detach().cpu().numpy() if torch.is_tensor(indices) else indices.numpy()

    if y_pred is not None:
        y_pred = y_pred > 0.5
        y_pred = y_pred.detach().cpu().numpy() if torch.is_tensor(y_pred) else y_pred
        y_pred = to_img_format(y_pred)

    if c_pred is not None:
        c_pred = c_pred.detach().cpu().numpy() if torch.is_tensor(c_pred) else c_pred

    prev_f_i = -1
    for n in range(batch_size):
        for f in range(seq_len):
            f_i = indices[n][f][1]
            if f_i != prev_f_i:
                if c_pred is not None:
                    c_p = c_pred[n][f]
                    cx_pred = int(c_p[0] * WIDTH * img_scaler[0])
                    cy_pred = int(c_p[1] * HEIGHT * img_scaler[1])
                elif y_pred is not None:
                    y_p = y_pred[n][f]
                    bbox_pred = predict_location(to_img(y_p))
                    cx_pred = int((bbox_pred[0] + bbox_pred[2] / 2) * img_scaler[0])
                    cy_pred = int((bbox_pred[1] + bbox_pred[3] / 2) * img_scaler[1])
                else:
                    raise ValueError("Invalid input")
                vis_pred = 0 if cx_pred == 0 and cy_pred == 0 else 1
                pred_dict["Frame"].append(int(f_i))
                pred_dict["X"].append(cx_pred)
                pred_dict["Y"].append(cy_pred)
                pred_dict["Visibility"].append(vis_pred)
                prev_f_i = f_i
            else:
                break
    return pred_dict


def load_tracknet_models(
    tracknet_file: Path,
    inpaintnet_file: Path | None,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module | None, int, int, str]:
    tracknet_ckpt = torch.load(tracknet_file, map_location=device, weights_only=False)
    tracknet_seq_len = tracknet_ckpt["param_dict"]["seq_len"]
    bg_mode = tracknet_ckpt["param_dict"]["bg_mode"]
    tracknet = get_model("TrackNet", tracknet_seq_len, bg_mode).to(device)
    tracknet.load_state_dict(tracknet_ckpt["model"])
    tracknet.eval()

    inpaintnet = None
    inpaint_seq_len = 0
    if inpaintnet_file and inpaintnet_file.is_file():
        inpaintnet_ckpt = torch.load(inpaintnet_file, map_location=device, weights_only=False)
        inpaint_seq_len = inpaintnet_ckpt["param_dict"]["seq_len"]
        inpaintnet = get_model("InpaintNet").to(device)
        inpaintnet.load_state_dict(inpaintnet_ckpt["model"])
        inpaintnet.eval()

    return tracknet, inpaintnet, tracknet_seq_len, inpaint_seq_len, bg_mode


def _run_tracknet(
    tracknet: torch.nn.Module,
    video_file: Path,
    seq_len: int,
    bg_mode: str,
    device: torch.device,
    batch_size: int,
    eval_mode: str,
    large_video: bool,
    max_sample_num: int,
    video_range: tuple[int, int] | None,
    num_workers: int,
) -> dict:
    cap = cv2.VideoCapture(str(video_file))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    w_scaler, h_scaler = w / WIDTH, h / HEIGHT
    img_scaler = (w_scaler, h_scaler)

    tracknet_pred_dict: dict = {
        "Frame": [],
        "X": [],
        "Y": [],
        "Visibility": [],
        "Inpaint_Mask": [],
        "Img_scaler": img_scaler,
        "Img_shape": (w, h),
    }

    if eval_mode == "nonoverlap":
        if large_video:
            dataset = Video_IterableDataset(
                str(video_file),
                seq_len=seq_len,
                sliding_step=seq_len,
                bg_mode=bg_mode,
                max_sample_num=max_sample_num,
                video_range=video_range,
            )
            data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        else:
            frame_list = generate_frames(str(video_file))
            dataset = Shuttlecock_Trajectory_Dataset(
                seq_len=seq_len,
                sliding_step=seq_len,
                data_mode="heatmap",
                bg_mode=bg_mode,
                frame_arr=np.array(frame_list)[:, :, :, ::-1],
                padding=True,
            )
            data_loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
            )

        for i, x in tqdm(data_loader, desc="TrackNet", leave=False):
            x = x.float().to(device)
            with torch.no_grad():
                y_pred = tracknet(x).detach().cpu()
            tmp_pred = tracknet_predict_coords(i, y_pred=y_pred, img_scaler=img_scaler)
            for key in tmp_pred:
                tracknet_pred_dict[key].extend(tmp_pred[key])
        return tracknet_pred_dict

    if large_video:
        dataset = Video_IterableDataset(
            str(video_file),
            seq_len=seq_len,
            sliding_step=1,
            bg_mode=bg_mode,
            max_sample_num=max_sample_num,
            video_range=video_range,
        )
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        video_len = dataset.video_len
    else:
        frame_list = generate_frames(str(video_file))
        dataset = Shuttlecock_Trajectory_Dataset(
            seq_len=seq_len,
            sliding_step=1,
            data_mode="heatmap",
            bg_mode=bg_mode,
            frame_arr=np.array(frame_list)[:, :, :, ::-1],
        )
        data_loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
        )
        video_len = len(frame_list)

    num_sample = video_len - seq_len + 1
    sample_count = 0
    buffer_size = seq_len - 1
    batch_i = torch.arange(seq_len)
    frame_i = torch.arange(seq_len - 1, -1, -1)
    y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
    weight = get_ensemble_weight(seq_len, eval_mode)

    for i, x in tqdm(data_loader, desc="TrackNet", leave=False):
        x = x.float().to(device)
        b_size = i.shape[0]
        with torch.no_grad():
            y_pred = tracknet(x).detach().cpu()

        y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
        ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
        ensemble_y_pred = torch.empty((0, 1, HEIGHT, WIDTH), dtype=torch.float32)

        for b in range(b_size):
            if sample_count < buffer_size:
                y_ens = y_pred_buffer[batch_i + b, frame_i].sum(0) / (sample_count + 1)
            else:
                y_ens = (y_pred_buffer[batch_i + b, frame_i] * weight[:, None, None]).sum(0)

            ensemble_i = torch.cat((ensemble_i, i[b][0].reshape(1, 1, 2)), dim=0)
            ensemble_y_pred = torch.cat((ensemble_y_pred, y_ens.reshape(1, 1, HEIGHT, WIDTH)), dim=0)
            sample_count += 1

            if sample_count == num_sample:
                y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)
                for f in range(1, seq_len):
                    y_ens = y_pred_buffer[batch_i + b + f, frame_i].sum(0) / (seq_len - f)
                    ensemble_i = torch.cat((ensemble_i, i[-1][f].reshape(1, 1, 2)), dim=0)
                    ensemble_y_pred = torch.cat(
                        (ensemble_y_pred, y_ens.reshape(1, 1, HEIGHT, WIDTH)), dim=0
                    )

        tmp_pred = tracknet_predict_coords(ensemble_i, y_pred=ensemble_y_pred, img_scaler=img_scaler)
        for key in tmp_pred:
            tracknet_pred_dict[key].extend(tmp_pred[key])
        y_pred_buffer = y_pred_buffer[-buffer_size:]

    return tracknet_pred_dict


def _run_inpaintnet(
    inpaintnet: torch.nn.Module,
    tracknet_pred_dict: dict,
    seq_len: int,
    device: torch.device,
    batch_size: int,
    eval_mode: str,
    img_scaler: tuple[float, float],
    num_workers: int,
    frame_h: int,
) -> dict:
    tracknet_pred_dict["Inpaint_Mask"] = generate_inpaint_mask(tracknet_pred_dict, th_h=frame_h * 0.05)
    inpaint_pred_dict: dict = {"Frame": [], "X": [], "Y": [], "Visibility": []}

    if eval_mode == "nonoverlap":
        dataset = Shuttlecock_Trajectory_Dataset(
            seq_len=seq_len,
            sliding_step=seq_len,
            data_mode="coordinate",
            pred_dict=tracknet_pred_dict,
            padding=True,
        )
        data_loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
        )
        for i, coor_pred, inpaint_mask in tqdm(data_loader, desc="InpaintNet", leave=False):
            coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
            with torch.no_grad():
                coor_inpaint = inpaintnet(coor_pred.to(device), inpaint_mask.to(device)).detach().cpu()
                coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1 - inpaint_mask)
            th_mask = (coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH)
            coor_inpaint[th_mask] = 0.0
            tmp_pred = tracknet_predict_coords(i, c_pred=coor_inpaint, img_scaler=img_scaler)
            for key in tmp_pred:
                inpaint_pred_dict[key].extend(tmp_pred[key])
        return inpaint_pred_dict

    dataset = Shuttlecock_Trajectory_Dataset(
        seq_len=seq_len,
        sliding_step=1,
        data_mode="coordinate",
        pred_dict=tracknet_pred_dict,
    )
    data_loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
    )
    weight = get_ensemble_weight(seq_len, eval_mode)
    num_sample = len(dataset)
    sample_count = 0
    buffer_size = seq_len - 1
    batch_i = torch.arange(seq_len)
    frame_i = torch.arange(seq_len - 1, -1, -1)
    coor_inpaint_buffer = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)

    for i, coor_pred, inpaint_mask in tqdm(data_loader, desc="InpaintNet", leave=False):
        coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
        b_size = i.shape[0]
        with torch.no_grad():
            coor_inpaint = inpaintnet(coor_pred.to(device), inpaint_mask.to(device)).detach().cpu()
            coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1 - inpaint_mask)
        th_mask = (coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH)
        coor_inpaint[th_mask] = 0.0

        coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_inpaint), dim=0)
        ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
        ensemble_coor = torch.empty((0, 1, 2), dtype=torch.float32)

        for b in range(b_size):
            if sample_count < buffer_size:
                c_ens = coor_inpaint_buffer[batch_i + b, frame_i].sum(0) / (sample_count + 1)
            else:
                c_ens = (coor_inpaint_buffer[batch_i + b, frame_i] * weight[:, None]).sum(0)

            ensemble_i = torch.cat((ensemble_i, i[b][0].view(1, 1, 2)), dim=0)
            ensemble_coor = torch.cat((ensemble_coor, c_ens.view(1, 1, 2)), dim=0)
            sample_count += 1

            if sample_count == num_sample:
                coor_zero_pad = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
                coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_zero_pad), dim=0)
                for f in range(1, seq_len):
                    c_ens = coor_inpaint_buffer[batch_i + b + f, frame_i].sum(0) / (seq_len - f)
                    ensemble_i = torch.cat((ensemble_i, i[-1][f].view(1, 1, 2)), dim=0)
                    ensemble_coor = torch.cat((ensemble_coor, c_ens.view(1, 1, 2)), dim=0)

        th_mask = (ensemble_coor[:, :, 0] < COOR_TH) & (ensemble_coor[:, :, 1] < COOR_TH)
        ensemble_coor[th_mask] = 0.0

        tmp_pred = tracknet_predict_coords(ensemble_i, c_pred=ensemble_coor, img_scaler=img_scaler)
        for key in tmp_pred:
            inpaint_pred_dict[key].extend(tmp_pred[key])
        coor_inpaint_buffer = coor_inpaint_buffer[-buffer_size:]

    return inpaint_pred_dict


def run_tracknet_inference(
    video_file: Path,
    tracknet_file: Path,
    inpaintnet_file: Path | None = None,
    device: str = "0",
    batch_size: int = 8,
    eval_mode: str = "weight",
    large_video: bool = True,
    max_sample_num: int = 1800,
    video_range: tuple[int, int] | None = None,
) -> dict:
    """Run TrackNet (+ optional InpaintNet) on a video; return trajectory dict."""
    if device == "cpu" or not torch.cuda.is_available():
        torch_device = torch.device("cpu")
    else:
        torch_device = torch.device(f"cuda:{device}" if device.isdigit() else device)

    tracknet, inpaintnet, tracknet_seq_len, inpaint_seq_len, bg_mode = load_tracknet_models(
        tracknet_file, inpaintnet_file, torch_device
    )
    num_workers = min(batch_size, 16) if batch_size > 0 else 0

    tracknet_pred = _run_tracknet(
        tracknet,
        video_file,
        tracknet_seq_len,
        bg_mode,
        torch_device,
        batch_size,
        eval_mode,
        large_video,
        max_sample_num,
        video_range,
        num_workers,
    )

    if inpaintnet is None:
        return tracknet_pred

    _, frame_h = tracknet_pred["Img_shape"]
    img_scaler = tracknet_pred["Img_scaler"]
    return _run_inpaintnet(
        inpaintnet,
        tracknet_pred,
        inpaint_seq_len,
        torch_device,
        batch_size,
        eval_mode,
        img_scaler,
        num_workers,
        frame_h,
    )
