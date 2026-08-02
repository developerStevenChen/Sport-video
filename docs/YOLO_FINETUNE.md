# YOLO 足球微调完整方案

本文档对应本项目 `scripts/` 与 `dataset/` 目录，从零到可用 `best.pt` 跑 `detect.py`。

---

## 目标

| 阶段 | 数据量 | 预期效果 |
|------|--------|----------|
| MVP | 300–500 张 | 明显减少误检，传球检出率提升 |
| 可用 | 800–1500 张 | Demo 稳定，多数机位可用 |
| 产品级 | 3000+ 张 | 多场景泛化 |

---

## 目录结构

```
AI sport demo/
├── configs/soccer_ball.yaml      # 数据集配置
├── dataset/
│   ├── raw_videos/               # 原始比赛视频（放这里）
│   ├── frames_to_label/          # 抽帧后待标注
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/                # 与 images 同名 .txt
│       └── val/
├── scripts/
│   ├── extract_frames.py         # 1. 抽帧
│   ├── validate_dataset.py       # 2. 校验 + 预览
│   ├── split_dataset.py          # 可选：按视频划分
│   ├── import_roboflow.py        # 可选：导入 Roboflow
│   └── train_ball.py             # 3. 训练
└── runs/ball/soccer_v1/weights/
    └── best.pt                   # 训练产出
```

---

## 流程总览

```
原始视频 → 抽帧 → 标注(框) → 校验 → 训练 → detect.py 推理
```

---

## 第一步：准备视频

1. 将 5–10 段 MP4 放入 `dataset/raw_videos/`
2. 场景尽量覆盖：近景/远景、顺光/逆光、传球/射门、球被遮挡
3. **同一视频不要既进 train 又进 val**（后面按视频前缀划分）

---

## 第二步：抽帧

```powershell
cd "C:\AI sport demo"
.\.venv312\Scripts\Activate.ps1

# 从 raw_videos 批量抽帧（每 5 帧一张）
python scripts/extract_frames.py --input dataset/raw_videos --output dataset/frames_to_label --interval 5

# 或单个视频，最多 400 张
python scripts/extract_frames.py --input input/soccer2.mp4 --output dataset/frames_to_label --interval 3 --max-frames 400
```

建议 `--interval 3~8`：太密标注量大，太疏容易漏关键帧。

---

## 第三步：标注（推荐 Roboflow）

### 方案 A：Roboflow（推荐，最快）

1. 注册 [Roboflow](https.roboflow.com) → 新建 Project → **Object Detection**
2. 上传 `dataset/frames_to_label/` 内图片
3. 只建 **1 个类：`ball`**
4. 标注规则：
   - **只框真正的足球**；背景白点、橙色标识、球员头 **不要标**
   - 框尽量贴球，略留 1–2 像素边距
   - 球出画 / 完全看不见 → **该帧不标**（空 label 或跳过）
   - 模糊但还能辨认是球 → **要标**
5. Generate → Export：
   - Format: **YOLOv11** 或 YOLOv8
   - Split: 80/20 train/valid
6. 下载 zip，导入项目：

```powershell
python scripts/import_roboflow.py --zip "C:\Users\你\Downloads\export.zip"
```

### 方案 B：Label Studio（本地）

1. 安装：`pip install label-studio`
2. 创建 Object Detection 项目，类名 `ball`
3. 导入 `frames_to_label` 图片
4. 导出 YOLO 格式，手动放入 `dataset/images/train` 与 `dataset/labels/train`

### 方案 C：CVAT（视频逐帧）

适合已有 CVAT 团队；导出 YOLO 1.1 后同样放进 `dataset/`。

---

## 标注格式（YOLO）

每张图 `img.jpg` 对应 `img.txt`，每行一个球：

```
0 0.512 0.645 0.018 0.024
```

| 字段 | 含义 |
|------|------|
| `0` | 类别 id（只有 ball 一类，固定为 0） |
| 后四个数 | 中心 x、中心 y、宽、高，**相对整图 0~1** |

---

## 第四步：划分 train/val（若未用 Roboflow 自动划分）

若你标注后放在 flat 目录：

```
dataset/images/all/
dataset/labels/all/
```

按**视频前缀**划分（避免同一视频泄漏到 val）：

```powershell
python scripts/split_dataset.py --from-flat `
  --images dataset/images/all `
  --labels dataset/labels/all `
  --val-ratio 0.2
```

---

## 第五步：校验数据

```powershell
python scripts/validate_dataset.py --split train --preview 12
python scripts/validate_dataset.py --split val --preview 8
```

检查 `dataset/preview/` 里蓝框是否贴球、有无错标。

常见问题：

| 现象 | 处理 |
|------|------|
| Big boxes 很多 | 框太大，重新缩小 |
| Tiny boxes 很多 | 球太小或未标全 |
| Missing label | 补 txt 或删无标注图 |
| 类 id 不是 0 | 统一改为 0 |

---

## 第六步：训练

```powershell
python scripts/train_ball.py --device 0
```

常用参数：

```powershell
# 显存 8GB 默认
python scripts/train_ball.py --device 0 --model yolo11m.pt --epochs 80 --batch 8 --imgsz 1280

# 更快实验
python scripts/train_ball.py --model yolo11s.pt --epochs 50 --batch 16

# OOM 时
python scripts/train_ball.py --batch 4 --imgsz 960
```

训练输出：

```
runs/ball/soccer_v1/weights/best.pt
runs/ball/soccer_v1/results.png    # loss / mAP 曲线
```

### 何时停训 / 加数据

- `mAP50` 持续上升 → 继续或加 epoch
- train 好、val 差 → 过拟合，加视频/增强，或减 epoch
- 误检仍多 → 加 **负样本**（无球帧不标）和 ** hard negatives**（背景白/橙干扰帧，确保不标）

---

## 第七步：接入 detect.py

微调模型 **类别 id 是 0**，不是 COCO 的 32：

```powershell
python detect.py `
  --model runs/ball/soccer_v1/weights/best.pt `
  --ball-class 0 `
  --conf-ball 0.15 `
  --input input/soccer2.mp4 `
  --output output/soccer2_tracked.mp4 `
  --device 0 `
  --recover-coast 45
```

| 参数 | 预训练 COCO | 微调后 |
|------|-------------|--------|
| `--model` | `yolo11m.pt` | `runs/.../best.pt` |
| `--ball-class` | `32`（默认） | **`0`（必须）** |
| `--conf-ball` | `0.03~0.08` | **`0.15~0.35`** |

`--conf-ball` 微调后通常可以**提高**，误检会少很多。

---

## 迭代闭环（推荐）

```
1. detect.py 跑 soccer2 → 记录漏检/误检时间点
2. 从原视频截那些片段再抽帧
3. 只标困难帧，合并进 dataset
4. train_ball.py --resume 或新 name 再训
5. 对比新旧 best.pt
```

---

## 标注量参考

| 视频长度 | interval=5 | 约帧数 |
|----------|------------|--------|
| 1 分钟 @30fps | 5 | ~360 张 |
| 5 段 × 2 分钟 | 5 | ~3600 张 |

实际不必全标：优先标 **有球** 的帧 + **易混淆背景** 帧。

---

## 故障排除

| 问题 | 解决 |
|------|------|
| CUDA OOM | `--batch 4 --imgsz 960` |
| Too few training images | 至少 50 张才能跑；建议 300+ |
| 训练有框、推理无框 | 忘记 `--ball-class 0` |
| 仍跟背景 | 加背景 hard negative；提高 `--conf-ball` |
| 传球仍丢 | 跟踪问题，调 `--recover-coast 45`；检测问题，加模糊/高速帧 |

---

## 一键命令清单

```powershell
# 环境
cd "C:\AI sport demo"
.\.venv312\Scripts\Activate.ps1

# 1 抽帧
python scripts/extract_frames.py --input dataset/raw_videos --output dataset/frames_to_label --interval 5

# 2 Roboflow 标注后导入
python scripts/import_roboflow.py --zip path\to\export.zip

# 3 校验
python scripts/validate_dataset.py --split train --preview 12

# 4 训练
python scripts/train_ball.py --device 0 --epochs 80

# 5 推理
python detect.py --model runs/ball/soccer_v1/weights/best.pt --ball-class 0 --conf-ball 0.2 --input input/soccer2.mp4 --output output/soccer2_tracked.mp4 --device 0
```

---

## 与 TrackNet 的选择

| | YOLO 微调 | TrackNet |
|--|-----------|----------|
| 标注 | 框（Roboflow 快） | 逐帧点 |
| 集成 | `detect.py` 改 2 个参数 | 单独脚本 |
| 推荐 | **本项目 Demo 首选** | 研究/轨迹补全 |

完成 YOLO 微调后，现有 **SingleBallTracker（卡尔曼 + 3-in-9 找回）** 无需改动，会自动受益于更好的检测框。
