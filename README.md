# AI Sport Demo — Soccer Detection

本地 Python Demo：使用 YOLO11（COCO 预训练）识别足球比赛视频中的**球员（Person）**和**足球（Sports Ball）**，并在输出视频上绘制检测框。

## 环境要求

- Python 3.11
- Windows / macOS / Linux（本地运行）

## 快速开始

### 1. 创建虚拟环境并安装依赖

```powershell
cd "C:\AI sport demo"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 放入测试视频

将 MP4 文件放到：

```
input/soccer.mp4
```

### 3. 运行检测

```powershell
python detect.py
```

输出视频：

```
output/soccer_detected.mp4
```

## 自定义路径

```powershell
python detect.py --input "D:\videos\match.mp4" --output "output\match_detected.mp4"
```

可选参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input` | 输入 MP4 | `input/soccer.mp4` |
| `--output` | 输出 MP4 | `output/soccer_detected.mp4` |
| `--model` | YOLO11 权重 | `yolo11n.pt` |
| `--conf` | 置信度阈值 | `0.25` |

首次运行会自动下载 `yolo11n.pt`（COCO 预训练权重）。

## 检测规则

仅检测 COCO 中的两类：

| 类别 | COCO ID | 框颜色 | 标签示例 |
|------|---------|--------|----------|
| Person | 0 | 红色 | `Person 0.96` |
| Sports Ball | 32 | 蓝色 | `Ball 0.91` |

其他 COCO 类别一律忽略。

## 输出视频

- 保持原始分辨率、FPS、时长
- 仅在画面上叠加 Bounding Box 与文字标签

## 技术栈

- Python 3.11
- [Ultralytics YOLO11](https://docs.ultralytics.com/)
- OpenCV

## 说明

本 Demo **不包含**实时摄像头、手机 App、数据库或 Web 页面，仅做本地视频检测与结果输出。
