# AV-VRVQ 改进总结

## 改进概述

将原始的VRVQ模型升级为**AV-VRVQ (Audio-Video Variable Bitrate Residual Vector Quantization)**，通过引入多模态信息（视频唇动/面部表情）来改进比特分配策略。

## 核心创新点

### 1. 问题识别
原始VRVQ仅使用音频中间件来调节比特分配，存在以下问题：
- 当声音很小时，难以检测噪声或音频重要性
- 无法利用视觉信息（如嘴型）来判断音频的重要性

### 2. 解决方案
引入多模态信息驱动比特分配：
- **嘴没动** → 减少编码比特流（这部分多半没有重要信息）
- **嘴在动但声音小** → 增加比特分配（嘴型信息很重要，必须多给比特）

## 技术实现

### 新增文件

1. **`models/multimodal_features.py`**
   - `VideoFeatureExtractor`: 视频特征提取器基类
   - `AVHuBERTFeatureExtractor`: AV-HuBERT特征提取（唇动）
   - `EMOCAFeatureExtractor`: EMOCA特征提取（表情）
   - `SimpleVideoFeatureExtractor`: 简单CNN特征提取（Colab友好）
   - `create_video_extractor()`: 工厂函数

2. **`scripts/train_colab.py`**
   - Colab友好的训练脚本
   - 支持多模态数据加载
   - 简化的训练流程

3. **`scripts/inference_colab.py`**
   - Colab友好的推理脚本
   - 支持音频+视频输入

4. **`colab_quickstart.py`**
   - 快速测试脚本

5. **`conf/vrvq/vrvq_a2_multimodal.yml`**
   - 多模态配置文件

6. **`MULTIMODAL_README.md`**
   - 详细使用文档

### 修改文件

1. **`models/importance_subnet.py`**
   - 添加多模态支持参数
   - 实现三种融合方式：concat, add, attention
   - 支持可选的视频特征输入

2. **`models/quantize.py`**
   - `VBRResidualVectorQuantize`添加多模态参数
   - `forward()`方法支持视频特征输入

3. **`models/dac_vrvq.py`**
   - `DAC_VRVQ`类添加多模态配置参数
   - `encode()`和`forward()`方法支持视频输入
   - 自动时间对齐音频和视频特征

4. **`requirements.txt`**
   - 添加`opencv-python`依赖
   - 添加可选依赖注释（fairseq, EMOCA）

## 使用方法

### 快速开始（Colab）

```python
# 1. 安装依赖
!pip install -r requirements.txt

# 2. 快速测试
python colab_quickstart.py

# 3. 训练
python scripts/train_colab.py \
    --audio_dir /path/to/audio \
    --video_dir /path/to/video \
    --use_multimodal \
    --video_extractor simple \
    --fusion_method concat

# 4. 推理
python scripts/inference_colab.py \
    --ckpt checkpoint.pth \
    --audio input.wav \
    --video input.mp4 \
    --output output.wav
```

### 代码示例

```python
from models.dac_vrvq import DAC_VRVQ
import torch

# 创建多模态模型
model = DAC_VRVQ(
    model_type="VBR",
    use_multimodal=True,
    video_extractor_type="simple",  # 或 "avhubert", "emoca"
    fusion_method="concat",  # 或 "add", "attention"
    level_min=0.125,
    level_max=6.0,
)

# 加载数据
audio = load_audio("audio.wav")  # (1, 1, T)
video = load_video("video.mp4")   # (1, T, C, H, W)

# 编码（自动融合多模态特征）
encoded = model.encode(audio, video_data=video, level=1.0)

# 解码
reconstructed = model.decode(encoded["z_q"])
```

## 架构流程

```
音频输入 → Encoder → feat_enc (B, D, T)
                              ↓
视频输入 → VideoExtractor → feat_video (B, D_video, T')
                              ↓
                    [时间对齐] → feat_video_aligned (B, D_video, T)
                              ↓
                    ImportanceSubnet (融合)
                              ↓
                    importance_map (B, 1, T)
                              ↓
                    VBR量化 (根据importance分配比特)
                              ↓
                    编码输出
```

## 配置选项

### 视频特征提取器
- `simple`: 简单CNN，快速，Colab友好
- `avhubert`: AV-HuBERT，更准确的唇动特征（需要fairseq）
- `emoca`: EMOCA，表情特征（需要EMOCA环境）

### 特征融合方式
- `concat`: 拼接（维度翻倍，最常用）
- `add`: 相加（需要相同维度）
- `attention`: 交叉注意力（最复杂但可能效果最好）

## 优势

1. **向后兼容**: 不使用视频时等同于原始VRVQ
2. **灵活配置**: 支持多种特征提取器和融合方式
3. **Colab友好**: SimpleVideoFeatureExtractor无需复杂依赖
4. **智能比特分配**: 利用视觉信息判断音频重要性

## 实验建议

1. **对比实验**:
   - 仅音频 vs 音频+视频
   - 不同融合方式（concat/add/attention）
   - 不同特征提取器（simple/avhubert/emoca）

2. **评估场景**:
   - 低音量场景下的表现
   - 嘴型同步质量
   - 比特率 vs 质量权衡

## 注意事项

1. **视频格式**: 视频应与音频对齐（相同时长）
2. **内存使用**: 多模态训练需要更多内存
3. **依赖**: AV-HuBERT和EMOCA需要额外设置

## 文件结构

```
VRVQ-main/
├── models/
│   ├── multimodal_features.py      # 新增：视频特征提取器
│   ├── importance_subnet.py        # 修改：支持多模态
│   ├── quantize.py                 # 修改：支持视频特征
│   └── dac_vrvq.py                 # 修改：支持视频输入
├── scripts/
│   ├── train_colab.py              # 新增：Colab训练脚本
│   └── inference_colab.py         # 新增：Colab推理脚本
├── conf/
│   └── vrvq/
│       └── vrvq_a2_multimodal.yml  # 新增：多模态配置
├── colab_quickstart.py             # 新增：快速测试
├── MULTIMODAL_README.md            # 新增：使用文档
├── IMPROVEMENTS_SUMMARY.md         # 本文档
└── requirements.txt                # 修改：添加依赖
```

## 下一步

1. 在真实数据集上训练和评估
2. 对比不同配置的效果
3. 优化特征提取和融合方式
4. 扩展到更多多模态信息（如手势、场景等）

## 致谢

本改进基于原始VRVQ论文：
- Chae et al., "Variable Bitrate Residual Vector Quantization for Audio Coding", ICASSP 2025

