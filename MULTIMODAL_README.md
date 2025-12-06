# AV-VRVQ: Multi-modal Audio-Video Variable Bitrate Codec

## 概述

AV-VRVQ是对原始VRVQ模型的改进，引入了多模态信息（视频唇动/面部表情）来驱动比特分配。主要创新点：

1. **多模态特征融合**：使用AV-HuBERT或EMOCA提取视频特征（唇动/表情）
2. **智能比特分配**：
   - 当嘴没动时，减少编码比特流
   - 当嘴在动但声音小时，增加比特分配（因为嘴型信息很重要）
3. **解决原始问题**：只用音频中间件调节比特时，声音很小的情况下难以检测噪声，多模态信息提供了更好的指导

## 架构改进

### 1. 多模态特征提取器 (`models/multimodal_features.py`)

支持三种视频特征提取方式：

- **SimpleVideoFeatureExtractor**: 简单的CNN特征提取器，Colab友好，无需额外依赖
- **AVHuBERTFeatureExtractor**: 使用AV-HuBERT提取唇动特征（需要fairseq）
- **EMOCAFeatureExtractor**: 使用EMOCA提取面部表情特征（需要EMOCA环境）

### 2. 改进的Importance Subnet (`models/importance_subnet.py`)

支持三种特征融合方式：

- **concat**: 拼接音频和视频特征（维度翻倍）
- **add**: 相加融合（需要相同维度）
- **attention**: 交叉注意力机制融合

### 3. 更新的模型 (`models/dac_vrvq.py`)

- 支持可选的视频输入
- 自动对齐音频和视频特征的时间步
- 向后兼容（不使用视频时等同于原始VRVQ）

## 安装

### 基础依赖

```bash
pip install -r requirements.txt
```

### 可选：AV-HuBERT支持

```bash
pip install fairseq
# 下载AV-HuBERT预训练模型
# 参考: https://github.com/facebookresearch/av_hubert
```

### 可选：EMOCA支持

EMOCA需要特定的环境设置，请参考：
https://github.com/radekd91/emoca

## 使用方法

### 1. 训练（Colab友好）

```bash
python scripts/train_colab.py \
    --audio_dir /path/to/audio \
    --video_dir /path/to/video \
    --output_dir ./checkpoints \
    --batch_size 4 \
    --num_epochs 100 \
    --use_multimodal \
    --video_extractor simple \
    --fusion_method concat
```

参数说明：
- `--audio_dir`: 音频文件目录
- `--video_dir`: 视频文件目录（可选，多模态训练时需要）
- `--use_multimodal`: 启用多模态训练
- `--video_extractor`: 选择特征提取器（simple/avhubert/emoca）
- `--fusion_method`: 选择融合方式（concat/add/attention）

### 2. 推理

```bash
python scripts/inference_colab.py \
    --ckpt ./checkpoints/checkpoint_epoch_10.pth \
    --audio input.wav \
    --video input.mp4 \
    --output output.wav \
    --level 1.0
```

### 3. 在Colab中使用

参考 `colab_setup.ipynb` 或直接运行：

```python
import torch
from models.dac_vrvq import DAC_VRVQ

# 创建多模态模型
model = DAC_VRVQ(
    model_type="VBR",
    use_multimodal=True,
    video_extractor_type="simple",  # 或 "avhubert", "emoca"
    fusion_method="concat",
    level_min=0.125,
    level_max=6.0,
)

# 加载音频和视频
audio = load_audio("audio.wav")  # (1, 1, T)
video = load_video("video.mp4")  # (1, T, C, H, W)

# 编码
encoded = model.encode(audio, video_data=video, level=1.0)

# 解码
reconstructed = model.decode(encoded["z_q"])
```

## 配置文件

使用多模态配置：

```yaml
# conf/vrvq/vrvq_a2_multimodal.yml
DAC_VRVQ.use_multimodal: true
DAC_VRVQ.video_extractor_type: "simple"
DAC_VRVQ.fusion_method: "concat"
```

## 工作原理

1. **音频编码**: 音频通过encoder提取特征 `feat_enc` (B, D, T)
2. **视频特征提取**: 视频通过选择的extractor提取特征 `feat_video` (B, D_video, T')
3. **时间对齐**: 视频特征自动对齐到音频时间步
4. **特征融合**: ImportanceSubnet融合音频和视频特征
5. **比特分配**: 根据融合后的importance map分配比特
   - 嘴动但声音小 → 高importance → 更多比特
   - 嘴没动 → 低importance → 更少比特

## 优势

1. **更好的比特分配**: 利用视觉信息判断音频重要性
2. **解决低音量问题**: 即使声音很小，也能通过嘴型判断重要性
3. **灵活配置**: 支持多种特征提取器和融合方式
4. **Colab友好**: SimpleVideoFeatureExtractor无需复杂依赖

## 注意事项

1. **视频格式**: 视频文件应与音频文件对齐（相同时长）
2. **内存使用**: 多模态训练需要更多内存，建议减小batch_size
3. **特征提取器选择**:
   - `simple`: 快速，适合快速原型
   - `avhubert`: 更准确，但需要额外依赖
   - `emoca`: 专注于表情，需要特定环境

## 实验建议

1. **对比实验**: 
   - 仅音频 vs 音频+视频
   - 不同融合方式的效果
   - 不同特征提取器的效果

2. **评估指标**:
   - 比特率 vs 质量权衡
   - 在低音量场景下的表现
   - 嘴型同步质量

## 引用

如果使用本改进版本，请同时引用原始VRVQ论文：

```bibtex
@INPROCEEDINGS{chae2025vrvq,
  author={Chae, Yunkee and Choi, Woosung and Takida, Yuhta and Koo, Junghyun and Ikemiya, Yukara and Zhong, Zhi and Cheuk, Kin Wai and Martínez-Ramírez, Marco A. and Lee, Kyogu and Liao, Wei-Hsiang and Mitsufuji, Yuki},
  booktitle={ICASSP 2025},
  title={Variable Bitrate Residual Vector Quantization for Audio Coding}, 
  year={2025}
}
```

## 许可证

与原始VRVQ项目保持一致。

