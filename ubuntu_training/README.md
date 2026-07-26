# CS Advent Ubuntu 独立训练包

这个目录可单独复制到 Ubuntu 22.04 服务器。它只读取导出的 `bundle/manifest.json`
与 `bundle/audio/`，不读取 Windows 路径、主项目源码或 SQLite。

## 1. 数据格式

`manifest.json` 使用固定 schema：

```json
{
  "schema_version": 1,
  "bundle_type": "cs_advent_training",
  "map": "mirage",
  "created_at": "2026-07-26T12:00:00Z",
  "classes": [
    {"class_id": "abc", "index": 0, "label": "VIP快烟"}
  ],
  "recordings": [
    {
      "recording_id": "rec-001",
      "class_id": "abc",
      "audio_path": "audio/abc/rec-001.wav",
      "session_id": "speaker-a_20260726_01",
      "speaker_id": "speaker-a",
      "sample_rate": 16000,
      "duration_seconds": 1.21,
      "sha256": "...",
      "quality": {}
    }
  ]
}
```

音频应为 16 kHz、单声道、PCM16 WAV。加载器仍能把其他采样率/声道转换为模型输入，
但验证器会报告与 manifest 不一致。路径必须相对 bundle 根目录且不能使用 `../` 越界。

`session_id` 是默认防止数据泄漏的分组键。同一个 session 永远只会进入训练集或验证集。
每个类别至少要出现在两个不同 session；推荐让每位朋友分两次录制，并让每个 session
覆盖全部道具类别。若至少两位朋友都覆盖所有类别，推荐训练时加
`--split-by-speaker`，此时同一玩家不会跨训练集与验证集，验证准确率更能反映对新玩家
声音的泛化能力。

## 2. 安装和验证

环境要求见 [ENVIRONMENT.md](ENVIRONMENT.md)。进入已安装 CUDA PyTorch 的 Conda
环境后：

```bash
python -m pip install -r requirements.txt
python validate_bundle.py /data/cs_bundle
```

验证会检查 schema、类别索引、文件存在性、SHA-256、音频可读性、静音/削波提示，以及
session 分组是否能形成每类都有样本的训练集和验证集。`[WARN]` 不阻止训练，
`[ERROR]` 会阻止训练。

不下载预训练权重的代码/张量结构自检：

```bash
python smoke_test.py
```

## 3. 训练

推荐直接执行：

```bash
bash train.sh /data/cs_bundle
```

导出的 bundle 如果带有 `pretrained_model_path`，训练器会优先从 bundle 内的本地
Hugging Face 模型目录加载，服务器无需联网；若该字段缺失，也会自动尝试
`bundle/pretrained/chinese-wav2vec2-base/`。两者都没有时才使用 manifest 指定或默认
的远端模型。命令行 `--model-name` 始终拥有最高优先级。

默认流程：

1. 固定输入为 3 秒（48,000 samples），短音频补零并生成 attention mask，长音频截断。
2. Stage 1 冻结整个 Wav2Vec2 编码器，训练 LayerNorm 与分类头 10 epoch。
3. Stage 2 解冻最后 2 个 Transformer 层，分别以较小 encoder LR 和 head LR 微调
   15 epoch。
4. RTX 5090 默认自动选 BF16；不支持 BF16 时回退 FP16。FP16 使用 GradScaler。
5. 以完整 session 为组搜索验证集划分，任何 session 都不会跨集合。

常用参数：

```bash
python train.py /data/cs_bundle \
  --output /data/cs_outputs \
  --batch-size 32 \
  --workers 8 \
  --stage1-epochs 10 \
  --stage2-epochs 20 \
  --unfreeze-last-layers 3 \
  --amp bf16
```

按玩家隔离验证集：

```bash
python train.py /data/cs_bundle --split-by-speaker
```

训练被中断后，从最近状态继续当前阶段：

```bash
python train.py /data/cs_bundle --output /data/cs_outputs \
  --resume /data/cs_outputs/latest.pt
```

显存不足时先减小 `--batch-size`，再用 `--accumulation 2` 或更高保持有效 batch。
可用 `--amp off` 排查数值问题。训练器默认要求 CUDA，只有显式传 `--cpu` 才会使用 CPU。

## 4. 输出

输出目录包含：

- `mirage_best.pt`：验证准确率最高、可直接复制回 Windows 的模型
- `latest.pt`：最近 epoch，用于诊断
- `split.json`：可复现的 session 划分
- `metrics.jsonl`：逐 epoch 指标
- `best_confusion.csv`：最佳模型的混淆矩阵

`mirage_best.pt` 使用 Windows `ModelService` 所需的 `schema_version=1`，包括
`map_name`、`model_name`、`model_revision`、`encoder_config`、`dropout`、
`class_to_index`、`labels`、`model_state_dict`、`sample_rate=16000`、
`max_duration_seconds=3.0` 和 `preprocessing`。把它复制为 Windows 项目配置所指向的
checkpoint 文件即可加载，无需在 Windows 再次训练。

类别文件发生改名、增删后必须重新导出 bundle 并重新训练，不能把旧 checkpoint 与新的
类别索引混用。
