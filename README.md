# CS2 道具语音辅助系统

当前阶段实现 Mirage 本地数据索引、按住说话录音、语音训练数据管理、
端到端 Wav2Vec2 分类网络和训练前检查。模型尚未训练时，运行页不会产生
虚假的道具预测。

## 启动

在 PowerShell 中运行 `.\start_app.ps1`。

首次使用：

1. 在“设置”页选择实际麦克风和按住说话热键。
2. 进入“语音采集”页，选择一个道具类别。
3. 填写录制批次；同一轮所有类别应使用相同批次名。
4. 按住热键说出道具黑话，松开后自动保存。
5. 建议每类至少 20 条、至少分两次录制。

## 训练前检查

在 PowerShell 中运行 `.\preflight.ps1`。

当所有类别达标后，可运行 `.\train.ps1` 开始正式训练。训练入口会在
录音不足、批次不足或音频损坏时拒绝启动。

## 数据约定

- `local_dataset/images` 中每个最终图片文件是一项分类真值。
- 系统不会自动合并编号、删除 T/CT 前缀或推断语义。
- 语音录音保存在 `audio_dataset/mirage/<class_id>/`。
- 生成的 SQLite、设置和日志保存在 `runtime_data/`。
- 当前不包含小地图定位和游戏悬浮窗。

## 让朋友帮忙录音

开发机上可运行 `.\start_collector.ps1` 启动简化采集器。发给没有 Python
环境的朋友时，先在本机运行一次 `.\build_collector.ps1`，然后把整个
`dist\CS2_Audio_Collector\` 文件夹压缩后发给朋友。朋友只需：

1. 双击 `CS2_Audio_Collector.exe`，填写昵称并选择麦克风。
2. 看图，按住红色按钮或空格说出页面上的道具名称，松开即保存。
3. 按类别依次录制；声音太小、削波或过短时页面会要求重录。
4. 完成后点击“导出本次录音包”，把生成的 ZIP 发回。

收到 ZIP 后，在主程序“语音采集”页点击“导入朋友录音包”。导入会校验地图、
类别图片快照、文件哈希、音频格式和质量；同一个包重复导入不会产生重复数据。
录音包只包含 WAV 和清单，不包含朋友机器上的数据库或配置。

## 导出到 Ubuntu 22.04 / RTX 5090 训练

Windows 上运行：

```powershell
.\export_ubuntu_bundle.ps1
```

输出 ZIP 位于 `exports\`，内含音频、固定版本的 Wav2Vec2 预训练权重和完整独立
训练器。复制到 Ubuntu 后：

```bash
unzip mirage_ubuntu_training_*.zip -d cs_bundle
cd cs_bundle/trainer
python -m pip install -r requirements.txt
python validate_bundle.py ..
bash train.sh .. --split-by-speaker
```

RTX 5090 默认自动使用 BF16；训练分为冻结编码器和解冻末层微调两个阶段。
`--split-by-speaker` 会确保同一位玩家不会同时出现在训练集与验证集。最佳模型为
`trainer/outputs/mirage_best.pt`，可直接复制回 Windows 的 `model_artifacts/mirage.pt`。
完整参数、断点续训和显卡环境检查见 `ubuntu_training/README.md` 与
`ubuntu_training/ENVIRONMENT.md`。

主程序新建的本机录音批次默认以 `speaker-owner_time-...` 命名，从而把你的多次
录音归为同一个说话人。旧版 `session_...` 或手工填写且不含说话人信息的批次不会
被训练器擅自猜测；使用 `--split-by-speaker` 时会明确拒绝，避免同一人的声音泄漏
到训练集和验证集两边。此类旧录音可重录，或在确认说话人后重新采集为规范批次。

## Git 数据边界

`.gitignore` 已排除 `local_dataset/`、`audio_dataset/`、`runtime_data/`、
`model_artifacts/`、导出的 ZIP、训练 checkpoint 和构建产物。图片数据集、录音、
模型权重和本地配置都不会被提交到 GitHub；源码、测试和数据格式说明仍会保留。
