# Ubuntu 22.04 / RTX 5090 环境

该训练包不依赖 Windows 主项目、PyQt 或 SQLite。需要：

- Ubuntu 22.04 x86_64
- NVIDIA 驱动能够识别 RTX 5090
- Python 3.10–3.12
- 支持 RTX 5090（Blackwell / `sm_120`）的 CUDA 版 PyTorch
- 建议 32 GB 以上内存，训练输出预留 3 GB 以上空间

先在公司的既有 Conda + PyTorch 环境中检查：

```bash
conda activate <你的环境名>
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda runtime:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print("BF16 smoke test:", (x @ x).shape)
PY
```

必须能看到 RTX 5090，且 BF16 smoke test 无 `no kernel image` 等错误。如果服务器
PyTorch 不支持 `sm_120`，请按 PyTorch 官方页面给该机器的驱动/CUDA 版本安装较新的
CUDA 构建，再继续。训练包有意不在 `requirements.txt` 中锁定 `torch`，以免覆盖公司
已经配置好的 CUDA 环境。

安装其余依赖：

```bash
cd ubuntu_training
python -m pip install -r requirements.txt
sudo apt-get update
sudo apt-get install -y libsndfile1
```

如果导出的 bundle 包含 `pretrained_model_path` 或约定目录
`pretrained/chinese-wav2vec2-base/`，训练器会优先离线加载。只有 bundle 未携带模型时，
首次运行才会从 Hugging Face 下载 `TencentGameMate/chinese-wav2vec2-base`。无外网且
bundle 未带模型时，可提前缓存并通过 `--model-name /绝对路径/模型目录` 指向本地目录。
