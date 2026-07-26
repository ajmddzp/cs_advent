"""不下载预训练权重的本地结构冒烟测试。"""

from __future__ import annotations

import hashlib
import json
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from bundle_data import AudioDataset, collate_fixed, load_bundle, split_by_session
from model import LineupAudioClassifier
from train import checkpoint_payload


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        audio_dir = root / "audio"
        audio_dir.mkdir()
        recordings = []
        for session in ("session-a", "session-b"):
            for class_index, class_id in enumerate(("class-a", "class-b")):
                samples = (
                    np.sin(
                        np.arange(8_000, dtype=np.float32)
                        * (0.01 + class_index * 0.002)
                    )
                    * 0.1
                )
                filename = f"{session}_{class_id}.wav"
                path = audio_dir / filename
                sf.write(path, samples, 16_000, subtype="PCM_16")
                recordings.append(
                    {
                        "recording_id": path.stem,
                        "class_id": class_id,
                        "audio_path": f"audio/{filename}",
                        "session_id": session,
                        "speaker_id": session,
                        "sample_rate": 16_000,
                        "duration_seconds": 0.5,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "quality": {},
                    }
                )
        manifest = {
            "schema_version": 1,
            "bundle_type": "cs_advent_training",
            "map": "mirage",
            "classes": [
                {"class_id": "class-a", "index": 0, "label": "A"},
                {"class_id": "class-b", "index": 1, "label": "B"},
            ],
            "recordings": recordings,
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )
        bundle = load_bundle(root)
        train, validation = split_by_session(bundle.items, 0.5, 7)
        assert {item.session_id for item in train}.isdisjoint(
            {item.session_id for item in validation}
        )
        dataset = AudioDataset(train, bundle.class_to_index)
        batch = collate_fixed([dataset[0], dataset[1]])
        assert batch["input_values"].shape == (2, 48_000)
        assert batch["attention_mask"].sum().item() == 16_000

        config = Wav2Vec2Config(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            conv_dim=(8, 8, 8),
            conv_stride=(5, 4, 4),
            conv_kernel=(10, 3, 3),
        )
        model = LineupAudioClassifier(Wav2Vec2Model(config), 2)
        with torch.inference_mode():
            output = model(batch["input_values"], batch["attention_mask"])
        assert output.logits.shape == (2, 2)
        assert torch.allclose(output.probabilities.sum(-1), torch.ones(2), atol=1e-5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
        args = Namespace(
            model_name="synthetic",
            model_revision=None,
            dropout=0.15,
            bundle=root,
            output=root / "outputs",
        )
        checkpoint = checkpoint_payload(
            bundle, model, args, 1, 1, 0.5, optimizer, scheduler, None
        )
        required = {
            "schema_version",
            "map_name",
            "model_name",
            "encoder_config",
            "dropout",
            "class_to_index",
            "labels",
            "model_state_dict",
            "sample_rate",
            "max_duration_seconds",
            "preprocessing",
        }
        assert required <= checkpoint.keys()
        restored = LineupAudioClassifier.from_encoder_config(
            checkpoint["encoder_config"], 2, checkpoint["dropout"]
        )
        restored.load_state_dict(checkpoint["model_state_dict"])
    print("smoke test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
