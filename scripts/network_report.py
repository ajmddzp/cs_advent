from __future__ import annotations

import time

import torch
import yaml

from cs_advent.config import AppSettings
from cs_advent.database import Catalog
from cs_advent.ml.model import LineupAudioClassifier


def main() -> int:
    settings = AppSettings.load()
    catalog = Catalog(settings.database_path)
    lineups = catalog.list_lineups(settings.map_name)
    config = yaml.safe_load(
        (settings.project_root / "configs" / "training.yaml").read_text(
            encoding="utf-8"
        )
    )
    model = LineupAudioClassifier.from_pretrained(
        config["model_name"],
        len(lineups),
        dropout=config["dropout"],
        revision=config["model_revision"],
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    model.freeze_feature_encoder()
    model.freeze_transformer()
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    model = model.cuda().eval()
    input_values = torch.zeros(1, 48_000, device="cuda")
    attention_mask = torch.zeros_like(input_values, dtype=torch.long)
    attention_mask[:, :32_000] = 1
    for _ in range(2):
        model(input_values, attention_mask)
    torch.cuda.synchronize()
    started = time.perf_counter()
    output = model(input_values, attention_mask)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1_000
    probabilities = output.probabilities[0].detach().cpu()
    top = torch.topk(probabilities, 5)

    print(f"total_parameters={total_parameters:,}")
    print(f"trainable_parameters_initial_stage={trainable_parameters:,}")
    print(f"input_shape={tuple(input_values.shape)}")
    print(f"logits_shape={tuple(output.logits.shape)}")
    print(f"probability_sum={float(probabilities.sum()):.6f}")
    print(f"cuda_latency_ms={elapsed_ms:.2f}")
    print("top5_untrained=")
    for rank, (value, index) in enumerate(zip(top.values, top.indices), start=1):
        print(f"  {rank}. {lineups[int(index)].label}: {float(value):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
