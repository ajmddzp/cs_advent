from dataclasses import dataclass

import torch
from torch import nn

from cs_advent.ml.data import DatasetItem, collate_waveforms, split_by_session
from cs_advent.ml.model import LineupAudioClassifier


@dataclass
class FakeConfig:
    hidden_size: int = 8


@dataclass
class FakeOutput:
    last_hidden_state: torch.Tensor


class FakeEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = FakeConfig()
        self.projection = nn.Linear(1, self.config.hidden_size)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> FakeOutput:
        del attention_mask
        reduced = input_values[:, ::4].unsqueeze(-1)
        return FakeOutput(self.projection(reduced))


def test_classifier_outputs_one_probability_distribution() -> None:
    model = LineupAudioClassifier(FakeEncoder(), num_labels=4, dropout=0)
    waveforms = torch.randn(2, 16_000)
    mask = torch.ones_like(waveforms, dtype=torch.long)
    output = model(waveforms, mask)

    assert output.logits.shape == (2, 4)
    assert torch.allclose(
        output.probabilities.sum(dim=-1),
        torch.ones(2),
        atol=1e-5,
    )


def test_collate_and_session_split() -> None:
    batch = [
        {"input_values": torch.ones(4), "label": torch.tensor(0)},
        {"input_values": torch.ones(2), "label": torch.tensor(1)},
    ]
    collated = collate_waveforms(batch)
    assert collated["input_values"].shape == (2, 4)
    assert collated["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    fixed = collate_waveforms(batch, max_samples=6)
    assert fixed["input_values"].shape == (2, 6)
    assert fixed["attention_mask"].tolist() == [
        [1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 0],
    ]

    items = [
        DatasetItem(
            path=None,  # type: ignore[arg-type]
            class_id="a",
            class_index=0,
            session_id=f"session_{index // 2}",
        )
        for index in range(6)
    ]
    train, validation = split_by_session(items, validation_ratio=0.34)
    train_sessions = {item.session_id for item in train}
    validation_sessions = {item.session_id for item in validation}
    assert train_sessions
    assert validation_sessions
    assert train_sessions.isdisjoint(validation_sessions)


def test_sessions_never_leak_across_classes() -> None:
    items = [
        DatasetItem(
            path=None,  # type: ignore[arg-type]
            class_id=class_id,
            class_index=class_index,
            session_id=session_id,
        )
        for class_index, class_id in enumerate(("a", "b", "c"))
        for session_id in ("morning", "evening", "weekend")
    ]

    train, validation = split_by_session(items, validation_ratio=0.34)

    assert {item.session_id for item in train}.isdisjoint(
        {item.session_id for item in validation}
    )
