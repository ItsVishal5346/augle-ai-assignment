import pytest
import torch

from detector import ArmDetector, assign, decode_boxes, detect, detection_loss
from evaluation import evaluate_records
from train import save_state


def targets(boxes):
    return [{"image_id": 7, "boxes": torch.tensor(boxes).float().reshape(-1, 4)}]


def test_heads_gradients_and_checkpoint(tmp_path):
    torch.manual_seed(5)
    torch.set_num_threads(2)
    model = ArmDetector()
    image = torch.rand(1, 3, 64, 64)
    pred = model(image)
    assert pred.shape == (1, 4, 4, 2, 5)
    losses, _ = detection_loss(pred, targets([[4, 5, 40, 47]]), 64)
    losses["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.stem[0][0].weight.grad.abs().sum() > 0
    state = tmp_path / "weights.pt"
    save_state(state, {"model": model.state_dict()})
    other = ArmDetector()
    other.load_state_dict(torch.load(state, weights_only=True)["model"])
    assert torch.equal(model.eval()(image), other.eval()(image))


def test_empty_and_collision():
    pred = torch.zeros((1, 4, 4, 2, 5), requires_grad=True)
    empty, _ = detection_loss(pred, targets([]), 64)
    empty["loss"].backward()
    assert empty["giou"] == 0 and pred.grad[..., 0].abs().sum() > 0
    truth = targets([[1, 1, 7, 7], [1, 1, 15, 15], [2, 2, 8, 8]])
    mask, _, lost = assign(truth, pred.shape, 64, "cpu")
    assert int(mask.sum()) == 2 and lost == 1


def test_decode_nms_and_metrics():
    raw = torch.zeros((1, 1, 1, 2, 5))
    raw[..., 0] = 5.0
    assert torch.allclose(decode_boxes(raw)[0, 0, 0, 0], torch.tensor([0.25, 0.25, 0.75, 0.75]))
    result = detect(raw, 100)[0]
    assert result[0].shape == (1, 4)
    gt = targets([[25, 25, 75, 75]])[0]
    metrics = evaluate_records([(gt, result)], 100, 0.25)
    assert metrics["map"] == pytest.approx(1.0) and metrics["f1"] == 1.0
    duplicate = evaluate_records([(gt, (result[0].repeat(2, 1), result[1].repeat(2)))], 100, 0.25)
    assert duplicate["tp"] == 1 and duplicate["fp"] == 1
    empty = evaluate_records([(gt, (torch.empty(0, 4), torch.empty(0)))], 100, 0.25)
    assert empty["fn"] == 1 and empty["map"] == 0
