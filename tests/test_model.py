import pytest
import torch

from cifar10_cnn.model import BetterCNN, count_parameters, load_model


def test_output_shape_and_parameter_count():
    model = BetterCNN().eval()
    out = model(torch.zeros(4, 3, 32, 32))
    assert out.shape == (4, 10)
    # 4 conv layers + 2 linear layers, unchanged from the original notebook
    assert count_parameters(model) == 591_274


def test_rejects_wrong_input_shape():
    with pytest.raises(ValueError):
        BetterCNN()(torch.zeros(1, 3, 28, 28))


def test_eval_mode_is_deterministic():
    torch.manual_seed(0)
    model = BetterCNN().eval()
    x = torch.randn(2, 3, 32, 32)
    assert torch.equal(model(x), model(x))


def test_load_model_accepts_state_dict_and_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = BetterCNN().eval()
    x = torch.randn(1, 3, 32, 32)
    raw = tmp_path / "raw.pth"
    ckpt = tmp_path / "ckpt.pt"
    torch.save(model.state_dict(), raw)  # format used by the notebook
    torch.save({"model_state": model.state_dict(), "epoch": 1}, ckpt)
    for path in (raw, ckpt):
        assert torch.allclose(load_model(str(path))(x), model(x))
