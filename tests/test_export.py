"""Check that the weights exported for the browser demo match PyTorch exactly."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from cifar10_cnn.export_web import export_weights, pick_gallery
from cifar10_cnn.model import BetterCNN


def test_export_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = BetterCNN().eval()
    manifest = export_weights(model, tmp_path)
    flat = np.fromfile(tmp_path / "weights.bin", dtype="<f4")
    assert flat.size == manifest["total_floats"] == 591_274
    for t in manifest["tensors"]:
        ref = model.state_dict()[t["name"]].numpy().ravel()
        assert np.array_equal(flat[t["offset"]:t["offset"] + t["length"]], ref)


def test_gallery_is_balanced():
    labels = np.repeat(np.arange(10), 100)
    idx = pick_gallery(labels, per_class=4, seed=0)
    assert len(idx) == 40 and len(set(idx)) == 40
    assert np.bincount(labels[idx], minlength=10).tolist() == [4] * 10


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_javascript_forward_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = BetterCNN().eval()
    manifest = export_weights(model, tmp_path)
    (tmp_path / "model.json").write_text(json.dumps(manifest))
    rng = np.random.default_rng(1)
    rgba = rng.integers(0, 256, size=(32, 32, 4), dtype=np.uint8)
    rgba.tofile(tmp_path / "img.rgba")

    x = torch.from_numpy(rgba[..., :3].astype(np.float32) / 255).permute(2, 0, 1)
    expected = torch.softmax(model(((x - 0.5) / 0.5).unsqueeze(0)), 1)[0].detach().numpy()

    from pathlib import Path
    cnn = (Path(__file__).resolve().parents[1] / "docs" / "js" / "cnn.js").as_uri()
    script = f"""
import {{ readFileSync }} from 'node:fs';
import {{ loadWeights, preprocess, forward }} from '{cnn}';
const dir = {json.dumps(str(tmp_path))};
const manifest = JSON.parse(readFileSync(dir + '/model.json'));
const buf = readFileSync(dir + '/weights.bin');
const w = loadWeights(manifest, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const rgba = new Uint8Array(readFileSync(dir + '/img.rgba'));
console.log(JSON.stringify(forward(w, preprocess(rgba))));
"""
    (tmp_path / "run.mjs").write_text(script)
    out = subprocess.run(["node", str(tmp_path / "run.mjs")], capture_output=True, text=True, check=True)
    got = np.array(json.loads(out.stdout))
    assert np.allclose(got, expected, atol=1e-5)
