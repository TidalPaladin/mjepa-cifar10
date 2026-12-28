from pathlib import Path

import mjepa  # noqa: F401
import torch
import yaml
from mjepa.masked import descriptors


torch.manual_seed(0)
m = yaml.full_load(Path("config/pretrain/masked-jepa-v1-e.yaml").read_text())["backbone"].instantiate().eval()
x = torch.randn(2, 3, 32, 32)
with torch.no_grad():
    ref = m(x).dense_features
    ep = torch.export.export(m, (x,), strict=True)
    torch.export.save(ep, "/tmp/tf-encoder.pt2")
    torch.testing.assert_close(ref, torch.export.load("/tmp/tf-encoder.pt2").module()(x).dense_features)
    torch.testing.assert_close(ref, torch.compile(m, backend="aot_eager", fullgraph=True)(x).dense_features)
    torch.testing.assert_close(
        descriptors(x, (4, 4)), torch.compile(descriptors, backend="aot_eager", fullgraph=True)(x, (4, 4))
    )
print("strict export, reload and AOT full graph passed")
