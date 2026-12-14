from types import SimpleNamespace

import pytest
from conda_model_plugin import vram_gate


@pytest.mark.parametrize(
    ("constraints", "capacity", "refused"),
    [
        (["other__gpu_mem >=80"], "12", False),
        (["__gpu_mem[version='>=12.5']"], "12", True),
        (["__gpu_mem[version='>=12.5']"], "13", False),
        (["__gpu_mem >=16", "__gpu_mem >24", "python >=3.10"], "24", True),
        (["__gpu_mem >=16", "__gpu_mem >24"], "25", False),
        (["__gpu_mem >=12.5"], None, False),
    ],
)
def test_transaction_vram_constraint(monkeypatch, constraints, capacity, refused):
    monkeypatch.delenv("CONDA_MODEL_NO_VRAM_GATE", raising=False)
    monkeypatch.setattr(vram_gate.gpu_mem, "detect_vram_gib", lambda: capacity)
    msg = vram_gate.check(
        [SimpleNamespace(name="model", constrains=constraints, depends=[])]
    )
    assert (msg is not None) == refused
    if refused:
        assert (">24" if capacity == "24" else ">=12.5") in msg
