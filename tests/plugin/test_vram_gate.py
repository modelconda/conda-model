from types import SimpleNamespace

from conda_model_plugin import vram_gate


def test_vram_floor_parser_uses_strictest_constraint():
    record = SimpleNamespace(
        constrains=("__gpu_mem >=16", "__gpu_mem >24", "python >=3.10")
    )

    assert vram_gate._floor_of(record) == (">", 24)
