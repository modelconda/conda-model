import pytest
from conda_model_plugin import install


@pytest.mark.parametrize("engine", ["laya", "laya-engine", "LAYA"])
def test_install_sugar_maps_laya_to_its_format(engine):
    assert install._install_specs("laya-en-421m", engine=engine) == [
        "laya-en-421m[build=laya_*]",
        "model-format=*=laya*",
    ]


def test_install_sugar_airllm_never_selects_a_laya_build():
    assert install._install_specs("laya-en-421m", engine="airllm") == [
        "laya-en-421m[build=safetensors_*]",
        "model-format=*=safetensors*",
    ]
