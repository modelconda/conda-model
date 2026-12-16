from conda_model import install


def test_install_sugar_airllm_never_selects_a_laya_build():
    assert install._install_specs("laya-en-421m", engine="airllm") == [
        "laya-en-421m[build=safetensors_*]",
        "model-format=*=safetensors*",
    ]
