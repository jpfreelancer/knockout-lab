"""The launcher resolves an experiment module by dotted path so training runs
can select the baseline or a variant (e.g. mimic_stand_rsi) without editing the
launcher. resolve_experiment returns (module, file_path)."""
from pathlib import Path

from tools.train.launch_stand_short_probe import resolve_experiment


def test_resolves_baseline_module_by_default_dotted_path():
    module, path = resolve_experiment("configs.experiment.mimic_stand")
    assert module.SHORT_PROBE_EPOCHS == 500
    assert path.name == "mimic_stand.py"
    assert path.is_file()


def test_resolves_rsi_variant_module():
    module, path = resolve_experiment("configs.experiment.mimic_stand_rsi")
    assert path.name == "mimic_stand_rsi.py"
    assert path.is_file()
    assert list(module.STAND_INIT_ROOT_ROT_NOISE) == [0.1, 0.1, 0.2]
