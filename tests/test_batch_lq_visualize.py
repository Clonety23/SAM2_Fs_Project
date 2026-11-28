from pathlib import Path

from batch_lq_visualize import discover_experiments, select_checkpoint


def test_select_checkpoint_prefers_hq_best_then_named_fallback(tmp_path: Path):
    (tmp_path / "ablation_best.pt").touch()
    (tmp_path / "hq_best.pt").touch()
    assert select_checkpoint(tmp_path).name == "hq_best.pt"
    (tmp_path / "hq_best.pt").unlink()
    assert select_checkpoint(tmp_path).name == "ablation_best.pt"


def test_discovery_matches_config_output_and_ignores_example_duplicate(tmp_path: Path):
    outputs = tmp_path / "outputs"
    experiment = outputs / "models" / "unet"
    experiment.mkdir(parents=True)
    (experiment / "hq_best.pt").touch()
    configs = tmp_path / "configs"
    configs.mkdir()
    body = """
device: cpu
output_dir: ../outputs/models/unet
data: {manifest: ../data/manifest.csv}
model: {name: tiny}
"""
    (configs / "unet.yaml").write_text(body, encoding="utf-8")
    (configs / "example.yaml").write_text(body, encoding="utf-8")

    plans, issues = discover_experiments(configs, outputs)

    assert not issues
    assert len(plans) == 1
    assert plans[0].config.name == "unet.yaml"
    assert plans[0].relative_dir == Path("models/unet")
    assert plans[0].config_reason == "精确匹配 output_dir"


def test_discovery_reports_weight_directory_without_config(tmp_path: Path):
    outputs = tmp_path / "outputs"
    orphan = outputs / "unknown_experiment"
    orphan.mkdir(parents=True)
    (orphan / "some_weight.pt").touch()
    configs = tmp_path / "configs"
    configs.mkdir()

    plans, issues = discover_experiments(configs, outputs, strict_configs=True)

    assert not plans
    assert len(issues) == 1
    assert str(orphan.resolve()) in issues[0]


def test_relaxed_discovery_inherits_parent_and_ignores_non_model_tensors(tmp_path: Path):
    outputs = tmp_path / "outputs"
    child = outputs / "formal" / "20"
    child.mkdir(parents=True)
    (child / "hq_best.pt").touch()
    predictions = outputs / "other" / "predictions"
    predictions.mkdir(parents=True)
    (predictions / "case.pt").touch()
    memory = outputs / "formal" / "20" / "memory_bank_0.5"
    memory.mkdir()
    (memory / "case.pt").touch()
    configs = tmp_path / "configs"
    configs.mkdir()
    config = configs / "formal_train.yaml"
    config.write_text("""
device: cpu
output_dir: ../outputs/formal
data: {manifest: ../data/manifest.csv}
model: {name: tiny}
""", encoding="utf-8")

    plans, issues = discover_experiments(configs, outputs, config)

    assert not issues
    assert len(plans) == 1
    assert plans[0].relative_dir == Path("formal/20")
    assert plans[0].config_reason == "继承最近父实验配置"


def test_force_config_is_used_for_every_weight_directory(tmp_path: Path):
    outputs = tmp_path / "outputs"
    experiment = outputs / "unknown"
    experiment.mkdir(parents=True)
    (experiment / "hq_best.pt").touch()
    configs = tmp_path / "configs"
    configs.mkdir()
    forced = configs / "formal_train.yaml"
    forced.write_text("""
device: cpu
output_dir: ../outputs/formal
data: {manifest: ../data/manifest.csv}
model: {name: tiny}
""", encoding="utf-8")

    plans, issues = discover_experiments(
        configs, outputs, force_config=forced)

    assert not issues
    assert len(plans) == 1
    assert plans[0].config == forced.resolve()
    assert plans[0].config_reason == "强制使用指定配置"
