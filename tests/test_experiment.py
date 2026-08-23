import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from aim_ac import experiment
from aim_ac.experiment import RunSpec, run_control, run_manifest


def test_run_is_reproducible_and_saves_protocol_audit(tmp_path):
    common = dict(
        environment="CartPole-v1",
        method="aim_rms",
        seed=42,
        steps=250,
        actor_step=0.001,
        critic_step=0.002,
    )
    first = run_control(RunSpec(**common, output_dir=str(tmp_path / "first")))
    second = run_control(RunSpec(**common, output_dir=str(tmp_path / "second")))
    assert first["transitions_consumed"] == first["actor_updates"] == first["critic_updates"] == 250
    assert first["final_20_mean_return"] == second["final_20_mean_return"]
    first_dir = tmp_path / "first" / first["run_name"]
    second_dir = tmp_path / "second" / second["run_name"]
    assert np.array_equal(np.load(first_dir / "diagnostics.npz")["values"], np.load(second_dir / "diagnostics.npz")["values"])
    assert np.array_equal(np.load(first_dir / "weights.npz")["policy"], np.load(second_dir / "weights.npz")["policy"])
    assert json.loads((first_dir / "complete.json").read_text())["versions"]["gymnasium"] == "1.2.0"
    complete = json.loads((first_dir / "complete.json").read_text())
    assert complete["agent_config"]["beta_scale"] == 0.999
    assert complete["agent_config"]["critic_update_norm_cap"] == 1.0
    assert complete["agent_config"]["observation_clip"] == 5.0
    assert complete["agent_config"]["policy_output_gain"] == 0.01
    with (first_dir / "episodes.csv").open() as stream:
        assert next(csv.reader(stream)) == ["episode", "environment_step", "return", "length"]


def test_same_run_name_rejects_incompatible_completed_spec(tmp_path):
    original = RunSpec(
        environment="CartPole-v1",
        method="aim_max",
        seed=4,
        steps=1,
        actor_step=0.001,
        critic_step=0.003,
        output_dir=str(tmp_path),
    )
    run_control(original)

    incompatible_specs = [
        replace(original, steps=2),
        replace(original, critic_step=0.9),
        replace(original, gamma=0.8),
        replace(original, hidden_dim=8),
        replace(original, beta_preconditioner=0.8),
    ]
    for incompatible in incompatible_specs:
        assert incompatible.run_name == original.run_name
        with pytest.raises(ValueError, match="different specification"):
            run_control(incompatible)


def test_matching_completed_spec_is_reused(tmp_path):
    spec = RunSpec(
        environment="CartPole-v1",
        method="aim_max",
        seed=4,
        steps=1,
        actor_step=0.001,
        critic_step=0.003,
        output_dir=str(tmp_path),
    )
    first = run_control(spec)
    second = run_control(spec)
    assert second["spec"] == first["spec"]
    assert second["agent_config"] == first["agent_config"]
    assert second["transitions_consumed"] == first["transitions_consumed"] == 1


def test_completed_run_reuse_rejects_missing_artifact(tmp_path):
    spec = RunSpec("CartPole-v1", "fixed", 2, 1, 0.001, 0.003, str(tmp_path))
    run_control(spec)
    (tmp_path / spec.run_name / "diagnostics.npz").unlink()

    with pytest.raises(ValueError, match="missing artifacts"):
        run_control(spec)


def test_overwrite_clears_completion_marker_before_running(tmp_path, monkeypatch):
    spec = RunSpec("CartPole-v1", "fixed", 2, 1, 0.001, 0.003, str(tmp_path))
    run_control(spec)
    done_path = tmp_path / spec.run_name / "complete.json"
    monkeypatch.setattr(experiment.gym, "make", lambda _name: (_ for _ in ()).throw(RuntimeError("stop")))

    with pytest.raises(RuntimeError, match="stop"):
        run_control(spec, overwrite=True)
    assert not done_path.exists()


def test_manifest_rejects_duplicate_run_targets_before_dispatch(tmp_path):
    manifest = tmp_path / "duplicates.yaml"
    manifest.write_text(
        "defaults:\n"
        f"  output_dir: {tmp_path / 'runs'}\n"
        "  steps: 1\n"
        "  critic_step: 0.003\n"
        "runs:\n"
        "- environment: CartPole-v1\n"
        "  method: fixed\n"
        "  seed: 4\n"
        "  actor_step: 0.001\n"
        "- environment: CartPole-v1\n"
        "  method: fixed\n"
        "  seed: 4\n"
        "  actor_step: 0.001\n"
    )

    with pytest.raises(ValueError, match="duplicate run target"):
        run_manifest(manifest, workers=2)
    assert not (tmp_path / "runs").exists()


def test_run_spec_and_worker_count_reject_invalid_protocol(tmp_path):
    with pytest.raises(ValueError, match="steps"):
        RunSpec("CartPole-v1", "fixed", 0, 0, 0.001, 0.003, str(tmp_path))
    with pytest.raises(ValueError, match="seed"):
        RunSpec("CartPole-v1", "fixed", -1, 1, 0.001, 0.003, str(tmp_path))
    with pytest.raises(ValueError, match="gamma"):
        RunSpec("CartPole-v1", "fixed", 0, 1, 0.001, 0.003, str(tmp_path), gamma=1.1)

    manifest = tmp_path / "empty.yaml"
    manifest.write_text("runs: []\n")
    with pytest.raises(ValueError, match="workers"):
        run_manifest(manifest, workers=0)


def test_default_learning_trajectory_matches_tolerant_golden_values(tmp_path):
    """Catch meaningful drift without requiring bitwise equality across BLAS builds."""

    spec = RunSpec("CartPole-v1", "aim_max", 7, 128, 0.003, 0.003, str(tmp_path))
    metadata = run_control(spec)
    run_dir = tmp_path / spec.run_name
    with np.load(run_dir / "weights.npz") as data:
        selected = {
            "policy": [
                0.0018759464259312,
                0.08038553247571557,
                -0.07251417077230259,
                -0.00113000078528428,
                -0.00110950424381222,
                -0.00843055667608002,
                0.00843055667608002,
            ],
            "critic": [
                0.22499647587463215,
                -0.02898041945441826,
                0.1291499661093671,
                -0.2506525227978314,
                -0.16460253073725248,
                -0.11827717911782369,
                0.3329230861359469,
            ],
            "observation_mean": [
                0.01693744603085179,
                0.13163102898215587,
                -0.00335711091446456,
                -0.00335711091446456,
                0.13163102898215587,
                -0.00335711091446456,
                -0.12632313824269656,
            ],
            "observation_sum_squares": [
                0.7254758821295096,
                50.79193662648186,
                0.6770654007433453,
                0.6770654007433453,
                50.79193662648186,
                0.6770654007433453,
                103.63039619321803,
            ],
            "preconditioner_second_moment": [
                1.8761095877425466e-7,
                7.550002032973133e-7,
                7.589416521397892e-7,
                2.5608697479145556e-7,
                0.012829431901753079,
                0.030040400116319494,
                0.03004040011631949,
            ],
        }
        for name, expected in selected.items():
            values = data[name].reshape(-1)
            indices = [0, 1, 2, len(values) // 2, -3, -2, -1]
            np.testing.assert_allclose(
                values[indices], expected, rtol=2e-7, atol=2e-9
            )

    with np.load(run_dir / "diagnostics.npz") as data:
        names = [str(name) for name in data["names"]]
        assert names == [
            "td_error",
            "scaled_advantage",
            "normalizer",
            "local_kl",
            "max_abs_delta_log_probability",
            "first_order_max_abs_delta_log_probability",
            "first_order_bound_violation",
            "nonlinear_bound_violation",
            "sensitivity_imbalance",
        ]
        snapshots = data["values"][[0, 1, 31, 63, 95, 127]]
    expected_snapshots = np.asarray(
        [
            [
                1.1743213,
                1.0,
                0.5035947,
                4.4973322e-6,
                0.0030027267,
                0.003,
                0.0,
                0.0,
                1.0011779,
            ],
            [
                0.81422788,
                0.69336039,
                52.505238,
                2.1559888e-6,
                0.0020780966,
                0.002080081,
                0.0,
                0.0,
                1.0071933,
            ],
            [
                1.2337866,
                1.0,
                28.837627,
                4.4717399e-6,
                0.0029960331,
                0.003,
                0.0,
                0.0,
                1.0133715,
            ],
            [
                0.88974613,
                0.89481062,
                2.3085787,
                3.4819179e-6,
                0.0026640361,
                0.0026409698,
                0.0,
                0.0,
                1.0331844,
            ],
            [
                1.1932807,
                1.0,
                3.1385696,
                4.4572816e-6,
                0.0029859785,
                0.003,
                0.0,
                0.0,
                1.0063273,
            ],
            [
                0.78312099,
                0.79593718,
                11.879596,
                2.8307481e-6,
                0.0023850091,
                0.0023822314,
                0.0,
                0.0,
                1.0046903,
            ],
        ]
    )
    np.testing.assert_allclose(snapshots, expected_snapshots, rtol=2e-5, atol=2e-7)
    assert metadata["auc_per_step"] == pytest.approx(24.33203125)
    assert metadata["final_20_mean_return"] == pytest.approx(21.8)


def test_completed_run_rejects_mismatched_persisted_agent_config(tmp_path):
    spec = RunSpec(
        environment="CartPole-v1",
        method="aim_max",
        seed=6,
        steps=1,
        actor_step=0.001,
        critic_step=0.003,
        output_dir=str(tmp_path),
    )
    metadata = run_control(spec)
    metadata["agent_config"]["epsilon"] = 1e-4
    run_dir = tmp_path / spec.run_name
    done_path = run_dir / "complete.json"
    done_path.write_text(json.dumps(metadata))
    (run_dir / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="different agent configuration"):
        run_control(spec)
