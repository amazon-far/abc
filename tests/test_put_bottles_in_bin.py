"""Scoring for the movable tub in put_plastic_bottles_in_bin."""

from dataclasses import replace

import mujoco
import numpy as np

from abc_sim.task_eval import make_task_evaluator
from abc_sim.task_specs import get_task_spec


def test_tipped_bin_cannot_earn_bottle_credit():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <asset>
            <mesh name="wall" vertex="
              .09 -.06 -.02  .09 -.06 .02  .10 -.06 -.02  .10 -.06 .02
              .09  .06 -.02  .09  .06 .02  .10  .06 -.02  .10  .06 .02"/>
          </asset>
          <worldbody>
            <body name="bin_container">
              <freejoint name="bin_joint"/>
              <geom type="mesh" mesh="wall" group="3"/>
            </body>
            <body name="bottle_0" pos="-.02 0 0">
              <freejoint name="bottle_0_joint"/>
              <geom type="sphere" size=".01"/>
            </body>
            <body name="bottle_1" pos=".02 0 0">
              <freejoint name="bottle_1_joint"/>
              <geom type="sphere" size=".01"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    evaluator = make_task_evaluator(model, "put_plastic_bottles_in_bin")
    assert evaluator is not None

    # Rotating about X leaves both centres fixed in the tub. Local +Y is up at 90°.
    half_angles = np.deg2rad([90, 60, 10, 0, -90, 90]) / 2
    poses = np.tile(model.qpos0, (len(half_angles), 1))
    poses[:, 3] = np.cos(half_angles)
    poses[:, 4] = np.sin(half_angles)
    poses[-1, model.joint("bottle_1_joint").qposadr[0]] = 0.3

    result = evaluator.evaluate_qpos_batch(poses)
    np.testing.assert_array_equal(
        result.success, [True, True, False, False, False, False]
    )
    np.testing.assert_array_equal(result.reward, [1, 1, 0, 0, 0, 0.5])
    np.testing.assert_array_equal(
        result.metrics["num_bottles_in_bin"], [2, 2, 0, 0, 0, 1]
    )
    np.testing.assert_array_equal(
        result.metrics["ever_success"], [True, True, False, False, False, False]
    )

    spec = get_task_spec("put_plastic_bottles_in_bin")
    legacy = make_task_evaluator(
        model, replace(spec, evaluator_options=(("bin_upright_z_min", -1),))
    )
    assert legacy is not None
    assert legacy is not None
    np.testing.assert_array_equal(
        legacy.evaluate_qpos_batch(poses).success, [True, True, True, True, True, False]
    )
