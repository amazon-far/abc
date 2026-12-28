"""Reward of the multi_drawer_search evaluator while targets are placed in order."""

from types import SimpleNamespace

import mujoco
import numpy as np

from abc_sim.task_eval import make_task_evaluator


def test_placed_target_is_counted_once():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body name="bin" pos=".3 0 .02">
              <freejoint name="drawer_search_goal_bin_joint"/>
              <geom type="box" size=".1 .1 .01"/>
              <site name="drawer_search_goal_region" type="box"
                    pos="0 0 .06" size=".08 .08 .05"/>
            </body>
            <body name="target_0" pos="-.3 -.2 .02">
              <freejoint name="drawer_search_target_joint"/>
              <geom type="box" size=".02 .02 .02"/>
            </body>
            <body name="target_1" pos="-.3 0 .02">
              <freejoint name="target_1_joint"/>
              <geom type="box" size=".02 .02 .02"/>
            </body>
            <body name="target_2" pos="-.3 .2 .02">
              <freejoint name="target_2_joint"/>
              <geom type="box" size=".02 .02 .02"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    joints = ["drawer_search_target_joint", "target_1_joint", "target_2_joint"]
    evaluator = make_task_evaluator(model, "multi_drawer_search")
    assert evaluator is not None
    evaluator.configure_from_randomization(
        model,
        SimpleNamespace(
            metadata={"target_sequence": [{"joint": name} for name in joints]}
        ),
    )

    qpos = model.qpos0.copy()
    bin_adr = model.joint("drawer_search_goal_bin_joint").qposadr[0]
    in_bin = qpos[bin_adr : bin_adr + 3] + [0, 0, 0.06]

    def score():
        return evaluator.evaluate_qpos_batch(qpos[None])

    assert score().reward[0] == 0

    for placed, name in enumerate(joints[:-1], start=1):
        adr = model.joint(name).qposadr[0]
        qpos[adr : adr + 3] = in_bin
        # The evaluation that first sees the placement and the next one score
        # the same state, so they must agree: one more target done, and no
        # progress yet on the one the sequence moves on to.
        first, again = score(), score()
        np.testing.assert_allclose(first.reward, [placed / 3], rtol=1e-6)
        np.testing.assert_allclose(again.reward, [placed / 3], rtol=1e-6)
        for result in (first, again):
            np.testing.assert_array_equal(
                result.metrics["completed_target_count"], [placed]
            )
            np.testing.assert_array_equal(
                result.metrics["current_target_index"], [placed]
            )
            assert not result.success[0]
        # target_in_bin flags the placement itself, on the evaluation that sees it.
        assert first.metrics["target_in_bin"][0]
        assert not again.metrics["target_in_bin"][0]

    adr = model.joint(joints[-1]).qposadr[0]
    qpos[adr : adr + 3] = in_bin
    result = score()
    np.testing.assert_array_equal(result.reward, [1])
    assert result.success[0]
    assert result.metrics["ever_success"][0]
