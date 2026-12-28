"""hang_mug_on_mug_rack scoring when one model serves a whole batch of worlds."""

import mujoco
import numpy as np

from abc_sim.batched_env import PerWorldEvaluators
from abc_sim.randomization.core import RandomizationState, SceneRandomizer
from abc_sim.randomization.tasks.mugs import MugTreeRandomizer
from abc_sim.task_eval import make_task_evaluator
from abc_sim.task_specs import get_task_spec

# What the evaluator reads: a static tree with a group-3 collision mesh, and a
# free-jointed mug.
XML = """
<mujoco>
  <asset>
    <mesh name="tree" vertex="-.02 -.02 0  .02 -.02 0  .02 .02 0  -.02 .02 0
                              -.02 -.02 .3  .02 -.02 .3  .02 .02 .3  -.02 .02 .3"/>
  </asset>
  <worldbody>
    <body name="mug_tree" pos=".6 0 .76">
      <geom type="mesh" mesh="tree" group="3"/>
    </body>
    <body name="mug_1" pos=".45 -.3 .8">
      <freejoint name="mug_1_jnt"/>
      <geom type="sphere" size=".03"/>
    </body>
  </worldbody>
</mujoco>
"""


class TreeRandomizer(SceneRandomizer):
    """MugTreeRandomizer's tree perturbation, without its mesh reloads."""

    perturbations = [MugTreeRandomizer._tree_perturbation]


def _hanging_on(model, tree_pos):
    """A qpos with the mug on the trunk axis of a tree at ``tree_pos``, mid height."""
    qpos = model.qpos0.copy()
    adr = model.joint("mug_1_jnt").qposadr[0]
    qpos[adr : adr + 3] = [tree_pos[0], tree_pos[1], tree_pos[2] + 0.15]
    return qpos


def test_each_world_is_scored_against_its_own_tree():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    spec = get_task_spec("hang_mug_on_mug_rack")
    randomizer = TreeRandomizer()

    # A batch resets its worlds one after another through the same model; the
    # tree is a static body, so each reset overwrites its pose in that model.
    states = []
    for seed in (20260511, 20260513):
        mujoco.mj_resetData(model, data)
        states.append(randomizer.randomize(model, data, seed=seed))
    trees = [np.array(state.object_states["mug_tree"]["pos"]) for state in states]
    hang_radius = make_task_evaluator(model, spec).hang_radius_m
    assert np.linalg.norm(trees[0][:2] - trees[1][:2]) > hang_radius

    evaluators = PerWorldEvaluators(model, spec, num_worlds=2)
    evaluators.reset(model, states)

    own = np.stack([_hanging_on(model, tree) for tree in trees])
    result = evaluators.evaluate_qpos_batch(own.astype(np.float32))
    assert result.metrics["num_mugs_hanging"].tolist() == [1, 1]
    assert result.success.tolist() == [True, True]

    # A mug at the other world's tree is nowhere near this world's.
    other = evaluators.evaluate_qpos_batch(own[::-1].astype(np.float32))
    assert other.success.tolist() == [False, False]


def test_tree_pose_comes_from_the_model_without_a_recorded_one():
    model = mujoco.MjModel.from_xml_string(XML)
    evaluator = make_task_evaluator(model, "hang_mug_on_mug_rack")
    tree = np.array([0.45, 0.2, 0.76])
    model.body_pos[model.body("mug_tree").id] = tree
    evaluator.configure_from_randomization(
        model, RandomizationState(seed=0, object_states={})
    )

    qpos = _hanging_on(model, tree)[None].astype(np.float32)
    assert evaluator.evaluate_qpos_batch(qpos).success.tolist() == [True]
