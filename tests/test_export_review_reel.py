"""The --concat-review-mp4 reel of deploy.recording.export."""

import numpy as np
import pytest

# The exporter imports the deploy extra's h5py and opencv at module level.
pytest.importorskip("h5py")
pytest.importorskip("cv2")

import imageio.v2 as imageio  # noqa: E402

from deploy.recording.export import (  # noqa: E402
    ExportConfig,
    _write_review_reel,
    _write_val,
)

FRAMES = 6


@pytest.mark.parametrize("val_mode", ["same_as_train", "split"])
def test_review_reel_holds_each_episode_once(tmp_path, val_mode):
    train = tmp_path / "train"
    episodes = ["episode_a", "episode_b"]
    for name in episodes:
        (train / name).mkdir(parents=True)
        video = train / name / "combined_camera-images-rgb.mp4"
        with imageio.get_writer(str(video), fps=30, macro_block_size=1) as writer:
            for _ in range(FRAMES):
                writer.append_data(np.full((48, 64, 3), 128, dtype=np.uint8))
    summary = {"exported_episodes": [{"episode_id": name} for name in episodes]}
    cfg = ExportConfig(
        input_pattern="unused", output_dir=str(tmp_path), val_mode=val_mode
    )

    _write_val(cfg, tmp_path, train, summary)
    _write_review_reel(tmp_path, summary)

    listed = (tmp_path / "review_concat.txt").read_text().splitlines()
    assert len(listed) == len(episodes)
    reel = imageio.get_reader(str(tmp_path / "all_episodes.mp4"))
    assert reel.count_frames() == len(episodes) * FRAMES
