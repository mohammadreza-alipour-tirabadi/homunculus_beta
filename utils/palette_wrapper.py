"""
Apply a color LUT (built by build_palette_lut.py) live inside the environment,
so every observation you get from env.step()/env.reset() is already recolored —
no separate post-processing pass needed.

Usage:
    import gymnasium as gym
    import ale_py
    from palette_wrapper import PaletteRemapWrapper

    gym.register_envs(ale_py)
    env = gym.make("ALE/MsPacman-v5", render_mode="rgb_array", frameskip=1)
    env = PaletteRemapWrapper(env, lut_path="lut.json")

    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    # obs is now recolored to match your target palette, automatically.
"""

import json
from pathlib import Path

import numpy as np
import gymnasium as gym


def load_lut(lut_path):
    with open(lut_path) as f:
        raw = json.load(f)
    lut = {}
    for k, v in raw.items():
        r, g, b = (int(x) for x in k.split(","))
        lut[(r, g, b)] = tuple(v)
    return lut


class PaletteRemapWrapper(gym.ObservationWrapper):
    """
    Recolors every (H, W, 3) RGB observation according to a fixed color LUT.

    Fast path: builds a 256^3-entry lookup array once (via packed RGB index),
    so remapping a frame is a single vectorized numpy indexing op regardless
    of how many colors are in the LUT.

    Colors not present in the LUT pass through unchanged.
    """

    def __init__(self, env, lut_path=None, lut=None):
        super().__init__(env)
        if lut is None:
            if lut_path is None:
                raise ValueError("Provide either lut_path or lut")
            lut = load_lut(lut_path)
        self.lut = lut
        self._table = self._build_table(lut)

    @staticmethod
    def _build_table(lut):
        # identity table: table[r,g,b] = (r,g,b) by default
        table = np.indices((256, 256, 256), dtype=np.uint8)
        table = np.moveaxis(table, 0, -1)  # shape (256,256,256,3)
        for (r, g, b), (dr, dg, db) in lut.items():
            table[r, g, b] = (dr, dg, db)
        return table

    def observation(self, observation):
        arr = np.asarray(observation)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            # not an RGB frame (e.g. grayscale/ram obs_type) -> leave untouched
            return observation
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        return self._table[r, g, b]


if __name__ == "__main__":
    # quick smoke test / demo
    import argparse
    import ale_py
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="ALE/MsPacman-v5")
    parser.add_argument("--lut", default="lut.json")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--out_dir", default="./remapped_demo")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gym.register_envs(ale_py)
    env = gym.make(args.game, render_mode="rgb_array", frameskip=1)
    env = PaletteRemapWrapper(env, lut_path=args.lut)

    obs, info = env.reset()
    Image.fromarray(obs).save(out_dir / "frame_000.png")
    for i in range(1, args.steps):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        Image.fromarray(obs).save(out_dir / f"frame_{i:03d}.png")
        if terminated or truncated:
            obs, info = env.reset()

    print(f"Saved {args.steps} recolored frames to {out_dir.resolve()}")
