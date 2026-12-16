"""Real-emulator checks plus focused mutable-frame / API boundary checks."""
import unittest

import numpy as np

from src.mario_env import MarioEnv, _preprocess, _step_result


class EnvironmentTests(unittest.TestCase):
    def test_owned_observations_and_time_limit(self):
        env = MarioEnv({'reset_noops': 0, 'max_episode_steps': 2}, seed=3)
        try:
            obs = env.reset()
            self.assertEqual(obs.shape, (4, 84, 84))
            self.assertEqual(obs.dtype, np.uint8)
            before = obs.copy()
            rgb = env.rgb_frame()
            self.assertEqual(rgb.shape, (240, 256, 3))
            next_obs, reward, terminal, truncated, info = env.step(1)
            np.testing.assert_array_equal(obs, before)
            np.testing.assert_array_equal(next_obs[:3], before[1:])
            self.assertFalse(terminal or truncated)
            self.assertEqual(info['frames_executed'], 4)
            self.assertEqual(reward, info['raw_reward'] / 10)
            _, _, terminal, truncated, info = env.step(1)
            self.assertFalse(terminal)
            self.assertTrue(truncated)
            self.assertEqual(info['end_reason'], 'decision_time_limit')
            self.assertEqual(info['episode_frames'], 8)
            self.assertEqual(info['reset_frames'], 0)
            with self.assertRaises(RuntimeError):
                env.step(1)
            env.reset()
            self.assertEqual(env.max_x, 0)
        finally:
            env.close()

    def test_seed_and_reset_noops(self):
        environments = [MarioEnv({'reset_noops': 30}, seed=19) for _ in range(2)]
        try:
            first, second = environments
            np.testing.assert_array_equal(first.reset(), second.reset())
            self.assertEqual(first.reset_frames, second.reset_frames)
            self.assertGreaterEqual(first.reset_frames, 0)
            self.assertLessEqual(first.reset_frames, 30)
            for action in [1, 2, 3, 4, 5, 0, 6] * 3:
                a, b = first.step(action), second.step(action)
                np.testing.assert_array_equal(a[0], b[0])
                self.assertEqual(a[1:], b[1:])
                if a[2] or a[3]:
                    break
        finally:
            for env in environments:
                env.close()

    def test_death_is_terminal(self):
        env = MarioEnv({'reset_noops': 0, 'max_episode_steps': 1000}, seed=7)
        try:
            env.reset()
            for _ in range(1000):
                _, _, terminated, truncated, info = env.step(1)  # walk into first enemy
                if terminated or truncated:
                    break
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertFalse(info['flag_get'])
            self.assertEqual(info['end_reason'], 'death')
        finally:
            env.close()

    def test_shared_emulator_frame_is_copied(self):
        frame = np.full((240, 256, 3), 25, dtype=np.uint8)
        saved, *_ = _step_result((frame, 1, False, {}))
        frame[:] = 200
        self.assertEqual(int(saved[0, 0, 0]), 25)

    def test_old_api_truncation_keeps_bootstrap(self):
        frame = np.zeros((240, 256, 3), dtype=np.uint8)
        _, _, terminal, truncated, _ = _step_result((frame, 0, True, {'TimeLimit.truncated': True}))
        self.assertFalse(terminal)
        self.assertTrue(truncated)

    def test_last_two_frames_pooled_even_on_early_termination(self):
        env = MarioEnv({'reset_noops': 0}, seed=1)
        try:
            env.reset()
            # Reuse a single buffer exactly as nes-py does. Returning on frame
            # three should pool frames two and three, not stale fourth frames.
            buffer = np.zeros((240, 256, 3), dtype=np.uint8)
            count = [0]
            def fake_step(action):
                count[0] += 1
                buffer[:] = 0
                buffer[:, :128 if count[0] == 2 else 256] = 100 if count[0] == 2 else 50
                return buffer, count[0], count[0] == 3, {'life': 2, 'time': 300, 'x_pos': 40}
            env._env.step = fake_step
            obs, reward, terminal, truncated, info = env.step(0)
            expected = np.full((240, 256, 3), 50, dtype=np.uint8)
            expected[:, :128] = 100
            np.testing.assert_array_equal(obs[-1], _preprocess(expected))
            self.assertTrue(terminal)
            self.assertFalse(truncated)
            self.assertEqual(info['frames_executed'], 3)
            self.assertEqual(info['raw_reward'], 6)
            self.assertAlmostEqual(reward, 0.6)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
