import numpy as np

from desk_harness.console.frames import FrameStore, LiveEmbodiment


class _FakeEmb:
    name = "fake"

    def __init__(self):
        self.n = 0

    def reset(self, *, seed=None):
        self.n = 0
        return self._obs()

    def get_obs(self):
        return self._obs()

    def step(self, action):
        self.n += 1
        return self._obs(), 0.0, False, False, {}

    def close(self):
        pass

    def _obs(self):
        img = np.zeros((48, 64, 3), dtype=np.uint8)
        img[:, :, 0] = self.n % 255
        return {"agent_pos": np.zeros(6, dtype=np.float32), "pixels": {"front": img, "wrist": img}}


def test_live_embodiment_updates_store():
    store = FrameStore(min_interval_s=0.0)
    live = LiveEmbodiment(_FakeEmb(), store)
    live.reset(seed=0)
    assert store.get_jpeg("front")
    live.step(np.zeros(6, dtype=np.float32))
    assert "front" in store.cameras()
    jpeg, seq = store.wait_jpeg("front", after_seq=0, timeout=0.2)
    assert jpeg and seq > 0
