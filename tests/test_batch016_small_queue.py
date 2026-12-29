"""CPU-only coverage of seed pinning and safe dispatch in the small-model supplement."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_batch016_small as queue


class SmallQueueTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(max_neural_per_card=5, max_gpu6=4, stagger=25)
        self.policy = dict(min_launch_free_mib=20480, stable_samples=2)

    def ready(self, active=(), gpu=3, uuid="GPU-test", free=20480, last=0, count=1):
        return queue.gpu_ready({gpu: (uuid, free)}, dict(gpu=gpu, gpu_uuid="GPU-test"),
                               self.policy, active, last, count, self.plan)

    def test_device_filter_and_seed_assignment(self):
        with patch.object(queue, "smi", return_value=[["6", "GPU-A", "21611"]]) as smi:
            self.assertEqual(queue.devices(), {6: ("GPU-A", 21611)})
            smi.assert_called_once_with("3,4,5,6", "--query-gpu=index,uuid,memory.free")
        self.assertEqual(queue.GPUS, {7: 3, 2025: 4, 3407: 5, 42: 6})
        self.assertEqual(set(queue.METHODS), {*queue.ORDER, queue.TREE})
        self.assertEqual(len(queue.ORDER), len(queue.PARAMS))

    def test_free_memory_and_device_identity(self):
        self.assertEqual(self.ready(count=0), (1, False))
        self.assertEqual(self.ready(), (2, True))
        self.assertEqual(self.ready(free=20479), (0, False))
        self.assertEqual(self.ready(uuid="GPU-wrong"), (0, False))
        with patch.object(queue.time, "time", return_value=1000):
            self.assertEqual(self.ready(last=976), (0, False))
            self.assertEqual(self.ready(last=975), (2, True))

    def test_wait_for_initialization_and_per_gpu_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.assertEqual(self.ready([run]), (0, False))
            (run / "compute_profile.json").touch()
            self.assertEqual(self.ready([run] * 4, gpu=6), (0, False))
            self.assertEqual(self.ready([run] * 4, gpu=3), (2, True))
            self.assertEqual(self.ready([run] * 5, gpu=4), (0, False))
