import unittest
from types import SimpleNamespace
import torch
from softcas.postprocess import check_frozen_classes


def layer(bias, zero):
    conv = torch.nn.Conv2d(3, 2, 1)
    with torch.no_grad():
        conv.weight.fill_(1)
        conv.bias[1] = bias
        if zero:
            conv.weight[1].zero_()
    return torch.nn.Sequential(conv)


class FrozenClassChecks(unittest.TestCase):
    def test_unreachable_only_if_every_scale_is_constant_below_threshold(self):
        head = SimpleNamespace(cv3=[layer(-12, True) for _ in range(3)])
        with self.assertRaisesRegex(ValueError, "rider"):
            check_frozen_classes(head, ("person", "rider"))
        for candidate in (layer(-12, False), layer(-2, True)):
            head.cv3[2] = candidate
            check_frozen_classes(head, ("person", "rider"))

    def test_end_to_end_checks_the_active_classifier(self):
        head = SimpleNamespace(cv3=[layer(-12, False)], one2one_cv3=[layer(-12, True)])
        check_frozen_classes(head, ("person", "rider"))
        with self.assertRaisesRegex(ValueError, "rider"):
            check_frozen_classes(head, ("person", "rider"), end2end=True)
        with self.assertRaisesRegex(ValueError, "classifier"):
            check_frozen_classes(SimpleNamespace(), ("person", "rider"))
