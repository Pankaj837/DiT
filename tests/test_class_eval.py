import torch

from class_eval import SmallCNN, accuracy, per_class_accuracy


def test_classifier_output_shape():
    assert SmallCNN()(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_accuracy_and_per_class_breakdown():
    class Fixed(torch.nn.Module):
        def forward(self, x):  # always predicts class 3
            return torch.nn.functional.one_hot(torch.full((x.shape[0],), 3), 10).float()

    y = torch.tensor([3, 3, 1, 2])
    acc, hits = accuracy(Fixed(), torch.zeros(4, 3, 32, 32), y)
    assert acc == 0.5
    per_class = per_class_accuracy(hits, y)
    assert per_class[3] == 1.0 and per_class[1] == 0.0 and per_class[2] == 0.0
