
import random
from collections import defaultdict

from torch.utils.data import Sampler


class CaseGroupedSampler(Sampler[int]):
    """Shuffle cases and timesteps while keeping each case together."""

    def __init__(
        self,
        dataset,
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.epoch = 0

        self.case_indices = defaultdict(list)

        for index, (case_name, _) in enumerate(dataset.samples):
            self.case_indices[case_name].append(index)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        case_names = list(self.case_indices)
        rng.shuffle(case_names)

        for case_name in case_names:
            indices = self.case_indices[case_name].copy()
            rng.shuffle(indices)

            yield from indices

        self.epoch += 1

    def __len__(self):
        return sum(
            len(indices)
            for indices in self.case_indices.values()
        )