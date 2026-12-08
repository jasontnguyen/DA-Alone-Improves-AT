import torchvision.transforms as T


class TunableAutoAugment(T.AutoAugment):
    def __init__(self, prob_scale=1.0, mag_scale=1.0):
        super().__init__(policy=T.AutoAugmentPolicy.CIFAR10)

        self.policies = [
            [
                (
                    name,
                    min(1.0, probability * prob_scale),
                    None if magnitude is None else
                    max(0, min(9, round(magnitude * mag_scale)))
                )
                for name, probability, magnitude in subpolicy
            ]
            for subpolicy in self.policies
        ]