"""Tunable training augmentations for the tuning-asymmetry experiment.

Every method exposes a small set of knobs that control augmentation
hardness, so each one can get the same hyperopt budget IDBH got.

`params` is a dict (parsed from --aug-params JSON). Missing keys fall back
to the method's published default, so `{}` reproduces the untuned baseline.
"""
import torch as tc
import torchvision.transforms as T

from src.data.idbh import CropShift, ColorShape


# Published / paper defaults. These are evaluated as the first hyperopt trial
# so the untuned baseline is measured under exactly the same proxy protocol.
DEFAULTS = {
    'idbh':           {'crop_max': 11, 'erase_p': 0.5},        # IDBH cifar10-weak
    'autoaugment':    {'geo_prob': 1.0, 'geo_mag': 1.0,        # AA CIFAR10 policy,
                       'app_prob': 1.0, 'app_mag': 1.0},       # scaled per op category
    'trivialaugment': {'p': 1.0, 'mag_scale': 1.0},            # TrivialAugmentWide
    'cutout':         {'p': 1.0, 'size': 16},                  # DeVries & Taylor, 16x16
}


def _scale_bins(num_bins, mag_scale):
    """Map bin index i -> round(i * mag_scale), clamped to the top bin.

    In torchvision's AA/TA spaces, a higher bin index always means a harder op
    (incl. posterize/solarize), so this scales hardness consistently:
    mag_scale < 1 restricts sampling to the easier bins, > 1 piles mass on the
    hardest bin.
    """
    idx = (tc.arange(num_bins, dtype=tc.float) * mag_scale).round().long()
    return idx.clamp(0, num_bins - 1)


# Geometric ops move pixels; every other AA op only changes appearance
# (Brightness, Color, Contrast, Sharpness, Solarize, Posterize, Invert,
#  Equalize, AutoContrast). Invert/Equalize/AutoContrast have no magnitude,
# so only the probability knob affects them.
GEOMETRIC_OPS = {'Rotate', 'ShearX', 'ShearY', 'TranslateX', 'TranslateY'}


class TunableAutoAugment(T.AutoAugment):
    """AutoAugment CIFAR-10 policy with separate probability/magnitude scales
    for geometric and appearance ops. All scales = 1.0 is the original policy."""

    def __init__(self, geo_prob=1.0, geo_mag=1.0, app_prob=1.0, app_mag=1.0):
        super().__init__(policy=T.AutoAugmentPolicy.CIFAR10)

        def scale(name, prob, mag):
            ps, ms = (geo_prob, geo_mag) if name in GEOMETRIC_OPS else (app_prob, app_mag)
            return (name,
                    min(1.0, prob * ps),
                    None if mag is None else max(0, min(9, round(mag * ms))))

        self.policies = [[scale(*op) for op in subpolicy] for subpolicy in self.policies]


class TunableTrivialAugment(T.TrivialAugmentWide):
    def __init__(self, mag_scale=1.0):
        super().__init__()
        self.mag_scale = mag_scale

    def _augmentation_space(self, num_bins, *args, **kwargs):
        space = super()._augmentation_space(num_bins, *args, **kwargs)
        idx = _scale_bins(num_bins, self.mag_scale)
        return {op: (mags[idx] if mags.ndim > 0 else mags, signed)
                for op, (mags, signed) in space.items()}


def _base():
    # Standard CIFAR baseline (Flip + PadCrop) that the non-IDBH methods are
    # stacked on. IDBH replaces PadCrop with CropShift.
    return [T.RandomHorizontalFlip(), T.RandomCrop(32, padding=4, fill=0)]


def build_augmentation(method, params=None):
    if method not in DEFAULTS:
        raise ValueError(f'Unknown augmentation: {method}')
    p = {**DEFAULTS[method], **(params or {})}
    base = _base() if p.pop('base', True) else []

    if method == 'idbh':
        crop_max = int(p['crop_max'])
        return T.Compose([
            T.RandomHorizontalFlip(),
            CropShift(0, crop_max),
            ColorShape('color'),
            T.ToTensor(),
            T.RandomErasing(p=float(p['erase_p'])),
        ])

    if method == 'autoaugment':
        return T.Compose(base + [
            TunableAutoAugment(p['geo_prob'], p['geo_mag'], p['app_prob'], p['app_mag']),
            T.ToTensor(),
        ])

    if method == 'trivialaugment':
        return T.Compose(base + [
            T.RandomApply([TunableTrivialAugment(p['mag_scale'])], p=float(p['p'])),
            T.ToTensor(),
        ])

    if method == 'cutout':
        frac = (float(p['size']) / 32) ** 2
        return T.Compose(base + [
            T.ToTensor(),
            T.RandomErasing(p=float(p['p']), scale=(frac, frac), ratio=(1.0, 1.0), value=0),
        ])
