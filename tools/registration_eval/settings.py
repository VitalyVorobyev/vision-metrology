"""Estimator configurations shared by the evaluators.

`check=False` keeps the regional statistics but disables their decision, for diagnosis:
the χ² limit becomes unreachable, so `region_error` and `region_chi2` are still reported.
"""
import vision_metrology as vm

UNREACHABLE = 1e30


def _disable(cfg):
    check = cfg.region_check or vm.RegionCheck()
    check.max_chi2 = UNREACHABLE
    cfg.region_check = check
    return cfg


def _override(cfg, max_chi2, bias_floor_px):
    if max_chi2 is None and bias_floor_px is None:
        return cfg
    check = cfg.region_check
    if max_chi2 is not None:
        check.max_chi2 = max_chi2
    if bias_floor_px is not None:
        check.bias_floor_px = bias_floor_px
    cfg.region_check = check
    return cfg


def translation_config(check=True, max_chi2=None, bias_floor_px=None):
    """Defaults; optional RegionCheck overrides, then the decision disabled if asked."""
    cfg = _override(vm.TranslationConfig(), max_chi2, bias_floor_px)
    return cfg if check else _disable(cfg)


def describe_translation(cfg):
    names = ('search_radius', 'min_support', 'min_score', 'min_margin')
    out = {name: getattr(cfg, name) for name in names}
    c = cfg.region_check
    out['region_check'] = None if c is None else {'max_chi2': c.max_chi2,
                                                  'bias_floor_px': c.bias_floor_px}
    out['tuning'] = {name: getattr(cfg.tuning, name) for name in
                     ('max_levels', 'iterations', 'tolerance', 'huber', 'min_texture')}
    return out
