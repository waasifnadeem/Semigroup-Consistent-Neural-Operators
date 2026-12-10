"""Per-task registry: data loader, default architecture and training hyperparameters.

Each TaskSpec bundles
  data_loader       (n_train, n_test, t_train, t_test, device, cache_dir) -> (train, test, meta)
  backbones         backbone names accepted by models.build_fixed_model / build_step_model
  model_cfg         default architecture, passed to the model builders together with
                    state_channels
  data_cfg          n_train / n_test / t_train / t_test
  train_cfg         epochs, optimiser and consistency-loss settings. lambda_cc, ramp_epochs
                    and warmup_epochs describe the 'ramp' schedule of run.trainer; the
                    fixed-step hybrid_cc variant uses its 'decay' schedule instead, unless
                    the task sets a curriculum (data_only_epochs, cc_short_epochs)
  residual_factory  meta -> Crank-Nicolson residual_fn(u_k, u_kp1, forcing=None); used only by
                    the hybrid_cc variant of fixed-step models

Models are built with spec.dim:  build_fixed_model(spec.dim, backbone, cfg, device).
"""
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class TaskSpec:
    name: str
    dim: str
    label: str
    data_loader: Callable
    backbones: List[str]
    model_cfg: Dict[str, Any]
    data_cfg: Dict[str, Any]
    train_cfg: Dict[str, Any]
    residual_factory: Optional[Callable] = None


BACKBONES = ["fno", "rno", "tc_conv"]


def _advection_spec():
    from setup.tasks.advection_1d.data import load_advection_1d
    from setup.tasks.advection_1d.pde import make_advection_cn_residual

    def residual_factory(meta):
        return make_advection_cn_residual(
            Nx=meta["Nx"], dt=meta["dt"], beta=meta["beta"], L=meta["L"], normalize=True,
        )

    return TaskSpec(
        name="advection_1d", dim="1d", label="Adv-1D",
        data_loader=load_advection_1d,
        backbones=list(BACKBONES),
        model_cfg=dict(modes=32, width=64, n_layers=4),
        data_cfg=dict(n_train=1000, n_test=1000, t_train=50, t_test=100),
        train_cfg=dict(epochs=300, lr=1e-3, batch_size=8, bpe=50,
                       horizon_M=8, n_starts=4, lambda_cc=0.5, lambda_data=1.0,
                       ramp_epochs=30, warmup_epochs=0, lambda_pde=1.0, pde_only_epochs=50,
                       substeps=1, pde_lowpass_modes=None),
        residual_factory=residual_factory,
    )


def _burgers_spec():
    from setup.tasks.burgers_1d.data import load_burgers_1d
    from setup.tasks.burgers_1d.pde import make_burgers_cn_residual

    def residual_factory(meta):
        return make_burgers_cn_residual(Nx=meta["Nx"], dt=meta["dt"], nu=meta.get("nu"))

    return TaskSpec(
        name="burgers_1d", dim="1d", label="Burgers",
        data_loader=load_burgers_1d,
        backbones=list(BACKBONES),
        model_cfg=dict(modes=32, width=64, n_layers=4),
        data_cfg=dict(n_train=2000, n_test=400, t_train=50, t_test=100),
        train_cfg=dict(epochs=2000, lr=1e-3, batch_size=8, bpe=50,
                       horizon_M=8, n_starts=4, lambda_cc=0.5, lambda_data=1.0,
                       ramp_epochs=30, warmup_epochs=0, lambda_pde=1.0, pde_only_epochs=50,
                       substeps=1, pde_lowpass_modes=None),
        residual_factory=residual_factory,
    )


def _cfd_1d_spec():
    from setup.tasks.cfd_1d.data import load_cfd_1d
    from setup.tasks.cfd_1d.pde import make_cfd_cn_residual_normspace

    def residual_factory(meta):
        return make_cfd_cn_residual_normspace(
            Nx=meta["Nx"], dt=meta["dt"], mean=meta["mean"], std=meta["std"],
            lowpass_modes=16, normalize=True,
        )

    return TaskSpec(
        name="cfd_1d", dim="1d", label="CFD-1D",
        data_loader=load_cfd_1d,
        backbones=list(BACKBONES),
        model_cfg=dict(modes=32, width=64, n_layers=4),
        data_cfg=dict(n_train=2000, n_test=400, t_train=50, t_test=100),
        train_cfg=dict(epochs=500, lr=1e-3, batch_size=16, bpe=50,
                       horizon_M=20, n_starts=4, lambda_cc=0.5, lambda_data=1.0,
                       ramp_epochs=50, lambda_pde=0.5, lambda_phys=0.5,
                       data_only_epochs=100, cc_short_epochs=150, horizon_short=5,
                       substeps=4, pde_lowpass_modes=16),
        residual_factory=residual_factory,
    )


def _diff_sorp_spec():
    from setup.tasks.diff_sorp_1d.data import load_diff_sorp_1d
    from setup.tasks.diff_sorp_1d.pde import make_diff_sorp_cn_residual

    def residual_factory(meta):
        return make_diff_sorp_cn_residual(Nx=meta["Nx"], dt=meta["dt"])

    return TaskSpec(
        name="diff_sorp_1d", dim="1d", label="DS-1D",
        data_loader=load_diff_sorp_1d,
        backbones=list(BACKBONES),
        # The grid channel is needed by rno and tc_conv on this boundary-driven problem;
        # without it they predict a flat field.
        model_cfg=dict(modes=32, width=64, n_layers=4, use_grid=True),
        data_cfg=dict(n_train=800, n_test=200, t_train=50, t_test=100),
        train_cfg=dict(epochs=500, lr=1e-3, batch_size=8, bpe=50,
                       horizon_M=8, n_starts=4, lambda_cc=0.5, lambda_data=1.0,
                       ramp_epochs=30, substeps=1, pde_lowpass_modes=None),
        residual_factory=residual_factory,
    )


def _cfd_2d_spec():
    from setup.tasks.cfd_2d.data import load_cfd_2d
    from setup.tasks.cfd_2d.pde import make_cfd2d_cn_residual_normspace

    def residual_factory(meta):
        return make_cfd2d_cn_residual_normspace(
            Nx=meta["Nx"], dt=meta["dt"], mean=meta["mean"], std=meta["std"],
            lowpass_modes=16, normalize=True,
        )

    return TaskSpec(
        name="cfd_2d", dim="2d", label="NS-2D",
        data_loader=load_cfd_2d,
        backbones=list(BACKBONES),
        model_cfg=dict(modes_x=20, modes_y=20, modes=20, width=32, n_layers=4),
        data_cfg=dict(n_train=800, n_test=200, t_train=10, t_test=20),
        train_cfg=dict(epochs=300, lr=1e-3, batch_size=8, bpe=50,
                       horizon_M=8, n_starts=4, lambda_cc=0.5, lambda_data=1.0,
                       ramp_epochs=30, substeps=1, pde_lowpass_modes=16),
        residual_factory=residual_factory,
    )


def _diff_react_2d_spec():
    from setup.tasks.diff_react_2d.data import load_diff_react_2d
    from setup.tasks.diff_react_2d.pde import make_fhn_cn_residual

    def residual_factory(meta):
        return make_fhn_cn_residual(Nx=meta.get("Nx", 128), dt=meta.get("dt"), lowpass_modes=20)

    return TaskSpec(
        name="diff_react_2d", dim="2d", label="DR-2D",
        data_loader=load_diff_react_2d,
        backbones=list(BACKBONES),
        model_cfg=dict(modes_x=12, modes_y=12, modes=12, width=32, n_layers=4),
        data_cfg=dict(n_train=800, n_test=200, t_train=50, t_test=100),
        # lambda_phys = 0: the residual enters only through PHYSICS_CELLS.
        train_cfg=dict(epochs=400, lr=1e-3, batch_size=8, bpe=50,
                       horizon_M=20, n_starts=4, lambda_cc=0.5, lambda_data=1.0,
                       ramp_epochs=30, lambda_phys=0.0,
                       substeps=1, pde_lowpass_modes=None),
        residual_factory=residual_factory,
    )


_BUILDERS = {
    "advection_1d": _advection_spec,
    "burgers_1d": _burgers_spec,
    "cfd_1d": _cfd_1d_spec,
    "diff_sorp_1d": _diff_sorp_spec,
    "cfd_2d": _cfd_2d_spec,
    "diff_react_2d": _diff_react_2d_spec,
}

TASK_NAMES = list(_BUILDERS.keys())

# Residual weights of the fixed-step hybrid_cc variant, per (task, backbone). The residual is
# used for the spectral backbones on the three tasks below; every other cell trains hybrid_cc
# with the weights of its train_cfg.
_PHYS = dict(lambda_pde=0.25, lambda_phys=0.25)
PHYSICS_CELLS = {
    ("cfd_2d", "fno"): _PHYS,        ("cfd_2d", "rno"): _PHYS,
    ("diff_react_2d", "fno"): _PHYS, ("diff_react_2d", "rno"): _PHYS,
    ("diff_sorp_1d", "fno"): _PHYS,  ("diff_sorp_1d", "rno"): _PHYS,
}

_cache: Dict[str, TaskSpec] = {}


def get_task(name: str) -> TaskSpec:
    if name not in _BUILDERS:
        raise KeyError(f"unknown task {name!r}; choices: {TASK_NAMES}")
    if name not in _cache:
        _cache[name] = _BUILDERS[name]()
    return _cache[name]
