"""Putirka et al. (2003) coupled cpx-liquid barometer A and thermometer B."""

from pathlib import Path

import numpy as np
import pandas as pd

from aims4pt.model_tools.Putirka1996 import _phase_input
from aims4pt.data_tools.rocks import get_TAS_rock_types
from aims4pt.model_tools.conventional_model import conventional_model, iterative_model
from aims4pt.model_tools.model_registry import register_model


DATA = Path(__file__).parent / "data" / "Putirka2003"
# Workbook row 10, in the order of the liquid oxide input cells F:P.
MASSES = pd.Series({
    "SiO2": 60.0843, "TiO2": 79.8788, "Al2O3": 101.961, "FeOt": 71.8464,
    "MnO": 70.9375, "MgO": 40.3044, "CaO": 56.0774, "Na2O": 61.9789,
    "K2O": 94.196, "Cr2O3": 151.9982, "P2O5": 141.937,
})


def _moles(frame, phase):
    wt = _phase_input(frame, phase)
    wt.columns = wt.columns.str.removesuffix(f"_{phase}")
    required = ["SiO2", "Al2O3", "MgO", "CaO", "Na2O"]
    valid = wt[required].notna().all(axis=1) & ~wt.lt(0).any(axis=1) & ~np.isinf(wt).any(axis=1)
    return wt.fillna(0).div(MASSES[wt.columns]).where(valid, axis=0)


def _components(cpx, liquid):
    """Convert oxide wt% into six-oxygen cpx components and liquid cation fractions."""
    if liquid is None or not liquid.index.equals(cpx.index):
        raise ValueError("Clinopyroxene and liquid inputs must have matching indices.")
    c = _moles(cpx, "cpx")
    l = _moles(liquid, "liq")
    oxygen = c.sum(axis=1) + c.SiO2 + c.TiO2 + 2 * (c.Al2O3 + c.Cr2O3)
    c = c.mul(6 / oxygen.where(oxygen > 0), axis=0)
    al_iv = 2 - c.SiO2
    al_vi = (2 * c.Al2O3 - al_iv).clip(lower=0)
    jd = np.minimum(2 * c.Na2O, al_vi)
    cats = al_vi - jd
    dihd = c.CaO - cats - (al_iv - cats).clip(lower=0) / 2 - c.Cr2O3
    l[["Al2O3", "Na2O", "K2O", "Cr2O3", "P2O5"]] *= 2
    total = l.sum(axis=1)
    return jd, dihd, l.div(total.where(total > 0), axis=0)


def _log(value):
    return np.log(value.where((value > 0) & np.isfinite(value)))


class _Equation(conventional_model):
    def __init__(self, equation, output, uncertainty):
        columns = [f"{oxide}_cpx" for oxide in MASSES.index.drop("P2O5")]
        columns += [f"{oxide}_liq" for oxide in MASSES.index]
        super().__init__(f"Putirka et al., 2003 {equation}", {}, columns)
        self.uncertainty = uncertainty
        self.cpx_only = self.require_water = False
        self.if_support_hydrous = True
        folder = DATA / "datapkl" / output
        self.X_cpx_train_pkl_path = folder / "X_cpx_train.pkl"
        self.X_liq_train_pkl_path = folder / "X_liq_train.pkl"


class A(_Equation):
    """Pressure in kbar, using input temperature in degrees Celsius."""

    def __init__(self):
        super().__init__("A", "P", 1.7)

    def predict(self, X, X_liq=None):
        jd, _, l = _components(X, X_liq)
        kelvin = X["T_C"] + 273.15
        mg_number = l.MgO / (l.MgO + l.FeOt)
        exchange = _log(jd / (l.SiO2**2 * l.Na2O * l.Al2O3))
        p = (-88.3 + kelvin * (0.00282 * exchange + 0.0219)
             - 25.1 * _log(l.CaO * l.SiO2) + 12.4 * _log(l.CaO) + 7.03 * mg_number)
        return p.where((kelvin > 0) & np.isfinite(p)).rename("P_kbar")


class B(_Equation):
    """Temperature in degrees Celsius, using input pressure in kbar."""

    def __init__(self):
        super().__init__("B", "T", 34.0)

    def predict(self, X, X_liq=None):
        jd, dihd, l = _components(X, X_liq)
        fm = l.FeOt + l.MgO
        exchange = _log(jd * l.CaO * fm / (dihd * l.Na2O * l.Al2O3))
        denominator = (4.6 - 0.437 * exchange - 0.654 * _log(l.MgO / fm)
                       - 0.326 * _log(l.Na2O) - 0.92 * _log(l.SiO2)
                       + 0.274 * _log(jd) - 0.00632 * X["P_kbar"])
        return (10000 / denominator.where((denominator > 0) & np.isfinite(denominator))
                - 273.15).rename("T_C")


@register_model
class Putirka2003(iterative_model):
    """Solve equations B and A together, with target-specific calibration data."""

    model_name_str = "Putirka et al., 2003"
    model_options = {"B": B, "A": A}
    cpx_only_models = {}
    cpx_liq_models = {"T_models": {"both": ["B"]}, "P_models": {"both": ["A"]}}
    requires_joint_solution = True
    default_stop_criteria = 1e-10

    def __init__(self, T_P="T", comments=None, *, T_model_name="B", P_model_name="A",
                 iteration_max=100, stop_criteria=default_stop_criteria):
        if T_P not in ("P", "T") or (T_model_name, P_model_name) != ("B", "A"):
            raise ValueError("Putirka2003 requires equations B and A, with output P or T.")
        if not isinstance(iteration_max, (int, np.integer)) or iteration_max < 1:
            raise ValueError("iteration_max must be a positive integer.")
        if not np.isfinite(stop_criteria) or stop_criteria < 0:
            raise ValueError("stop_criteria must be finite and non-negative.")
        super().__init__(T_P, T_model_name, P_model_name, iteration_max, stop_criteria, comments)
        self.rock_types = get_TAS_rock_types(self.X_liq_training)

    def initialize_model(self, cpx_training_path=None, cpx_test_path=None,
                         liq_training_path=None, liq_test_path=None):
        equation = self.P_model if self.T_P == "P" else self.T_model
        self.model_name = f"{self.model_name_str} B; A"
        self.standard_columns = equation.standard_columns
        self.cpx_names, self.liq_names = equation.cpx_names, equation.liq_names
        self.prediction_column_name = "P_kbar" if self.T_P == "P" else "T_C"
        self.X_cpx_train_pkl_path = equation.X_cpx_train_pkl_path
        self.X_liq_train_pkl_path = equation.X_liq_train_pkl_path
        super().initialize_model(
            cpx_training_path or self.X_cpx_train_pkl_path, cpx_test_path,
            liq_training_path or self.X_liq_train_pkl_path, liq_test_path,
        )

    def switch_PT(self, T_P):
        if T_P not in ("P", "T"):
            raise ValueError("T_P must be P or T.")
        if self.T_P != T_P:
            replacement = type(self)(T_P, self.comments, iteration_max=self.iteration_max,
                                     stop_criteria=self.stop_criteria)
            self.__dict__ = replacement.__dict__
