"""Coupled P1 and T2 from Putirka et al. (1996), Table 5."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from aims4pt.model_tools.conventional_model import conventional_model, iterative_model
from aims4pt.data_tools.rocks import get_TAS_rock_types
from aims4pt.model_tools.model_registry import register_model
from aims4pt.utils import normalize_column_names


OXIDES = "SiO2 TiO2 Al2O3 FeO MnO MgO CaO Na2O K2O Cr2O3 P2O5".split()


def _equation_terms(row):
    """Return P1 slope and offset, T2 denominator intercept, and domain status."""
    # Columns F:P (liquid) and T:AC (cpx), with the workbook's row 10 masses.
    masses = np.array([60.0843, 79.8788, 101.961, 71.8464, 70.9375,
                       40.3044, 56.0774, 61.9789, 94.196, 151.9982, 141.937])
    values = {}
    for phase in ("liq", "cpx"):
        wt = np.array([row.get(f"{ox}_{phase}", np.nan) for ox in OXIDES], dtype=float)
        total_fe = row.get(f"FeOt_{phase}", np.nan)
        ferric = row.get(f"Fe2O3_{phase}", np.nan)
        if pd.notna(total_fe):
            wt[3] = total_fe
        elif pd.notna(ferric):
            if not np.isfinite(ferric) or ferric < 0:
                return np.nan, np.nan, np.nan, "invalid oxide abundance"
            wt[3] = (0 if np.isnan(wt[3]) else wt[3]) + ferric * 2 * masses[3] / 159.688
        if np.any(~np.isfinite(wt[[0, 2, 5, 6, 7]])):
            return np.nan, np.nan, np.nan, "missing required major oxide"
        if np.isinf(wt).any() or np.any(wt < 0):
            return np.nan, np.nan, np.nan, "invalid oxide abundance"
        wt = np.nan_to_num(wt)
        values[phase] = wt / masses
    liq = values["liq"] * [1, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2]
    if liq.sum() <= 0 or values["cpx"][:10].sum() <= 0:
        return np.nan, np.nan, np.nan, "empty composition"
    liq /= liq.sum()
    cpx = values["cpx"][:10]
    cpx = cpx * (6 / np.dot(cpx, [2, 2, 3, 1, 1, 1, 1, 1, 1, 3]))
    al_iv = 2 - cpx[0]
    al_vi = max(2 * cpx[2] - al_iv, 0)
    na = 2 * cpx[7]
    jd = min(na, al_vi)
    cats = max(al_vi - na, 0)
    dihd = max(cpx[6] - max((al_iv - cats) / 2, 0) - cats - cpx[9], 0)
    si, al, fe, mg, ca, na_liq = liq[[0, 2, 3, 5, 6, 7]]
    if min(jd, si, al, na_liq) <= 0:
        return np.nan, np.nan, np.nan, "undefined exchange logarithm"
    fk = math.log(jd / (si**2 * na_liq * al))
    slope = (299 + 36.4 * fk) / 10000
    offset = -54.3 + 367 * na_liq * al
    if min(dihd, mg, ca) <= 0:
        return slope, offset, np.nan, "undefined exchange logarithm"
    fl = math.log(jd * ca * (fe + mg) / (dihd * na_liq * al))
    intercept = 6.59 - 0.16 * fl - 0.65 * math.log(mg / (mg + fe)) + 0.23 * math.log(ca)
    return slope, offset, intercept, "valid"


def solve_pair(row):
    """Evaluate the audited pair with sequential P1/T2 updates."""
    slope, offset, intercept, status = _equation_terms(row)
    if status != "valid":
        return None, None, status
    pressure = 5.0
    for _ in range(100):
        denominator = intercept - 0.02 * pressure
        if denominator <= 0:
            break
        temperature = 10000 / denominator
        next_pressure = offset + slope * temperature
        if abs(pressure - next_pressure) < 1e-9:
            return next_pressure, temperature - 273.15, "converged"
        pressure = next_pressure
    return None, None, "did not converge"


def predict_pairs(compositions):
    """Solve paired analyses without using observed pressure or temperature."""
    return pd.DataFrame(
        [solve_pair(row) for _, row in compositions.iterrows()],
        columns=["P1_kbar", "T2_C", "status"],
        index=compositions.index,
    )


def _phase_input(frame, phase):
    """Combine iron species before applying the framework's feature naming."""
    oxides = OXIDES[:-1] if phase == "cpx" else OXIDES
    cols = [f"{ox}_{phase}" for ox in oxides]
    iron = [f"FeOt_{phase}", f"Fe2O3_{phase}"]
    names = cols + iron
    other = "_liq" if phase == "cpx" else "_cpx"
    frame = frame.loc[:, ~frame.columns.str.lower().str.endswith(other)].copy()
    canonical = {name.split("_")[0].lower(): name for name in names}
    canonical.update({key: iron[0] for key in ("feotot", "feototal")})
    def canonical_name(label):
        oxide = label.lower().removesuffix(f"_{phase}")
        return canonical.get(oxide, label)

    frame = frame.rename(columns=canonical_name)
    exact = [name for name in names if name in frame]
    result = frame.reindex(columns=names).copy()
    remaining = [name for name in names if name not in exact]
    if remaining:
        aliases = normalize_column_names(frame.drop(columns=exact), remaining, missing_fill=None)
        result[remaining] = aliases
    feo = result[f"FeO_{phase}"]
    fe_total = feo.fillna(0) + result[iron[1]].fillna(0) * (2 * 71.8464 / 159.688)
    result[iron[0]] = result[iron[0]].fillna(fe_total)
    return result.drop(columns=[f"FeO_{phase}", iron[1]])


class _PutirkaEquation(conventional_model):
    """Input conventions shared by the two 1996 equations."""

    def __init__(self, equation, output, uncertainty):
        major = ["FeOt" if oxide == "FeO" else oxide for oxide in OXIDES]
        columns = [f"{oxide}_cpx" for oxide in major[:-1]]
        columns += [f"{oxide}_liq" for oxide in major]
        super().__init__(f"Putirka et al., 1996 {equation}", {}, columns)
        self.uncertainty = uncertainty
        self.require_water = False
        self.cpx_only = False
        self.if_support_hydrous = True
        folder = Path(__file__).parent / "data" / "Putirka1996" / "datapkl" / output
        self.X_cpx_train_pkl_path = folder / "X_cpx_train.pkl"
        self.X_liq_train_pkl_path = folder / "X_liq_train.pkl"

    def terms(self, X, X_liq):
        if X_liq is None or not X.index.equals(X_liq.index):
            raise ValueError("Supply paired clinopyroxene and liquid frames with matching indices.")
        inputs = pd.concat([_phase_input(X, "cpx"), _phase_input(X_liq, "liq")], axis=1)
        return pd.DataFrame(
            [_equation_terms(row)[:3] for _, row in inputs.iterrows()],
            columns=["slope", "offset", "intercept"], index=X.index, dtype=float,
        )


class P1(_PutirkaEquation):
    """Pressure in kbar at a supplied temperature in degrees Celsius."""

    def __init__(self):
        super().__init__("P1", "P", 1.36)

    def predict(self, X, X_liq=None):
        terms = self.terms(X, X_liq)
        return (terms.offset + terms.slope * (X["T_C"] + 273.15)).rename("P_kbar")


class T2(_PutirkaEquation):
    """Temperature in degrees Celsius at a supplied pressure in kbar."""

    def __init__(self):
        super().__init__("T2", "T", 24.0)

    def predict(self, X, X_liq=None):
        denominator = self.terms(X, X_liq).intercept - 0.02 * X["P_kbar"]
        return (10000 / denominator.where(denominator > 0) - 273.15).rename("T_C")


@register_model
class Putirka1996(iterative_model):
    """Solve T2 and P1 using the framework's coupled-model iteration."""

    cpx_only_models = {}
    cpx_liq_models = {
        "T_models": {"both": ["T2"]},
        "P_models": {"both": ["P1"]},
    }
    model_options = {"T2": T2, "P1": P1}
    model_name_str = "Putirka et al., 1996"
    default_stop_criteria = 1e-12
    requires_joint_solution = True

    def __init__(self, T_P="T", comments=None, *, T_model_name="T2",
                 P_model_name="P1", iteration_max=100, stop_criteria=default_stop_criteria):
        if T_P not in ("P", "T") or (T_model_name, P_model_name) != ("T2", "P1"):
            raise ValueError("Putirka1996 requires T2 and P1, with output T or P.")
        if not isinstance(iteration_max, (int, np.integer)) or iteration_max < 1:
            raise ValueError("iteration_max must be a positive integer.")
        if not np.isfinite(stop_criteria) or stop_criteria < 0:
            raise ValueError("stop_criteria must be finite and non-negative.")
        super().__init__(T_P, T_model_name, P_model_name, iteration_max, stop_criteria, comments)
        self.rock_types = get_TAS_rock_types(self.X_liq_training)

    def initialize_model(self, cpx_training_path=None, cpx_test_path=None,
                         liq_training_path=None, liq_test_path=None):
        equation = self.P_model if self.T_P == "P" else self.T_model
        self.model_name = f"{self.model_name_str} T2; P1"
        self.standard_columns = equation.standard_columns
        self.cpx_names, self.liq_names = equation.cpx_names, equation.liq_names
        self.prediction_column_name = "P_kbar" if self.T_P == "P" else "T_C"
        self.X_cpx_train_pkl_path = equation.X_cpx_train_pkl_path
        self.X_liq_train_pkl_path = equation.X_liq_train_pkl_path
        super().initialize_model(
            cpx_training_path=self.X_cpx_train_pkl_path if cpx_training_path is None else cpx_training_path,
            liq_training_path=self.X_liq_train_pkl_path if liq_training_path is None else liq_training_path,
            cpx_test_path=cpx_test_path, liq_test_path=liq_test_path,
        )

    def switch_PT(self, T_P):
        if T_P not in ("P", "T"):
            raise ValueError("T_P must be P or T.")
        if self.T_P != T_P:
            replacement = type(self)(T_P, self.comments, iteration_max=self.iteration_max,
                                     stop_criteria=self.stop_criteria)
            self.__dict__ = replacement.__dict__
