"""
ROGII Wellbore Geology Prediction — core data layer + CV harness + oracle ladder.

Назначение
----------
Этот модуль — «линейка» (ruler) для всех экспериментов. Он НЕ содержит модели.
Он даёт:

  1. Загрузку данных в единый in-memory формат (`load_wells`).
  2. Точный контракт валидации, повторяющий inference соревнования
     (`OuterCV`, `evaluate_adapter`).
  3. Лестницу ораклов — верхние границы для каждого класса моделей
     (`oracle_ladder`). Все числа в docstring ниже ИЗМЕРЕНЫ на 773 train-скважинах.
  4. Оценку шума Public LB бутстрэпом (`lb_noise_band`) — чтобы не гоняться
     за дельтами внутри шума.
  5. Генератор pseudo-PS аугментации с ПОЛНЫМ пересчётом префиксных признаков
     (`pseudo_ps_cuts`).

Проверенные факты (воспроизводятся функциями этого файла):

  * TVT ≡ ANCC − Z + C_well, где C_well — константа на скважину.
    std(TVT − (ANCC − Z)) = 0.0065 ft по всем 773 скважинам (это шум округления
    до 2 знаков). Значит цель полностью определяется одной структурной
    поверхностью и известной траекторией.
  * PS (Prediction Start) = первая строка бокового ствола; наклон в PS = 90.2°.
    TVT_input — всегда непрерывный префикс (0 исключений из 773).
  * Пулинговый per-row RMSE на скрытом суффиксе (773 скважины):

        flat  (TVT = последний известный)                15.910
        oracle: лучшая константа                          9.035
        oracle: лучший наклон (заякорен)                  8.505
        oracle: свободная прямая                          6.697
        oracle: квадрат                                   5.342
        oracle: куб                                       4.424
        oracle: полином 5                                 3.282
        oracle: полином 8                                 2.317

    Public LB #1 = 4.679, LB #10 = 5.354 (на 2026-07-28).
    То есть топ-решения восстанавливают траекторию на уровне «куб», а порог
    топ-10 ≈ уровень «квадрат». Это и есть цель.

  * Шум Public LB (52 скважины) при уровне ошибки ~5 ft: sd ≈ 0.43,
    90% интервал ≈ ±0.7. Полный train CV (773 скважины): sd ≈ 0.12.
    → CV на всех 773 скважинах в 3.6 раза точнее Public LB. Никогда не
      принимать решения по дельте LB меньше 0.7.

Автор: research handoff package.
"""

from __future__ import annotations

import os
import glob
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# 1. Данные
# ----------------------------------------------------------------------------

HW_COLS = ["MD", "X", "Y", "Z", "TVT", "GR", "TVT_input"]
GEO_COLS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]  # train only!


@dataclass
class Well:
    """Одна горизонтальная скважина + её typewell.

    Все массивы имеют длину n (число строк horizontal_well.csv), кроме
    typewell-массивов.

    ВАЖНО про легальность признаков на inference:
      * MD, X, Y, Z, GR, TVT_input      — есть и в train, и в hidden test.
      * ANCC..BUDA, TVT                 — ТОЛЬКО train. Использовать как
                                          источник структурной поверхности для
                                          соседних train-скважин можно, как
                                          признак самой предсказываемой
                                          скважины — нельзя.
      * typewell (TVT, GR, Geology)     — есть и в test.
    """

    wid: str
    MD: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    Z: np.ndarray
    GR: np.ndarray
    TVT_input: np.ndarray
    ps: int                      # число известных строк; суффикс = [ps:]
    hd: np.ndarray               # накопленное горизонтальное смещение, ft
    tw_tvt: Optional[np.ndarray] = None
    tw_gr: Optional[np.ndarray] = None
    tw_geo: Optional[np.ndarray] = None
    TVT: Optional[np.ndarray] = None      # target, только train
    ANCC: Optional[np.ndarray] = None     # только train
    meta: dict = field(default_factory=dict)

    # -- удобные производные ------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.MD)

    @property
    def anchor_idx(self) -> int:
        return self.ps - 1

    @property
    def anchor_tvt(self) -> float:
        return float(self.TVT_input[self.ps - 1])

    @property
    def lat(self) -> slice:
        return slice(self.ps, self.n)

    @property
    def dh(self) -> np.ndarray:
        """Горизонтальное смещение от якоря для строк суффикса."""
        return self.hd[self.lat] - self.hd[self.anchor_idx]

    def gr_filled(self) -> np.ndarray:
        """GR с линейной интерполяцией пропусков.

        GR пропущен в среднем на 28% строк, но пропуски — короткие серии
        (медиана 1-2 строки): это разная частота дискретизации инструмента,
        а не отсутствие данных. Интерполяция безопасна и обязательна.
        """
        g = self.GR.astype(float).copy()
        ok = np.isfinite(g)
        if ok.sum() < 2:
            return np.full_like(g, np.nan)
        return np.interp(np.arange(self.n), np.flatnonzero(ok), g[ok])


def _hdist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def load_wells(
    data_dir: str,
    split: str = "train",
    merged_csv: Optional[str] = None,
    cache: Optional[str] = None,
) -> Dict[str, Well]:
    """Загрузить все скважины.

    Поддерживает два источника:
      * `data_dir/{split}/{wid}__horizontal_well.csv` + `__typewell.csv`
        (официальная раскладка соревнования);
      * `merged_csv` — один склеенный csv с колонкой `well_id` (быстрее),
        typewell при этом всё равно берётся из per-well файлов.
    """
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)

    wells: Dict[str, Well] = {}

    def _add(wid: str, hw: pd.DataFrame):
        ps = int(np.isfinite(hw["TVT_input"].values).sum())
        w = Well(
            wid=wid,
            MD=hw["MD"].values.astype(np.float64),
            X=hw["X"].values.astype(np.float64),
            Y=hw["Y"].values.astype(np.float64),
            Z=hw["Z"].values.astype(np.float64),
            GR=hw["GR"].values.astype(np.float64),
            TVT_input=hw["TVT_input"].values.astype(np.float64),
            ps=ps,
            hd=_hdist(hw["X"].values, hw["Y"].values),
            TVT=hw["TVT"].values.astype(np.float64) if "TVT" in hw else None,
            ANCC=hw["ANCC"].values.astype(np.float64) if "ANCC" in hw else None,
        )
        wells[wid] = w

    if merged_csv:
        df = pd.read_csv(merged_csv)
        for wid, g in df.groupby("well_id"):
            _add(str(wid), g.reset_index(drop=True))
    else:
        for f in sorted(glob.glob(os.path.join(data_dir, split, "*__horizontal_well.csv"))):
            wid = os.path.basename(f).split("__")[0]
            _add(wid, pd.read_csv(f))

    # typewells
    for wid, w in wells.items():
        p = os.path.join(data_dir, split, f"{wid}__typewell.csv")
        if os.path.exists(p):
            tw = pd.read_csv(p)
            w.tw_tvt = tw["TVT"].values.astype(np.float64)
            w.tw_gr = tw["GR"].values.astype(np.float64)
            w.tw_geo = tw["Geology"].values if "Geology" in tw else None

    if cache:
        with open(cache, "wb") as f:
            pickle.dump(wells, f)
    return wells


# ----------------------------------------------------------------------------
# 2. Метрика
# ----------------------------------------------------------------------------

def pooled_rmse(pred_by_well: Dict[str, np.ndarray],
                wells: Dict[str, Well]) -> float:
    """Пулинговый per-row RMSE по скрытым суффиксам — та же метрика, что LB."""
    sse, n = 0.0, 0
    for wid, p in pred_by_well.items():
        t = wells[wid].TVT[wells[wid].lat]
        p = np.asarray(p, dtype=float)
        assert p.shape == t.shape, f"{wid}: {p.shape} vs {t.shape}"
        sse += float(np.sum((p - t) ** 2))
        n += t.size
    return float(np.sqrt(sse / max(n, 1)))


def per_well_rmse(pred_by_well, wells) -> pd.DataFrame:
    rows = []
    for wid, p in pred_by_well.items():
        t = wells[wid].TVT[wells[wid].lat]
        e = np.asarray(p, float) - t
        rows.append(dict(wid=wid, nlat=t.size, rmse=float(np.sqrt(np.mean(e ** 2))),
                         bias=float(e.mean()), sse=float((e ** 2).sum())))
    return pd.DataFrame(rows).sort_values("sse", ascending=False)


# ----------------------------------------------------------------------------
# 3. Лестница ораклов — потолки для классов моделей
# ----------------------------------------------------------------------------

def oracle_ladder(wells: Dict[str, Well], degrees=(0, 1, 2, 3, 5, 8)) -> pd.DataFrame:
    """Верхние границы качества.

    Возвращает пулинговый RMSE для:
      flat        — TVT = последний известный (реальный baseline);
      anch_slope  — TVT = anchor + s*dh, лучший s (1 dof, заякорено);
      poly{k}     — лучший полином степени k от dh (k+1 dof, свободный).

    Смысл: любая модель, которая по сути предсказывает «прямую на скважину»,
    физически не может опуститься ниже poly1 = 6.70. Топ-10 требует
    качества между poly2 (5.34) и poly3 (4.42).
    """
    rec = []
    for wid, w in wells.items():
        if w.TVT is None:
            continue
        dh, y = w.dh, w.TVT[w.lat] - w.anchor_tvt
        r = dict(wid=wid, nlat=y.size, flat=float(np.sqrt(np.mean(y ** 2))))
        s = float(dh @ y / (dh @ dh))
        r["anch_slope"] = float(np.sqrt(np.mean((y - s * dh) ** 2)))
        r["slope_opt_per1000"] = s * 1000
        for k in degrees:
            A = np.polyfit(dh, y, k)
            r[f"poly{k}"] = float(np.sqrt(np.mean((y - np.polyval(A, dh)) ** 2)))
        rec.append(r)
    R = pd.DataFrame(rec)
    wt = R.nlat.values
    out = {c: float(np.sqrt((R[c].values ** 2 * wt).sum() / wt.sum()))
           for c in R.columns if c not in ("wid", "nlat", "slope_opt_per1000")}
    return pd.DataFrame([out]).T.rename(columns={0: "pooled_rmse"}).sort_values("pooled_rmse", ascending=False), R


# ----------------------------------------------------------------------------
# 4. Шум лидерборда
# ----------------------------------------------------------------------------

def lb_noise_band(per_well: pd.DataFrame, k_wells: int = 52,
                  n_boot: int = 4000, seed: int = 0) -> dict:
    """Бутстрэп-разброс пулингового RMSE при k скважинах.

    Измерено на train: при уровне ошибки ~5 ft
        k=52  (Public LB)   sd ≈ 0.43   90% ≈ ±0.70
        k=200 (Private)     sd ≈ 0.22
        k=154 (1 фолд из 5) sd ≈ 0.26
        k=773 (весь train)  sd ≈ 0.12
    Практическое правило: улучшение < 0.7 на Public LB статистически невидимо.
    """
    rng = np.random.default_rng(seed)
    sse = (per_well["rmse"].values ** 2) * per_well["nlat"].values
    n = per_well["nlat"].values
    idx = rng.integers(0, len(per_well), size=(n_boot, k_wells))
    b = np.sqrt(sse[idx].sum(1) / n[idx].sum(1))
    return dict(mean=float(b.mean()), sd=float(b.std()),
                p05=float(np.percentile(b, 5)), p95=float(np.percentile(b, 95)))


# ----------------------------------------------------------------------------
# 5. Контракт валидации
# ----------------------------------------------------------------------------

class SolutionAdapter:
    """Интерфейс, который обязана реализовать любая модель.

    `fit` видит ТОЛЬКО скважины из train-части фолда (со всеми колонками,
    включая ANCC и TVT). `predict_well` получает скважину, у которой поля
    TVT и ANCC ОБНУЛЕНЫ — ровно как в hidden test, — плюс `context`, в котором
    лежат разрешённые артефакты фолда (например, облако ANCC train-скважин).
    """

    def fit(self, train_wells: Dict[str, Well], context: dict) -> None:
        raise NotImplementedError

    def predict_well(self, well: Well, context: dict) -> np.ndarray:
        """Вернуть массив длины (n - ps) — предсказание TVT на суффиксе."""
        raise NotImplementedError


def _mask_well(w: Well) -> Well:
    """Копия скважины в режиме hidden test: без TVT и без формаций."""
    import copy
    m = copy.copy(w)
    m.TVT = None
    m.ANCC = None
    return m


def make_folds(wells: Dict[str, Well], n_splits: int = 5, seed: int = 0,
               scheme: str = "well") -> List[Tuple[List[str], List[str]]]:
    """Разбиения. Единица атомарности — ИСХОДНАЯ скважина, всегда.

    scheme:
      "well"      — случайный GroupKFold по well_id. Основной режим: он
                    соответствует тому, что hidden test — новые скважины,
                    перемешанные с train по площади.
      "typewell"  — группировка по хешу typewell (≈57 уникальных typewell на
                    773 скважины). Более жёсткий стресс-тест: проверяет, что
                    решение не запоминает конкретный опорный лог.
      "spatial"   — блочное разбиение по XY (k-means по центроидам). Самый
                    пессимистичный: имитирует перенос на новую площадь.
                    ВНИМАНИЕ: это НЕ распределение hidden test (тестовые
                    скважины перемешаны с train), поэтому spatial-фолд надо
                    читать как «худший случай», а не как оценку LB.
    """
    ids = sorted(wells)
    rng = np.random.default_rng(seed)

    if scheme == "well":
        key = {w: i for i, w in enumerate(rng.permutation(ids))}
        groups = np.array([key[w] % n_splits for w in ids])
    elif scheme == "typewell":
        import hashlib
        sig = {}
        for w in ids:
            tw = wells[w].tw_gr
            h = hashlib.md5(np.ascontiguousarray(tw).tobytes()).hexdigest() if tw is not None else w
            sig[w] = h
        uh = sorted(set(sig.values()))
        order = {h: i for i, h in enumerate(rng.permutation(uh))}
        groups = np.array([order[sig[w]] % n_splits for w in ids])
    elif scheme == "spatial":
        P = np.array([[wells[w].X.mean(), wells[w].Y.mean()] for w in ids])
        P = (P - P.mean(0)) / P.std(0)
        # простая детерминированная k-means
        c = P[rng.choice(len(P), n_splits, replace=False)]
        for _ in range(50):
            a = ((P[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
            for k in range(n_splits):
                if (a == k).any():
                    c[k] = P[a == k].mean(0)
        groups = a
    else:
        raise ValueError(scheme)

    folds = []
    for k in range(n_splits):
        va = [w for w, g in zip(ids, groups) if g == k]
        tr = [w for w, g in zip(ids, groups) if g != k]
        folds.append((tr, va))
    return folds


def evaluate_adapter(adapter_factory: Callable[[], SolutionAdapter],
                     wells: Dict[str, Well],
                     folds: Sequence[Tuple[List[str], List[str]]],
                     build_context: Optional[Callable[[Dict[str, Well]], dict]] = None,
                     verbose: bool = True) -> Tuple[float, pd.DataFrame, Dict[str, np.ndarray]]:
    """Outer-loop оценка. Возвращает (pooled_rmse, per-well таблица, OOF).

    Инварианты, которые здесь обеспечены и НЕ должны нарушаться:
      1. Ни одна скважина не попадает и в train, и в valid.
      2. Всё, что зависит от target/распределения (нормализации, соседи,
         веса бленда, калибровки), строится ТОЛЬКО из train-части фолда —
         за это отвечает `build_context`.
      3. Валидация идёт по НАСТОЯЩЕМУ PS каждой held-out скважины.
      4. Предсказание на валидации делает та же функция, что и на тесте.
      5. Каждая строка получает ровно одно OOF-предсказание.
    """
    oof: Dict[str, np.ndarray] = {}
    for i, (tr, va) in enumerate(folds):
        assert not (set(tr) & set(va)), "утечка: скважина в train и valid"
        train_wells = {w: wells[w] for w in tr}
        ctx = build_context(train_wells) if build_context else {}
        ad = adapter_factory()
        ad.fit(train_wells, ctx)
        for w in va:
            oof[w] = np.asarray(ad.predict_well(_mask_well(wells[w]), ctx), float)
        if verbose:
            part = pooled_rmse({w: oof[w] for w in va}, wells)
            print(f"  fold {i}: n_valid={len(va)}  pooled={part:.4f}")
    R = per_well_rmse(oof, wells)
    return pooled_rmse(oof, wells), R, oof


# ----------------------------------------------------------------------------
# 6. Pseudo-PS аугментация
# ----------------------------------------------------------------------------

def pseudo_ps_cuts(w: Well, fracs=(0.35, 0.5, 0.65, 0.8), min_tail=400) -> List[Well]:
    """Сгенерировать варианты скважины с искусственно сдвинутым PS.

    Это ЕДИНСТВЕННЫЙ дешёвый способ размножить 773 скважины до десятков тысяч
    обучающих задач — критично для нейросетевых и обучаемых matcher-моделей.

    ВАЖНО: возвращается новый Well, у которого TVT_input обрезан и `ps`
    пересчитан. Любые признаки, зависящие от префикса (последний известный TVT,
    наклон префикса, калибровка GR по префиксу, инициализация фильтра),
    ОБЯЗАНЫ считаться заново от этого объекта. Просто сдвинуть границу таргета
    и оставить старые признаки — это утечка.

    Срез делается ВНУТРИ бокового ствола (после настоящего PS), чтобы
    сохранить реалистичный режим «известный префикс кончается в горизонтали».
    Дополнительно стоит генерировать срезы и до настоящего PS — тогда задача
    становится строго сложнее реальной (меньше префикса), что даёт полезную
    регуляризацию.
    """
    import copy
    out = []
    for f in fracs:
        c = int(w.ps + f * (w.n - w.ps))
        if w.n - c < min_tail or c <= 10:
            continue
        m = copy.copy(w)
        ti = w.TVT_input.copy()
        if w.TVT is not None:
            ti[:c] = w.TVT[:c]         # в train истина известна до среза
        ti[c:] = np.nan
        m.TVT_input = ti
        m.ps = c
        m.meta = dict(w.meta, pseudo_ps=True, cut_frac=f, parent=w.wid)
        m.wid = f"{w.wid}@{f:.2f}"
        out.append(m)
    return out


# ----------------------------------------------------------------------------
# 7. Структурная поверхность из соседних train-скважин (легальный канал)
# ----------------------------------------------------------------------------

class SurfacePrior:
    """Локальная интерполяция структурной поверхности ANCC по train-скважинам.

    Измерено (leave-one-well-out, 773 скважины):
        медианный per-well RMSE 7.7 ft  против flat 10.6 ft,
        но пулинговый 14.4 из-за тяжёлого хвоста (скважины без близких соседей).
    Вывод: использовать НЕ как прямое предсказание, а как ГАУССОВ ПРИОР в
    декодере, с дисперсией, зависящей от плотности соседей и их расхождения.

    Ключевая осторожность: у скважин-соседей ANCC известен только в train.
    В контексте фолда сюда можно класть только train-скважины этого фолда.
    """

    def __init__(self, sub: int = 10, k: int = 300, h: float = 1500.0, lam: float = 30.0):
        self.sub, self.k, self.h, self.lam = sub, k, h, lam
        self.tree = None

    def fit(self, train_wells: Dict[str, Well]):
        from scipy.spatial import cKDTree
        X, Y, A, G = [], [], [], []
        for i, (wid, w) in enumerate(sorted(train_wells.items())):
            if w.ANCC is None or not np.isfinite(w.ANCC).any():
                continue
            idx = np.arange(0, w.n, self.sub)
            idx = idx[np.isfinite(w.ANCC[idx])]
            X.append(w.X[idx]); Y.append(w.Y[idx]); A.append(w.ANCC[idx])
            G.append(np.full(len(idx), i))
        self.X = np.concatenate(X); self.Y = np.concatenate(Y)
        self.A = np.concatenate(A); self.G = np.concatenate(G)
        self.tree = cKDTree(np.c_[self.X, self.Y])
        return self

    def predict(self, qx: np.ndarray, qy: np.ndarray, exclude_group: int = -1):
        """Взвешенная локальная плоскость (учитывает падение пласта).

        Возвращает (ancc_hat, nearest_distance). Ridge-регуляризация на
        наклоны обязательна: соседи горизонтальной скважины лежат почти на
        прямой, матрица плана вырождена, без регуляризации оценка взрывается.
        """
        dist, ind = self.tree.query(np.c_[qx, qy], k=self.k, workers=-1)
        bad = self.G[ind] == exclude_group
        nnd = np.where(bad, np.inf, dist).min(1)
        wgt = np.exp(-0.5 * (dist / self.h) ** 2)
        wgt[bad] = 0.0
        dx = (self.X[ind] - qx[:, None]) / 1000.0
        dy = (self.Y[ind] - qy[:, None]) / 1000.0
        M = np.stack([np.ones_like(dx), dx, dy], -1)
        Mw = M * wgt[..., None]
        G = np.einsum("nkj,nki->nij", Mw, M) + self.lam * np.diag([1e-6, 1.0, 1.0])
        b = np.einsum("nkj,nk->nj", Mw, self.A[ind])
        out = np.full(len(qx), np.nan)
        try:
            out = np.linalg.solve(G, b[..., None])[:, 0, 0]
        except np.linalg.LinAlgError:
            for i in range(len(qx)):
                try:
                    out[i] = np.linalg.solve(G[i], b[i])[0]
                except np.linalg.LinAlgError:
                    pass
        out[wgt.sum(1) < 1e-8] = np.nan
        return out, nnd


# ----------------------------------------------------------------------------
# 8. Референсные бейзлайны (для смоук-теста харнесса)
# ----------------------------------------------------------------------------

class FlatBaseline(SolutionAdapter):
    """TVT = последний известный. Пулинговый RMSE = 15.910 на 773 скважинах."""

    def fit(self, train_wells, context): pass

    def predict_well(self, well, context):
        return np.full(well.n - well.ps, well.anchor_tvt)


class PrefixSlopeBaseline(SolutionAdapter):
    """Продолжение наклона префикса. Заведомо ХУЖЕ flat (39-73 пулингово):
    наклон в конце набора кривизны не переносится на горизонталь.
    Оставлено как контрольный отрицательный результат."""

    def __init__(self, L: float = 500.0, damp: float = 0.0):
        self.L, self.damp = L, damp

    def fit(self, train_wells, context): pass

    def predict_well(self, well, context):
        a = well.anchor_idx
        m = well.hd[:well.ps] > well.hd[a] - self.L
        if m.sum() < 10:
            return np.full(well.n - well.ps, well.anchor_tvt)
        s = np.polyfit(well.hd[:well.ps][m], well.TVT_input[:well.ps][m], 1)[0]
        return well.anchor_tvt + self.damp * s * well.dh


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input/rogii-wellbore-geology-prediction"
    W = load_wells(d, "train", cache="/tmp/wells.pkl")
    print(f"loaded {len(W)} wells")
    tab, per = oracle_ladder(W)
    print(tab.to_string())
    print("\nLB noise (flat baseline):")
    pw = per.rename(columns={"flat": "rmse"})[["wid", "nlat", "rmse"]]
    for k in (52, 154, 200, 773):
        print(k, lb_noise_band(pw, k))
