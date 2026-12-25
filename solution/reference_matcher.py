"""
Референсная реализация блока A (правдоподобие) + блока B1 (декодер).

Это НЕ финальное решение. Это минимальный честный baseline, который:
  * считает правдоподобие на ДЛИННЫХ окнах (иначе локализации нет вообще);
  * калибрует GR по префиксу каждой скважины;
  * масштабирует лог-правдоподобие на эффективное число независимых отсчётов
    (без этого декодер уверенно уходит в двойники и работает ХУЖЕ flat);
  * держит состояние (TVT, локальное падение) с AR(1)-возвратом падения к нулю;
  * декодирует forward-backward и возвращает АПОСТЕРИОРНОЕ СРЕДНЕЕ.

Все три отличия от публичных решений (длинные окна, n_eff, апостериорное
среднее) обоснованы измерениями в 00_MASTER_STRATEGY.md §3.

╔══════════════════════════════════════════════════════════════════════════╗
║ ЧЕСТНЫЙ РЕЗУЛЬТАТ ЭТОГО ФАЙЛА (не надо тратить время на его тюнинг):     ║
║   decode="mean"  19.70   |   decode="map"  20.32   |   flat  12.55       ║
║   (25 скважин; при ослаблении правдоподобия монотонно сходится к flat)   ║
║                                                                          ║
║ То есть на СЫРОМ NCC этот декодер, как и любой другой, не бьёт flat.      ║
║ Это не баг реализации: см. §3.6 стратегии — у сырого NCC жёсткий потолок  ║
║ ~8.7, и он не несёт информации о ФОРМЕ пути. Файл нужен для двух вещей:  ║
║   1) как эталон правильного декодирования (mean устойчиво лучше map);     ║
║   2) как готовый каркас, в который подставляется ОБУЧАЕМАЯ модель         ║
║      наблюдения (H3): достаточно заменить `Likelihood.build`.             ║
╚══════════════════════════════════════════════════════════════════════════╝

Использование:

    import rogii_core as rc
    from reference_matcher import GRMatcher

    W = rc.load_wells(DATA, "train", cache="wells.pkl")
    folds = rc.make_folds(W, 5, scheme="well")
    score, per_well, oof = rc.evaluate_adapter(lambda: GRMatcher(), W, folds)
"""

from __future__ import annotations

import numpy as np

try:
    from rogii_core import SolutionAdapter, Well
except ImportError:                                   # автономный запуск
    SolutionAdapter = object
    Well = object


# ---------------------------------------------------------------------------
# вспомогательное
# ---------------------------------------------------------------------------

def _z(a: np.ndarray, axis=-1) -> np.ndarray:
    m = a.mean(axis, keepdims=True)
    s = a.std(axis, keepdims=True) + 1e-9
    return (a - m) / s


def _autocorr_length(r: np.ndarray, ds: float, thr: float = 0.37) -> float:
    """Длина корреляции остатка (в ft), по первому пересечению 1/e."""
    r = r - r.mean()
    n = len(r)
    if n < 20:
        return 5.0
    f = np.fft.rfft(r, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n].real
    ac /= ac[0] + 1e-12
    k = np.argmax(ac < thr)
    return float(max(ds, (k if k > 0 else n) * ds))


# ---------------------------------------------------------------------------
# Блок A: матрица правдоподобия L[s, tau]
# ---------------------------------------------------------------------------

class Likelihood:
    """Правдоподобие сегментного согласования латерального GR с typewell.

    Ключевые параметры и почему они такие:

    win        длина окна, ft. ИЗМЕРЕНО: на 100 ft истинный сдвиг попадает в
               топ-1 в 8% случаев, на 1200 ft — в 57%. Меньше 600 ft
               использовать бессмысленно.
    half       полуширина сетки TVT вокруг якоря. ИЗМЕРЕНО: полный размах TVT
               на горизонтали в среднем 28 ft, p99 ≈ 66. 40 ft — разумный
               компромисс; шире — даёшь матчеру уйти в двойник.
    dips       сетка локального падения, ft на 1000 ft. ИЗМЕРЕНО: std локального
               падения на окне 300 ft = 19.5; ±50 покрывает 99%.
    n_corr     эффективное число отсчётов на одну независимую степень свободы.
               Оценивается из данных по префиксу. Это самый важный параметр:
               при n_corr=1 правдоподобие в 5-10 раз острее правды.
    """

    def __init__(self, win=1400.0, half=40.0, dtvt=0.25, ds=5.0,
                 dips=np.arange(-50, 50.1, 5.0), tail=0.02,
                 n_corr=None, sigma=None):
        self.win, self.half, self.dtvt, self.ds = win, half, dtvt, ds
        self.dips, self.tail = np.asarray(dips, float), tail
        self.n_corr, self.sigma = n_corr, sigma

    # ---- калибровка по префиксу (легально: там TVT известен точно) --------
    def calibrate(self, well) -> dict:
        gr = well.gr_filled()
        ps = well.ps
        tvt_known = well.TVT_input[:ps]
        gtw = np.interp(tvt_known, well.tw_tvt, well.tw_gr,
                        left=np.nan, right=np.nan)
        m = np.isfinite(gr[:ps]) & np.isfinite(gtw)
        if m.sum() < 100:
            return dict(a=1.0, b=0.0, sigma=float(np.nanstd(well.tw_gr)),
                        n_corr=5.0)
        A = np.polyfit(gr[:ps][m], gtw[m], 1)
        resid = np.polyval(A, gr[:ps][m]) - gtw[m]
        sigma = float(max(np.std(resid), 3.0))
        # длина корреляции остатка -> сколько отсчётов на одну степень свободы
        Lcorr = _autocorr_length(resid, ds=float(np.median(np.diff(well.MD[:ps]))))
        n_corr = float(np.clip(Lcorr / self.ds, 1.0, 30.0))
        return dict(a=float(A[0]), b=float(A[1]), sigma=sigma, n_corr=n_corr)

    # ---- собственно матрица ----------------------------------------------
    def build(self, well, cal: dict):
        """Вернуть (centers_hd, grid_tvt, logL[N, K, S]).

        logL уже отмасштабирован на n_corr и включает тяжёлый хвост.
        """
        gr = well.gr_filled()
        gr = cal["a"] * gr + cal["b"]                       # в шкалу typewell
        hd, a = well.hd, well.anchor_idx
        anchor = well.anchor_tvt

        grid = np.arange(anchor - self.half, anchor + self.half + 1e-9, self.dtvt)
        rel = np.arange(-self.win / 2, self.win / 2 + 1e-9, self.ds)
        L = len(rel)

        # предвычисление typewell вдоль наклонных путей: M[k, j, l]
        q = grid[:, None, None] + self.dips[None, :, None] * rel[None, None, :] / 1000.0
        M = np.interp(q, well.tw_tvt, well.tw_gr,
                      left=well.tw_gr[0], right=well.tw_gr[-1])   # (S,K,L)
        Mz = _z(M, -1)

        centers = np.arange(hd[a], hd[-1] + 1e-9, 50.0)
        obs = np.empty((len(centers), L))
        for i, c in enumerate(centers):
            obs[i] = np.interp(np.clip(c + rel, hd[0], hd[-1]), hd, gr)
        oz = _z(obs, -1)
        ovar = obs.var(-1) + 1e-9

        # NCC -> нормированная сумма квадратов невязок
        ncc = np.einsum("il,jkl->ijk", oz, Mz) / L            # (N,S,K)
        sig = self.sigma or cal["sigma"]
        ncorr = self.n_corr or cal["n_corr"]
        # -0.5*sum(resid^2)/sig^2 при z-нормировке == -(L/sig'^2)*(1-ncc)
        scale = (L / ncorr) * (ovar[:, None, None] / sig ** 2)
        logL = scale * (ncc - 1.0)
        # тяжёлый хвост: смесь с равномерной компонентой
        logL = np.log(np.exp(logL - logL.max(axis=(1, 2), keepdims=True))
                      + self.tail)
        return centers, grid, np.transpose(logL, (0, 2, 1))    # (N,K,S)


# ---------------------------------------------------------------------------
# Блок B1: forward-backward по (падение, TVT)
# ---------------------------------------------------------------------------

def forward_backward(logL, grid, dips, dtvt, step_hd,
                     tvt_jitter=0.35, dip_sd=4.0, dip_pull=0.90,
                     dip_prior_sd=12.0, anchor_idx=None,
                     extra_logprior=None, decode="mean"):
    """logL: (N,K,S). Возвращает (posterior (N,K,S), оценка TVT (N,)).

    Модель перехода:
        tvt_{t+1} = tvt_t + dip_t * step/1000 + N(0, tvt_jitter)
        dip_{t+1} = dip_pull * dip_t + N(0, dip_sd)
    dip_pull < 1 — возврат к нулю: ИЗМЕРЕНО, локальное падение имеет std 19.5,
    а глобальный наклон всего 5.0, то есть падение осциллирует вокруг нуля,
    а не блуждает.

    decode="mean" -> апостериорное среднее (оптимально для RMSE);
    decode="map"  -> мода (контрольный эксперимент, должен быть хуже).
    """
    N, K, S = logL.shape
    shift = np.round(dips * step_hd / 1000.0 / dtvt).astype(int)

    rt = max(1, int(np.ceil(3 * tvt_jitter / dtvt)))
    kt = np.exp(-0.5 * (np.arange(-rt, rt + 1) * dtvt / tvt_jitter) ** 2); kt /= kt.sum()
    ddip = float(dips[1] - dips[0])
    rd = max(1, int(np.ceil(3 * dip_sd / ddip)))
    kd = np.exp(-0.5 * (np.arange(-rd, rd + 1) * ddip / dip_sd) ** 2); kd /= kd.sum()

    # матрица возврата падения к нулю (интерполяция dip -> dip_pull*dip)
    tgt = dip_pull * dips
    lo = np.clip(np.searchsorted(dips, tgt) - 1, 0, K - 2)
    frac = (tgt - dips[lo]) / ddip
    Pull = np.zeros((K, K))
    Pull[np.arange(K), lo] += 1 - frac
    Pull[np.arange(K), lo + 1] += frac

    def _smooth(P):
        P = np.apply_along_axis(lambda v: np.convolve(v, kt, "same"), 1, P)
        P = np.apply_along_axis(lambda v: np.convolve(v, kd, "same"), 0, P)
        return P

    def trans(P, back=False):
        Q = np.empty_like(P)
        for k in range(K):
            sh = -shift[k] if back else shift[k]
            Q[k] = np.roll(P[k], sh)
            if sh > 0:
                Q[k, :sh] = 0
            elif sh < 0:
                Q[k, sh:] = 0
        Q = (Pull.T @ Q) if back else (Pull @ Q)
        Q = _smooth(Q)
        s = Q.sum()
        return Q / max(s, 1e-300)

    lik = np.exp(logL - logL.max(axis=(1, 2), keepdims=True))
    if extra_logprior is not None:
        lik = lik * np.exp(extra_logprior - extra_logprior.max(axis=(1, 2), keepdims=True))

    # начальное состояние: TVT известен ТОЧНО в PS, падение — широкий приор
    P0 = np.zeros((K, S))
    j0 = anchor_idx if anchor_idx is not None else S // 2
    P0[:, j0] = np.exp(-0.5 * (dips / dip_prior_sd) ** 2)
    P0 /= P0.sum()

    AL = np.empty((N, K, S))
    P = P0
    for i in range(N):
        P = P * lik[i]
        s = P.sum()
        P = (lik[i] / lik[i].sum()) if s <= 0 else P / s
        AL[i] = P
        P = trans(P)

    BW = np.ones((N, K, S))
    B = np.ones((K, S)) / (K * S)
    for i in range(N - 2, -1, -1):
        B = B * lik[i + 1]
        B /= max(B.sum(), 1e-300)
        B = trans(B, back=True)
        BW[i] = B

    POST = AL * BW
    POST /= POST.sum(axis=(1, 2), keepdims=True)
    marg = POST.sum(1)                                        # (N,S)
    if decode == "mean":
        est = marg @ grid
    else:
        est = grid[marg.argmax(1)]
    return POST, est, marg


# ---------------------------------------------------------------------------
# Адаптер
# ---------------------------------------------------------------------------

class GRMatcher(SolutionAdapter):
    """Референсный адаптер под rogii_core.evaluate_adapter."""

    def __init__(self, decode="mean", win=1400.0, half=40.0,
                 n_corr=None, tvt_jitter=0.35, dip_sd=4.0, dip_pull=0.90,
                 shrink=0.0, use_surface_prior=False, surface_sd=25.0):
        self.kw = dict(win=win, half=half, n_corr=n_corr)
        self.decode = decode
        self.dyn = dict(tvt_jitter=tvt_jitter, dip_sd=dip_sd, dip_pull=dip_pull)
        self.shrink = shrink
        self.use_surface_prior = use_surface_prior
        self.surface_sd = surface_sd

    def fit(self, train_wells, context):
        # обучаемых параметров нет; здесь можно было бы подобрать n_corr/sigma
        # на train-части фолда — это ЕДИНСТВЕННОЕ легальное место для тюнинга.
        self.ctx = context

    def predict_well(self, well, context):
        anchor = well.anchor_tvt
        nlat = well.n - well.ps
        if well.tw_gr is None or not np.isfinite(well.GR).any():
            return np.full(nlat, anchor)
        try:
            lk = Likelihood(**self.kw)
            cal = lk.calibrate(well)
            centers, grid, logL = lk.build(well, cal)
            j0 = int(np.argmin(np.abs(grid - anchor)))
            extra = None
            if self.use_surface_prior and context.get("surface") is not None:
                sp = context["surface"]
                xs = np.interp(centers, well.hd, well.X)
                ys = np.interp(centers, well.hd, well.Y)
                zs = np.interp(centers, well.hd, well.Z)
                ah, nnd = sp.predict(xs, ys)
                ok = np.isfinite(ah)
                tvt_sp = np.where(ok, ah - zs, np.nan)
                # привязка константы по якорю
                c = anchor - (tvt_sp[0] if ok[0] else 0.0)
                mu = tvt_sp + c
                sd = self.surface_sd * (1.0 + nnd / 500.0)
                extra = np.zeros_like(logL)
                good = np.isfinite(mu)
                extra[good] = (-0.5 * ((grid[None, :] - mu[good, None]) /
                                       sd[good, None]) ** 2)[:, None, :]
            _, est, _ = forward_backward(
                logL, grid, lk.dips, lk.dtvt, step_hd=float(centers[1] - centers[0]),
                anchor_idx=j0, extra_logprior=extra, decode=self.decode, **self.dyn)
            full = well.hd[well.lat]
            pred = np.interp(full, centers, est)
            if self.shrink > 0:
                pred = (1 - self.shrink) * pred + self.shrink * anchor
            # страховочный ограничитель хода
            pred = np.clip(pred, anchor - self.kw["half"], anchor + self.kw["half"])
            return pred
        except Exception:
            return np.full(nlat, anchor)
