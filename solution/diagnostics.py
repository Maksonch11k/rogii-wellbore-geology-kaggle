"""
Диагностики, на которых построены все выводы в 00_MASTER_STRATEGY.md.

Запуск:
    python diagnostics.py <data_dir> [what]
где what ∈ {ladder, identity, gr, localize, dip, spatial, ncc_ceiling, all}

Каждая функция печатает числа, которые процитированы в стратегии.
Все они получены на реальных train-скважинах; ни одна не требует таргета
тестовых скважин.
"""

from __future__ import annotations
import sys
import time

import numpy as np
import pandas as pd

from rogii_core import load_wells, oracle_ladder, lb_noise_band, SurfacePrior


def _z(a, ax=-1):
    s = a.std(ax, keepdims=True)
    return (a - a.mean(ax, keepdims=True)) / np.where(s < 1e-6, np.nan, s)


# ---------------------------------------------------------------------------
def d_identity(W):
    """TVT ≡ ANCC − Z + C_well.  Ожидается std ≈ 0.0065 ft (шум округления)."""
    sd = []
    for w in W.values():
        if w.ANCC is None or not np.isfinite(w.ANCC).any():
            continue
        sd.append(np.nanstd(w.TVT - (w.ANCC - w.Z)))
    print(f"[identity] wells={len(sd)}  std(TVT-(ANCC-Z)): median={np.median(sd):.5f} "
          f"max={np.max(sd):.5f}  -> цель = поверхность минус траектория")
    # непрерывность префикса
    bad = sum(1 for w in W.values()
              if not (np.isfinite(w.TVT_input[:w.ps]).all()
                      and (~np.isfinite(w.TVT_input[w.ps:])).all()))
    print(f"[identity] непрерывных префиксов: {len(W)-bad}/{len(W)}")


# ---------------------------------------------------------------------------
def d_ladder(W):
    """Лестница ораклов + шум лидерборда."""
    tab, per = oracle_ladder(W)
    print("[ladder] пулинговый per-row RMSE:")
    print(tab.to_string())
    pw = per.rename(columns={"flat": "rmse"})[["wid", "nlat", "rmse"]]
    print("\n[ladder] концентрация SSE:")
    for c in ["flat", "poly1", "poly2"]:
        sse = (per[c].values ** 2) * per.nlat.values
        o = np.argsort(-sse); tot = sse.sum(); n = len(per)
        print(f"   {c:6s}: worst5%={sse[o[:n//20]].sum()/tot:.1%} "
              f"worst10%={sse[o[:n//10]].sum()/tot:.1%} "
              f"worst20%={sse[o[:n//5]].sum()/tot:.1%}")
    print("\n[ladder] шум оценки RMSE (бутстрэп по скважинам), уровень ~5 ft:")
    p2 = per.rename(columns={"poly2": "rmse"})[["wid", "nlat", "rmse"]]
    for k, name in [(52, "Public LB"), (154, "1 фолд из 5"),
                    (200, "Private"), (len(per), "весь train")]:
        b = lb_noise_band(p2, k)
        print(f"   {name:12s} k={k:4d}: sd={b['sd']:.3f}  90%=[{b['p05']:.3f},{b['p95']:.3f}]")


# ---------------------------------------------------------------------------
def d_gr(W):
    """Насколько верна прямая модель GR_lat(s) = GR_tw(TVT(s))."""
    rows = []
    for w in W.values():
        if w.tw_gr is None:
            continue
        g = w.gr_filled()
        gt = np.interp(w.TVT, w.tw_tvt, w.tw_gr, left=np.nan, right=np.nan)
        for name, sl in [("prefix", slice(0, w.ps)), ("lateral", w.lat)]:
            a, b = g[sl], gt[sl]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() < 100:
                continue
            rows.append(dict(part=name, r=np.corrcoef(a[m], b[m])[0, 1],
                             sd_lat=a[m].std(), sd_tw=b[m].std(),
                             rmse=np.sqrt(np.mean((a[m] - b[m]) ** 2))))
    R = pd.DataFrame(rows)
    print("[gr] corr(GR_наблюдённый, GR_typewell при ИСТИННОМ TVT):")
    print(R.groupby("part")[["r", "sd_lat", "sd_tw", "rmse"]].mean().to_string())
    print("   разрыв prefix->lateral = систематическое искажение горизонтального")
    print("   прохода. Оно ОБУЧАЕМО и является главным резервом (гипотеза H3).")


# ---------------------------------------------------------------------------
def d_localize(W, n_wells=120):
    """Сколько информации в GR, если форма пути ИЗВЕСТНА (оракул).

    Ищем только постоянный сдвиг. Это верхняя граница качества любого
    matcher'а при идеальном знании формы траектории внутри окна.
    """
    OFF = np.arange(-40, 40.01, 0.5)
    ids = [k for k in sorted(W) if W[k].tw_gr is not None][:n_wells]
    print("[localize] точность поиска сдвига при ИЗВЕСТНОЙ форме пути:")
    for Wn in (100., 300., 600., 1200.):
        rel = np.arange(-Wn / 2, Wn / 2 + 1e-9, 5.)
        errs = []
        for k in ids:
            w = W[k]
            g = w.gr_filled(); hd = w.hd
            for c in np.arange(hd[w.ps] + Wn / 2, hd[-1] - Wn / 2, 400.):
                q = c + rel
                obs = np.interp(q, hd, g)
                tt = np.interp(q, hd, w.TVT)
                pred = np.interp(tt[None, :] + OFF[:, None], w.tw_tvt, w.tw_gr)
                nc = np.nanmean(_z(pred, -1) * _z(obs)[None, :], -1)
                errs.append(OFF[np.nanargmax(nc)])
        e = np.array(errs)
        print(f"   окно {Wn:6.0f} ft: |e|<2ft={np.mean(np.abs(e)<2):.3f} "
              f"|e|<10ft={np.mean(np.abs(e)<10):.3f} rmse={np.sqrt(np.mean(e**2)):6.2f} "
              f"med|e|={np.median(np.abs(e)):5.2f}")
    print("   ВЫВОД: короче 600 ft локализации нет; на 1200 ft медиана 0.5 ft,")
    print("   но rmse 15 -> апостериор многомодальный -> декодировать СРЕДНИМ.")


# ---------------------------------------------------------------------------
def d_dip(W):
    """Статистика падения: локально извилисто, глобально плоско."""
    loc, glob = [], []
    for w in W.values():
        hd, T = w.hd, w.TVT
        for s in range(w.ps, w.n - 300, 300):
            loc.append(np.polyfit(hd[s:s+300] - hd[s], T[s:s+300], 1)[0] * 1000)
        dh, y = w.dh, T[w.lat] - w.anchor_tvt
        glob.append((dh @ y) / (dh @ dh) * 1000)
    print(f"[dip] локальное падение (окно 300 ft): std={np.std(loc):.1f} ft/1000ft, "
          f"5-95%=[{np.percentile(loc,5):.0f},{np.percentile(loc,95):.0f}]")
    print(f"[dip] глобальный заякоренный наклон:   std={np.std(glob):.1f} ft/1000ft")
    print("   -> приор должен быть AR(1) на падение с возвратом к нулю,")
    print("      а НЕ случайное блуждание по TVT.")


# ---------------------------------------------------------------------------
def d_spatial(W, step=25):
    """Leave-one-well-out интерполяция структурной поверхности."""
    sp = SurfacePrior().fit(W)
    ids = sorted(k for k in W if W[k].ANCC is not None and np.isfinite(W[k].ANCC).any())
    gidx = {k: i for i, k in enumerate(ids)}
    rows = []
    for k in ids:
        w = W[k]
        idx = np.concatenate([[w.ps - 1], np.arange(w.ps, w.n, step)])
        ah, nnd = sp.predict(w.X[idx], w.Y[idx], exclude_group=gidx[k])
        T, Z = w.TVT[idx], w.Z[idx]
        pred = T[0] + (ah - ah[0]) - (Z - Z[0])
        e = (pred - T)[1:]
        rows.append(dict(nlat=w.n - w.ps,
                         rmse=float(np.sqrt(np.nanmean(e ** 2))),
                         flat=float(np.sqrt(np.mean((T[0] - T)[1:] ** 2))),
                         nnd=float(np.nanmedian(nnd))))
    R = pd.DataFrame(rows)
    P = lambda c: float(np.sqrt(np.nansum(R[c] ** 2 * R.nlat) / R.nlat.sum()))
    best = np.minimum(R.rmse.fillna(1e9), R.flat)
    print(f"[spatial] пулингово: spatial={P('rmse'):.3f} flat={P('flat'):.3f}  "
          f"медиана per-well: {R.rmse.median():.2f} vs {R.flat.median():.2f}")
    print(f"[spatial] оракульный выбор best(spatial,flat) = "
          f"{float(np.sqrt((best**2*R.nlat).sum()/R.nlat.sum())):.3f}")
    print("   -> использовать как ПРИОР в декодере, не как отдельное предсказание.")


# ---------------------------------------------------------------------------
def d_ncc_ceiling(W, budget=60):
    """САМАЯ ВАЖНАЯ ДИАГНОСТИКА.

    Берём ОРАКУЛЬНЫЙ гладкий путь (полином степени d по истинному TVT) и
    пытаемся уточнить его длинноокошечным NCC-согласованием с typewell.
    Если сырой NCC несёт информацию сверх гладкого пути — качество улучшится.

    ИЗМЕРЕНО: не улучшается ни при каком коэффициенте усадки.
        seed=прямая   6.538 -> 8.778   (усадка 0.1 уже хуже: 6.555)
        seed=квадрат  5.249 -> 8.835
        seed=куб      4.411 -> 8.612
    Уточнение сходится к ~8.7 независимо от качества старта, то есть сырой
    NCC восстанавливает примерно постоянный сдвиг на скважину (уровень
    oracle-константы 9.03) и НИЧЕГО СВЕРХ ЭТОГО.

    Следствие: любое решение на сыром |GR − GR_typewell| / NCC / поточечном
    правдоподобии имеет потолок ~8.7-9 и не дойдёт до 5.x. Путь к TOP-10
    лежит только через ОБУЧАЕМУЮ модель наблюдения (H3) и/или обучаемый
    декодер (H4, H10).
    """
    OFF = np.arange(-30, 30.01, 0.25)
    print("[ncc_ceiling] потолок сырого NCC поверх оракульного гладкого пути:")
    for seed, deg in [("прямая", 1), ("квадрат", 2), ("куб", 3)]:
        keep, t0 = [], time.time()
        for k in sorted(W):
            if time.time() - t0 > budget / 3:
                break
            w = W[k]
            if w.tw_gr is None:
                continue
            g = w.gr_filled(); hd = w.hd; ps = w.ps
            tk = w.TVT_input[:ps]
            gt = np.interp(tk, w.tw_tvt, w.tw_gr, left=np.nan, right=np.nan)
            m = np.isfinite(g[:ps]) & np.isfinite(gt)
            if m.sum() < 100:
                continue
            A = np.polyfit(g[:ps][m], gt[m], 1)
            sig = max(np.std(np.polyval(A, g[:ps][m]) - gt[m]), 3.0)
            gc = np.polyval(A, g)
            dh, T = w.dh, w.TVT[w.lat]
            base = w.anchor_tvt + np.polyval(np.polyfit(dh, T - w.anchor_tvt, deg), dh)
            s = hd[w.lat]
            Wn, rel = 1200., np.arange(-600., 600.1, 5.)
            L = len(rel)
            cen = np.arange(s[0] + Wn / 2, s[-1] - Wn / 2, 200.)
            if len(cen) < 3:
                continue
            est, prec = [], []
            for c in cen:
                q = np.clip(c + rel, s[0], s[-1])
                obs = np.interp(q, s, gc[w.lat])
                b = np.interp(q, s, base)
                pred = np.interp(b[None, :] + OFF[:, None], w.tw_tvt, w.tw_gr)
                nc = np.nanmean(_z(pred, -1) * _z(obs)[None, :], -1)
                ll = (L / 8.0) * (obs.var() / sig ** 2) * (np.nan_to_num(nc, nan=-1.) - 1.)
                p = np.exp(ll - ll.max()); p /= p.sum()
                mu = (p * OFF).sum(); est.append(mu)
                prec.append(1.0 / max((p * (OFF - mu) ** 2).sum(), 1e-2))
            est, prec = np.array(est), np.array(prec)
            Kw = np.exp(-0.5 * ((s[:, None] - cen[None, :]) / 600.) ** 2) * prec[None, :]
            upd = (Kw @ est) / np.maximum(Kw.sum(1), 1e-9)
            keep.append((base, upd, T))
        out = []
        for sh in (0.0, 0.1, 0.3, 1.0):
            sse = sum((((b + sh * u) - t) ** 2).sum() for b, u, t in keep)
            nn = sum(t.size for _, _, t in keep)
            out.append(f"shrink={sh}:{np.sqrt(sse/nn):.3f}")
        print(f"   seed={seed:8s} n={len(keep):3d}  " + "  ".join(out))


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data = sys.argv[1]
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    W = load_wells(data, "train", cache="/tmp/wells.pkl")
    print(f"loaded {len(W)} wells, with typewell: "
          f"{sum(1 for w in W.values() if w.tw_gr is not None)}\n")
    fns = dict(identity=d_identity, ladder=d_ladder, gr=d_gr, localize=d_localize,
               dip=d_dip, spatial=d_spatial, ncc_ceiling=d_ncc_ceiling)
    for name, fn in fns.items():
        if what in ("all", name):
            fn(W)
            print()
