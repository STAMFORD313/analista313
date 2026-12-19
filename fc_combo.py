"""Combinada de FC 27 (Esoccer Battle) con los mercados de LeoVegas España (Kambi): goles totales, goles de cada jugador,
hándicap y ambos marcan, además del ganador.

Probabilidad de cada pierna: goles esperados de cada jugador del modelo del bot (esoccer.py: Poisson por jugador y liga;
medido en 17.831 partidos de los últimos 15 días: total > 4.5 previsto 70 % / real 73 %, > 6.5 42 % / 42 %, jugador > 2.5
57 % / 60 %) mezclada con la de la casa sin margen (30 % modelo + 70 % casa, como en la combinada de córners: la casa
cobra ~12-15 % de margen y el modelo aún no le gana en el 1X2). Una pierna por partido, la de más ventaja, con
probabilidad 40-92 %; primero las que tienen ventaja. Las cuotas que se ven se guardan en data/fc/odds_leo.csv para
medir más adelante si el modelo gana a la casa en estos mercados."""
import json, math, re, time

import numpy as np
import pandas as pd
import requests

import analyst as A
import esoccer as E
import kambi as K

OP, BOOK = "leoes", "LeoVegas España"
W, P_MIN, P_MAX, EDGE = 0.30, 0.40, 0.92, 0.02
LOG = E.DIR / "odds_leo.csv"
# vetos fijos (vacío): los decide auto_veto() con las cuotas reales. El 6/11 a las 19 h se vetó a mano el hándicap del
# visitante con 167 partidos; con 232 dejó de estar por debajo de la casa en la 2.ª mitad → era ruido.
VETO = set()
ROI_F = E.DIR / "leo_roi.json"


def real_roi():
    """(rentabilidad media real por pierna con LeoVegas, nº de partidos) o None."""
    try: d = json.loads(ROI_F.read_text()); return d["roi"], d["n"]
    except (OSError, ValueError, KeyError): return None
_MODEL = {}


def model():
    """Modelo de goles por jugador con los últimos 120 días (se rehace como mucho cada 20 min)."""
    if _MODEL.get("t", 0) > time.time() - 1200: return _MODEL["m"], _MODEL["df"]
    df = pd.read_csv(E.HIST); df["date"] = pd.to_datetime(df["date"], utc=True); df = df.sort_values(["date", "id"], ignore_index=True)
    m = E.load_model()  # el de analista (cada 30 min); si no hay, se ajusta aquí (tarda minutos)
    if m is None: m, *_ = E.fit(df[df.date >= df.date.max() - pd.Timedelta(days=120)])
    _MODEL.update(t=time.time(), m=m, df=df)
    return m, df


def scheduled(hours=3):
    """Partidos de Esoccer Battle programados o en juego en las próximas `hours` h: [{id, date, league, p1, p2, c1, c2}]."""
    from concurrent.futures import ThreadPoolExecutor
    now = pd.Timestamp.now(tz="UTC")
    ts = [t for t in E.tournaments(now, now + pd.Timedelta(hours=hours)) if t.get("status_id") in (1, 2, 3)
          and now - pd.Timedelta(hours=3) < pd.Timestamp(t.get("start_date") or now) < now + pd.Timedelta(hours=hours)]  # solo los de ahora
    def rows(t):
        try: return [g for g in E.match_rows(t, finished=False) if now < pd.Timestamp(g["date"]) < now + pd.Timedelta(hours=hours)]
        except (requests.RequestException, ValueError) as e: print("esportsbattle", t.get("id"), e); return []
    with ThreadPoolExecutor(6) as ex: return [g for gs in ex.map(rows, ts) for g in gs]  # en paralelo: antes 66 s


def offers(eid, op=OP):
    """Mercados de un partido de esoccer en Kambi: [{k: tot|ptot|hcp|btts, who: 'h'|'a'|None, line, odds: {lado: cuota}}]
    (lados O/U, Y/N o h/a; `who` y el hándicap en el orden local/visitante de Kambi). Sin 1.ª parte ni par/impar."""
    r = requests.get(f"https://eu-offering-api.kambicdn.com/offering/v2018/{op}/betoffer/event/{eid}.json",
                     params=K.Q, headers=A.UA, timeout=30).json()
    ev = (r.get("events") or [{}])[0]
    hn, an = K.nick(ev.get("homeName")), K.nick(ev.get("awayName"))
    out = []
    for b in r.get("betOffers", []):
        lab = b["criterion"].get("englishLabel", "")
        oc = [o for o in b.get("outcomes", []) if o.get("odds") and o.get("status", "OPEN") == "OPEN"]
        if "Half" in lab or "Odd/Even" in lab or len(oc) != 2: continue
        side = lambda o: (o.get("englishLabel") or o.get("label") or "").lower()
        if lab.startswith("Total Goals"):
            who = None if lab == "Total Goals" else "h" if K.nick(lab.replace("Total Goals by", "")) == hn else \
                "a" if K.nick(lab.replace("Total Goals by", "")) == an else "?"
            if who == "?" or not oc[0].get("line"): continue
            od = {("O" if side(o).startswith("over") else "U"): o["odds"] / 1000 for o in oc}
            out.append({"k": "ptot" if who else "tot", "who": who, "line": oc[0]["line"] / 1000, "odds": od})
        elif lab == "Both Teams To Score":
            out.append({"k": "btts", "who": None, "line": None, "odds": {("Y" if side(o).startswith("yes") else "N"): o["odds"] / 1000 for o in oc}})
        elif lab == "Handicap":
            od, line = {}, None
            for o in oc:
                w = "h" if K.nick(o.get("participant")) == hn else "a" if K.nick(o.get("participant")) == an else None
                if w: od[w] = o["odds"] / 1000; line = o["line"] / 1000 if w == "h" else line
            if len(od) == 2 and line is not None and line % 1: out.append({"k": "hcp", "who": None, "line": line, "odds": od})
    return out, hn, an


def _over(lam, line): return 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(int(line) + 1))


def model_p(mk, s, l1, l2, diff):
    """Probabilidad del modelo de un lado de un mercado (l1/l2 = goles esperados del local/visitante de Kambi)."""
    if mk["k"] == "tot": p = _over(l1 + l2, mk["line"]); return p if s == "O" else 1 - p
    if mk["k"] == "ptot": p = _over(l1 if mk["who"] == "h" else l2, mk["line"]); return p if s == "O" else 1 - p
    if mk["k"] == "btts": p = (1 - math.exp(-l1)) * (1 - math.exp(-l2)); return p if s == "Y" else 1 - p
    ph = sum(v for d, v in diff.items() if d + mk["line"] > 0)  # local con su hándicap
    return ph if s == "h" else 1 - ph


def leg_text(mk, s, home, away):
    """Texto de la pierna en el orden de Esoccer Battle (home/away ya colocados por el llamador)."""
    if mk["k"] == "tot": return f"{'Más' if s == 'O' else 'Menos'} de {mk['line']:g} goles"
    if mk["k"] == "ptot": return f"{'Más' if s == 'O' else 'Menos'} de {mk['line']:g} goles de {home if mk['who'] == 'h' else away}"
    if mk["k"] == "btts": return f"Ambos marcan: {'Sí' if s == 'Y' else 'No'}"
    h = mk["line"] if s == "h" else -mk["line"]
    return f"{home if s == 'h' else away} {h:+g}".replace("-", "−")


def judge(leg, hs, as_):
    """(acierto, porqué) de una pierna de estos mercados con el marcador (hs, as_) en el orden home/away de la pierna."""
    f = leg.get("fc") or {}
    k, line, s, who = f.get("k"), f.get("line"), f.get("s"), f.get("who")
    if k == "tot": v = hs + as_; return (v > line) == (s == "O"), f"hubo {v:g} goles ({hs:g}-{as_:g})"
    if k == "ptot":
        v = hs if who == "h" else as_; return (v > line) == (s == "O"), f"{leg['home'] if who == 'h' else leg['away']} marcó {v:g} ({hs:g}-{as_:g})"
    if k == "btts": ok = hs > 0 and as_ > 0; return ok == (s == "Y"), f"acabó {hs:g}-{as_:g}"
    if k == "hcp": d = (hs - as_) + line; return (d > 0) == (s == "h"), f"acabó {hs:g}-{as_:g}"
    return None, "pierna no reconocida"


def recent(df, nick, n=30):  # 30 > 10: backtest MSE goles −0.17 ±0.02
    """Media de goles a favor, en contra y totales del jugador en sus últimos `n` partidos (None si no hay)."""
    d = df[(df.p1 == nick) | (df.p2 == nick)].tail(n)
    if len(d) < 3: return None
    gf = [r.s1 if r.p1 == nick else r.s2 for r in d.itertuples()]; ga = [r.s2 if r.p1 == nick else r.s1 for r in d.itertuples()]
    return {"gf": sum(gf) / len(gf), "ga": sum(ga) / len(ga), "n": len(d)}


def h2h(df, a, b, n=8):
    """Últimos `n` cara a cara entre `a` y `b` (goles de a, goles de b), o None si hay menos de 4."""
    d = df[((df.p1 == a) & (df.p2 == b)) | ((df.p1 == b) & (df.p2 == a))].tail(n)
    if len(d) < 4: return None
    return [(r.s1, r.s2) if r.p1 == a else (r.s2, r.s1) for r in d.itertuples()]


def coherent(mk, s, r1, r2, h=None):
    """¿La pierna cuadra con lo que hace cada jugador últimamente? (r1/r2 = recent() del local/visitante de Kambi).
    «Menos» solo con margen claro (≥ 1 gol por debajo de la línea) y nunca en goles de un jugador goleador (≥ 3 de media)
    ni si él mismo marca cerca de la línea; «más» con al menos medio gol de margen."""
    if not (r1 and r2): return False
    if h and mk["k"] in ("tot", "ptot"):  # los cara a cara no deben llevar la contraria (backtest: si la contradicen, acierta ~55 % en vez de ~75 %)
        g = [x + y for x, y in h] if mk["k"] == "tot" else [x if mk["who"] == "h" else y for x, y in h]
        m = sum(g) / len(g)
        if (s == "O" and m <= mk["line"]) or (s == "U" and m >= mk["line"]): return False
    if h and mk["k"] == "hcp":  # hándicap: la diferencia media en sus duelos tampoco debe llevar la contraria (backtest: ~56 % vs ~70 %)
        m = sum(x - y for x, y in h) / len(h) + mk["line"]
        if (s == "h" and m <= 0) or (s != "h" and m >= 0): return False
    e1, e2 = (r1["gf"] + r2["ga"]) / 2, (r2["gf"] + r1["ga"]) / 2  # goles que suele haber de cada uno en este cruce
    if mk["k"] == "tot": t = e1 + e2; return t >= mk["line"] + 0.5 if s == "O" else t <= mk["line"] - 1.0
    if mk["k"] == "ptot":
        v, own = (e1, r1["gf"]) if mk["who"] == "h" else (e2, r2["gf"])
        if s == "O": return v >= mk["line"] + 0.5 and own >= mk["line"]
        return own < 3 and v <= mk["line"] - 1.0 and own <= mk["line"] - 1.0
    if mk["k"] == "btts": return min(e1, e2) > 1.2 if s == "Y" else min(e1, e2) < 0.8
    d = e1 - e2 + mk["line"]; return d > 0.5 if s == "h" else d < -0.5  # hándicap


def lessons(min_n=15, gap=0.10):
    """Aprender de los errores: tipos de pierna (mercado y lado) de las combinadas de FC 27 ya liquidadas que aciertan
    claramente menos de lo que el bot esperaba → se dejan de usar. {(k, s): (n, aciertos, prob. media)} de los vetados."""
    import json
    f = A.DATA / "chat_simuladas.json"
    try: bets = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError): return {}
    st = {}
    for b in bets:
        for l in b.get("legs", []):
            fc = l.get("fc")
            if not fc or l.get("ok") not in (True, False) or l.get("p") is None: continue
            x = st.setdefault((fc["k"], fc["s"]), [0, 0, 0.0]); x[0] += 1; x[1] += l["ok"] is True; x[2] += l["p"]
    try:  # además, todas las cuotas vistas en LeoVegas (data/fc/odds_leo.csv) cuyo partido ya se ha jugado
        o = pd.read_csv(LOG)
        if "kh" in o:
            h = pd.read_csv(E.HIST)[["id", "s1", "s2"]].dropna()
            o = o.merge(h, on="id")
            o["q"] = W * o.p_modelo + (1 - W) * o.p_casa
            for r in o[o.q >= 0.5].itertuples():
                same = str(r.kh) == str(r.p1).lower()
                hs, as_ = (r.s1, r.s2) if same else (r.s2, r.s1)  # en el orden de Kambi, como el registro
                line = None if pd.isna(r.line) else r.line
                ok, _ = judge({"home": "", "away": "", "fc": {"k": r.k, "who": None if pd.isna(r.who) else r.who, "line": line, "s": r.s}}, hs, as_)
                if ok is None: continue
                x = st.setdefault((r.k, r.s), [0, 0, 0.0]); x[0] += 1; x[1] += bool(ok); x[2] += r.q
    except (OSError, ValueError, KeyError) as e: print("lecciones FC", repr(e)[:80])
    return {k: (n, h, q / n) for k, (n, h, q) in st.items() if n >= min_n and h / n < q / n - gap}


def blend_w(min_ids=200, grid=(0.0, 0.15, 0.3, 0.5, 0.7, 1.0)):
    """Peso del modelo frente a la casa, aprendido de las cuotas de LeoVegas ya jugadas (odds_leo.csv). Se queda en W
    salvo que otro peso tenga menos log-loss por más de 2 errores estándar (agrupando por partido) con ≥ `min_ids` partidos."""
    try:
        o = pd.read_csv(LOG).drop_duplicates(["id", "k", "who", "line", "s"], keep="last")
        o = o.drop(columns=["s1", "s2", "p1_h"], errors="ignore").merge(pd.read_csv(E.HIST)[["id", "s1", "s2", "p1"]].dropna().rename(columns={"p1": "p1_h"}), on="id")
    except (OSError, ValueError, KeyError): return W
    if o.id.nunique() < min_ids: return W
    ys = []
    for r in o.itertuples():
        same = str(r.kh) == str(r.p1_h).lower(); hs, as_ = (r.s1, r.s2) if same else (r.s2, r.s1)
        ok, _ = judge({"home": "", "away": "", "fc": {"k": r.k, "who": None if pd.isna(r.who) else r.who, "line": None if pd.isna(r.line) else r.line, "s": r.s}}, hs, as_)
        ys.append(np.nan if ok is None else float(bool(ok)))
    o["y"] = ys; o = o.dropna(subset=["y"])
    def ll(w):
        q = np.clip(w * o.p_modelo + (1 - w) * o.p_casa, 1e-3, 1 - 1e-3)
        return (-(o.y * np.log(q) + (1 - o.y) * np.log(1 - q))).groupby(o.id).mean()
    base, best = ll(W), W
    for w in grid:
        d = base - ll(w)
        if d.mean() > 2 * d.std() / np.sqrt(len(d)) and d.mean() > (base - ll(best)).mean(): best = w
    print(f"FC 27 peso modelo/casa: {best} ({o.id.nunique()} partidos)")
    return best


KEY = ["id", "k", "who", "line", "s"]


def merge_log(old, new):
    """Une el registro de cuotas: la última cuota vista de cada pierna y, aparte, la primera (seen0/odds0/p_casa0),
    para medir si la casa mueve la cuota hacia lo que dice el bot antes del partido (CLV)."""
    c = pd.concat([old, new], ignore_index=True)
    for col, src in (("seen0", "seen"), ("odds0", "odds"), ("p_casa0", "p_casa")):
        c[col] = c[col].fillna(c[src]) if col in c else c[src]
    first = c.drop_duplicates(KEY, keep="first")[KEY + ["seen0", "odds0", "p_casa0"]]
    return c.drop(columns=["seen0", "odds0", "p_casa0"]).drop_duplicates(KEY, keep="last").merge(first, on=KEY, how="left")


LOG_DAYS = 30  # GitHub rechaza ficheros de más de 100 MB: el registro de cuotas guarda solo los últimos 30 días (~60 MB)


def trim_log(c, days=LOG_DAYS):
    """Quita del registro las cuotas vistas hace más de `days` días (las filas sin fecha legible se quedan)."""
    if c.empty or "seen" not in c: return c
    s = pd.to_datetime(c["seen"], utc=True, errors="coerce", format="mixed")
    return c[~(s < s.max() - pd.Timedelta(days=days))].reset_index(drop=True)


def past_index(h, n_rec=30, n_h2h=8):
    """recent()/h2h() «antes de la fecha d» sin filtrar el historial entero por partido (con 71 000 partidos y ~6 000
    con cuota, played() pasaba de 2 min por run): índices por jugador y por pareja ordenados por fecha + búsqueda binaria."""
    h = h.sort_values("date", kind="mergesort")
    side = pd.concat([pd.DataFrame({"pl": h.p1.values, "date": h.date.values, "gf": h.s1.values, "ga": h.s2.values}),
                      pd.DataFrame({"pl": h.p2.values, "date": h.date.values, "gf": h.s2.values, "ga": h.s1.values})]).sort_values("date", kind="mergesort")
    by = {k: (g.date.to_numpy(), g.gf.to_numpy(float), g.ga.to_numpy(float)) for k, g in side.groupby("pl", sort=False)}
    key = np.where(h.p1.values < h.p2.values, h.p1.values + "\t" + h.p2.values, h.p2.values + "\t" + h.p1.values)
    pairs = {k: (g.date.to_numpy(), g.p1.to_numpy(), g.s1.to_numpy(), g.s2.to_numpy()) for k, g in h.assign(_k=key).groupby("_k", sort=False)}
    def rec(nick, d):
        if nick not in by: return None
        ds, gf, ga = by[nick]; i = np.searchsorted(ds, d, "left"); j = max(0, i - n_rec)
        return None if i - j < 3 else {"gf": float(gf[j:i].mean()), "ga": float(ga[j:i].mean()), "n": int(i - j)}
    def hh(a, b, d):
        k = a + "\t" + b if a < b else b + "\t" + a
        if k not in pairs: return None
        ds, p1, s1, s2 = pairs[k]; i = np.searchsorted(ds, d, "left"); j = max(0, i - n_h2h)
        return None if i - j < 4 else [(s1[t], s2[t]) if p1[t] == a else (s2[t], s1[t]) for t in range(j, i)]
    return rec, hh


def played(veto=True):
    """Piernas con lógica (medias, cara a cara, vetos) de los partidos ya jugados con cuota de LeoVegas.
    DataFrame: date, id, k, s, ok, pc (prob. de la casa sin margen), odds. None si no hay registro."""
    try:
        o = pd.read_csv(LOG).drop_duplicates(KEY, keep="last")
        h = pd.read_csv(E.HIST).dropna(subset=["s1", "s2"])
    except (OSError, ValueError): return None
    o = o.drop(columns=["p1", "p2"], errors="ignore").merge(h[["id", "s1", "s2", "p1", "p2", "date"]], on="id")
    rec, h2h_at = past_index(h[["date", "p1", "p2", "s1", "s2"]].astype({"p1": str, "p2": str}))
    rows = []
    for gid, g in o.groupby("id"):
        r0 = g.iloc[0]; same = str(r0.kh) == str(r0.p1).lower()
        a, b = (r0.p1, r0.p2) if same else (r0.p2, r0.p1)
        r1, r2, hh = rec(a, r0.date), rec(b, r0.date), h2h_at(a, b, r0.date)
        hs, as_ = (r0.s1, r0.s2) if same else (r0.s2, r0.s1)
        for r in g.itertuples():
            if veto and (r.k, r.s) in VETO: continue
            mk = {"k": r.k, "who": None if pd.isna(r.who) else r.who, "line": None if pd.isna(r.line) else r.line}
            if not coherent(mk, r.s, r1, r2, hh): continue
            ok, _ = judge({"home": "", "away": "", "fc": {**mk, "s": r.s}}, hs, as_)
            if ok is not None: rows.append((r0.date, gid, r.k, r.s, bool(ok), r.p_casa, r.odds))
    return pd.DataFrame(rows, columns=["date", "id", "k", "s", "ok", "pc", "odds"])


def auto_veto(x=None, min_n=100):
    """Tipos de pierna (mercado, lado) que, con la lógica puesta, aciertan MENOS que lo que espera la propia casa en las
    dos mitades del registro (por fecha) con ≥ `min_n` piernas: no aportan nada y pierden el margen → se vetan solos."""
    save = x is None
    x = played(veto=False) if x is None else x
    if x is None or not len(x): return set()
    if save:  # rentabilidad real por pierna (1 € a cada una), para avisar en las combinadas
        try: ROI_F.write_text(json.dumps({"roi": float(np.where(x.ok, x.odds - 1, -1.0).mean()), "n": int(x.id.nunique())}))
        except OSError: pass
    x = x.sort_values("date"); ids = x.id.drop_duplicates().tolist(); first = set(ids[:len(ids) // 2])
    out = set()
    for (k, s), g in x.groupby(["k", "s"]):
        if len(g) < min_n: continue
        halves = [g[g.id.isin(first)], g[~g.id.isin(first)]]
        if all(len(m) and m.ok.mean() < m.pc.mean() for m in halves): out.add((k, s))
    return out


def leo_report():
    """Balance honesto con cuotas reales de LeoVegas: 1 € a cada pierna que habría pasado la lógica. Texto para el chat."""
    x = played()
    if x is None: return "🎮⚽ Aún no hay cuotas de LeoVegas guardadas."
    if not len(x): return "🎮⚽ Aún no hay partidos jugados con cuotas de LeoVegas."
    pnl = np.where(x.ok, x.odds - 1, -1.0)
    return (f"🎮⚽ <b>FC 27 con cuotas reales de LeoVegas</b>\n{x.id.nunique()} partidos jugados · {len(x)} apuestas que pasan la lógica\n"
            f"✅ Acierta {x.ok.mean():.0%} (la casa esperaba {x.pc.mean():.0%}): el bot saca {100 * (x.ok.mean() - x.pc.mean()):+.1f} puntos\n"
            f"✂️ Margen de LeoVegas: {100 * (1 / x.odds - x.pc).mean():.1f} puntos por apuesta (lo que habría que superar)\n"
            f"{'🟢' if pnl.sum() > 0 else '🔴'} 1 € a cada una: {pnl.sum():+.2f} € ({pnl.mean():+.1%} por apuesta)\n"
            f"{'Va por delante de la casa.' if pnl.mean() > 2 * pnl.std() / np.sqrt(len(pnl)) else 'Sin ventaja demostrada: el margen de la casa se come el acierto. Sin dinero real.'}")


def candidates(hours=3, push=True):
    """(piernas candidatas, nº de partidos con cuotas). Cada candidata: dict con lo necesario para mostrar y simular."""
    t0 = time.time()
    m, df = model(); t1 = time.time()
    games = scheduled(hours); t2 = time.time()
    evs = K.esoccer_events(OP); t3 = time.time()
    print(f"combinada FC 27: modelo {t1 - t0:.0f} s · calendario {t2 - t1:.0f} s ({len(games)}) · {BOOK} {t3 - t2:.0f} s ({len(evs)})", flush=True)
    cands, priced, log = [], 0, []
    w = blend_w()
    banned = set(lessons()) | auto_veto()  # una vez por pasada, no por partido
    now = pd.Timestamp.now(tz="UTC")
    for g in games:
        e = K.find_esoccer(g["p1"], g["p2"], pd.Timestamp(g["date"]), evs)
        if not e: continue
        try: mks, hn, an = offers(e["id"])
        except (requests.RequestException, ValueError) as ex: print("LeoVegas", e["id"], ex); continue
        if not mks: continue
        priced += 1
        swap = hn != g["p1"].lower()  # Kambi pone al revés local y visitante
        lh, la = m.lam(g["league"], g["p1"], g["p2"]), m.lam(g["league"], g["p2"], g["p1"])
        l1, l2 = (la, lh) if swap else (lh, la)  # en el orden de Kambi
        _, _, diff = E.markets(l1, l2)
        best = None
        r1, r2 = recent(df, g["p2"] if swap else g["p1"]), recent(df, g["p1"] if swap else g["p2"])  # orden de Kambi
        hh = h2h(df, g["p2"] if swap else g["p1"], g["p1"] if swap else g["p2"])
        for mk in mks:
            inv = {s: 1 / o for s, o in mk["odds"].items()}; t = sum(inv.values())
            for s, o in mk["odds"].items():
                pm, pc = model_p(mk, s, l1, l2, diff), inv[s] / t
                q = w * pm + (1 - w) * pc
                log.append({"seen": now.isoformat(), "id": g["id"], "start": g["date"], "p1": g["p1"], "p2": g["p2"], "liga": g["league"], "kh": hn,
                            "k": mk["k"], "who": mk["who"], "line": mk["line"], "s": s, "odds": o, "p_modelo": round(pm, 4), "p_casa": round(pc, 4)})
                if not (P_MIN <= q <= P_MAX): continue
                if not (pm >= 0.5 and pc >= 0.45 and coherent(mk, s, r1, r2, hh)): continue
                if (mk["k"], s) in banned or (mk["k"], s) in VETO: continue  # este tipo de pierna ya ha fallado más de lo esperado  # con lógica: modelo, casa y medias de acuerdo
                c = (q * o - 1, q, o, mk, s, pm, pc)
                if best is None or c[0] > best[0]: best = c
        if not best: continue
        edge, q, o, mk, s, pm, pc = best
        # al orden de Esoccer Battle (el de los resultados guardados)
        flip = {"h": "a", "a": "h"}
        mk2 = {**mk, "who": flip.get(mk["who"], mk["who"]) if swap else mk["who"], "line": (-mk["line"] if swap and mk["k"] == "hcp" else mk["line"])}
        s2 = flip.get(s, s) if swap and mk["k"] == "hcp" else s
        lp1, lp2 = lh, la
        cands.append({"edge": edge, "q": q, "odds": o, "pm": pm, "pc": pc, "g": g, "l1": lp1, "l2": lp2,
                      "txt": leg_text(mk2, s2, g["p1"], g["p2"]), "fc": {"k": mk2["k"], "who": mk2["who"], "line": mk2["line"], "s": s2},
                      "form": (E.form(df, g["p1"]), E.form(df, g["p2"])), "rec": (r2, r1) if swap else (r1, r2)})
    if log:
        try:
            old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
            trim_log(merge_log(old, pd.DataFrame(log))).to_csv(LOG, index=False)
            if push: import simulaciones; simulaciones.push("datos: cuotas FC 27 de LeoVegas", LOG)  # para que aprenda con ellas
        except OSError as ex: print("odds_leo", ex)
    print(f"combinada FC 27: {len(games)} partidos, {priced} con cuotas de {BOOK}, {len(cands)} piernas")
    return cands, priced


def combo(target=10.0, hours=3, cands=None):
    """(texto HTML, piernas para simular, cuota, prob.) de la combinada de FC 27; (texto, None, …) si no hay."""
    if cands is None: cands, priced = candidates(hours)
    else: priced = len(cands)
    value = [c for c in cands if c["edge"] >= EDGE]
    pool = sorted(value, key=lambda c: -c["edge"]) + sorted([c for c in cands if c["edge"] < EDGE], key=lambda c: -c["edge"])
    legs, odds, p = [], 1.0, 1.0
    for c in pool:
        if odds >= target: break
        legs.append(c); odds *= c["odds"]; p *= c["q"]
    if len(legs) < 2:
        return (f"Ahora mismo no hay partidos de FC 27 con mercados de {BOOK} suficientes ({priced} con cuotas en las "
                f"próximas {hours} h). Hay partidos casi cada hora: prueba en un rato.", None, None, None)
    legs.sort(key=lambda c: c["g"]["date"]); ev = p * odds - 1
    TZ = "Europe/Madrid"
    out = [f"🎮⚽ <b>Combinada FC 27 · objetivo {target:g}</b> (cuotas de {BOOK}; una pierna por partido)"]
    nb = sum(c["edge"] < EDGE for c in legs)
    if nb: out.append(f"⚠️ {nb} de las {len(legs)} piernas no tienen ventaja clara: son las menos malas para llegar a la cuota.")
    for c in legs:
        g = c["g"]; t = pd.Timestamp(g["date"]).tz_convert(TZ)
        out.append(f"<b>{A.esc(g['p1'])} – {A.esc(g['p2'])}</b> · {t:%H:%M} · {A.esc(g['league'])}\n"
                   f"  📊 Goles esperados: {A.esc(g['p1'])} {c['l1']:.1f} · {A.esc(g['p2'])} {c['l2']:.1f} · forma {c['form'][0]} | {c['form'][1]}\n"
                   + "".join(f"  ⚽ {A.esc(nm)}: marca {r['gf']:.1f} y recibe {r['ga']:.1f} de media (últimos {r['n']})\n"
                             for nm, r in zip((g["p1"], g["p2"]), c.get("rec") or (None, None)) if r) +
                   f"  • {A.esc(c['txt'])} @ {c['odds']:.2f} (bot {c['q']:.0%}: modelo {c['pm']:.0%}, casa {c['pc']:.0%}; ventaja {c['edge']:+.0%})")
    out.append(f"{len(legs)} piernas · cuota <b>{odds:.1f}</b>: 1 € → {odds:.0f} € · acierta el <b>{p:.1%}</b> de las veces.")
    if odds < target: out.append(f"⚠️ Con estos partidos llego a cuota {odds:.1f}.")
    out.append(f"{'🟢' if ev > 0 else '🔴'} Según el bot, a la larga {'ganas' if ev > 0 else 'pierdes'} {abs(ev):.0%}. "
               "La casa cobra mucho margen en FC 27: es lotería, simúlala antes de poner dinero.")
    rr = real_roi()
    if rr and legs:  # lo medido con cuotas reales, no lo que cree el bot
        out.append(f"📉 Con las cuotas reales de LeoVegas ({rr[1]} partidos) cada pierna pierde {-rr[0]:.1%}: "
                   f"una combinada de {len(legs)} devuelve ~{(1 + rr[0]) ** len(legs):.0%} de lo apostado a la larga.")
    sim = [dict(src="fc", side=None, home=c["g"]["p1"], away=c["g"]["p2"], start=str(pd.Timestamp(c["g"]["date"])),
                txt=c["txt"], odds=c["odds"], p=round(c["q"], 4), fc=c["fc"]) for c in legs]
    return "\n".join(out), sim, odds, p
