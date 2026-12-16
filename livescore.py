"""Resultados finales de fútbol de LiveScore (API pública, sin clave). Cubre muchas ligas menores que ESPN no tiene
(Serie D, Tercera, segundas de Eslovaquia/Serbia...). simulaciones.py lo usa como respaldo antes de dar una pierna por nula."""
import pandas as pd
import requests

URL = "https://prod-public-api.livescore.com/v1/api/app/date/soccer/{day}/0?MD=1"
DONE = {"FT", "AET", "AP"}  # final, tras prórroga, tras penaltis
VOID = {"Postp.", "Canc.", "Abd.", "Aband."}
_DAYS = {}


def day(d):
    """[{home, away, hs, as, estado, start}] de un día (UTC); en caché por proceso."""
    key = f"{pd.Timestamp(d):%Y%m%d}"
    if key not in _DAYS:
        try:
            r = requests.get(URL.format(day=key), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            stages = r.json().get("Stages", []) if r.ok else []
        except (requests.RequestException, ValueError) as e:
            print("livescore", repr(e)[:80]); return []  # sin caché: se reintenta en la próxima pasada
        out = []
        for s in stages:
            for e in s.get("Events", []):
                try: home, away = e["T1"][0]["Nm"], e["T2"][0]["Nm"]
                except (KeyError, IndexError): continue
                st = e.get("Eps", "")
                out.append({"home": home, "away": away, "estado": "post" if st in DONE else "void" if st in VOID else st,
                            "hs": float(e["Tr1"]) if str(e.get("Tr1", "")).isdigit() else None,
                            "as": float(e["Tr2"]) if str(e.get("Tr2", "")).isdigit() else None,
                            "liga": f"{s.get('Cnm', '')} · {s.get('Snm', '')}"})
        _DAYS[key] = out
    return _DAYS[key]


def find(leg, same):
    """Partido terminado de la pierna (o {"estado": "void"} si se suspendió); None si LiveScore no lo tiene.
    `same(leg, home, away)` es el comparador de nombres de simulaciones.py."""
    t = pd.Timestamp(leg.get("start") or leg.get("creada"))
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    for d in (t, t - pd.Timedelta(days=1), t + pd.Timedelta(days=1)):  # el día de LiveScore puede no ser el UTC
        for g in day(d):
            if same(leg, g["home"], g["away"]):
                if g["estado"] == "void": return {"estado": "void"}
                if g["estado"] == "post" and g["hs"] is not None:
                    return {**g, "home": leg["home"], "away": leg["away"], "team_stats": {}}
    return None
