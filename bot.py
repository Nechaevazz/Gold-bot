"""XAUUSD signal boti (Twelve Data -> Telegram). Savdo OCHMAYDI.
Qoida: H4+H1 trend -> H1 SNR zonasida M15 sweep -> BOS -> OB ga birinchi qaytish."""
import os, re, sys, time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

RR = 2.0          # TP = risk x 2
COST = 0.30       # backtestda spread+slippage, $ (XM bilan solishtiring)
NEWS_MIN = 30     # USD yangiligidan oldin/keyin, daqiqa
MIN_ATR = 1.0     # M15 ATR bundan past bo'lsa bozor "o'lik" (bayram)
STEP = {"15min": 15, "1h": 60, "4h": 240}


def get(tf, size):
    try:
        j = requests.get("https://api.twelvedata.com/time_series", timeout=30, params={
            "symbol": "XAU/USD", "interval": tf, "outputsize": size,
            "timezone": "UTC", "apikey": os.environ["TWELVE_KEY"]}).json()
    except Exception as e:
        raise SystemExit(f"Twelve Data xatosi: {type(e).__name__}") from None
    if j.get("status") != "ok":
        raise SystemExit(f"Twelve Data: {j.get('message')}")
    d = pd.DataFrame(j["values"])[::-1].reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        d[c] = d[c].astype(float)
    d["end"] = pd.to_datetime(d["datetime"], utc=True) + pd.Timedelta(minutes=STEP[tf])
    return d


def atr(d):
    p = d.close.shift()
    tr = pd.concat([d.high-d.low, (d.high-p).abs(), (d.low-p).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/14, adjust=False).mean()


def prepare(d):
    d = d.copy()
    e50 = d.close.ewm(span=50, adjust=False).mean()
    e200 = d.close.ewm(span=200, adjust=False).mean()
    d["trend"] = np.where((d.close > e50) & (e50 > e200), 1,
                 np.where((d.close < e50) & (e50 < e200), -1, 0))
    d["atr"] = atr(d)
    return d


def pivots(v, k=3):
    """Tasdiqlangan pastki pivotlar (o'ngida k ta sham bor)."""
    return [i for i in range(k, len(v)-k) if v[i] == v[i-k:i+k+1].min()]


def mirror(d):
    """SELL = teskari narxdagi BUY."""
    m = d.copy()
    m["open"], m["close"] = -d.open, -d.close
    m["high"], m["low"] = -d.low, -d.high
    return m


def buy_setup(m15, h1, a):
    o, h, l, c = (m15[x].to_numpy() for x in ("open", "high", "low", "close"))
    i = len(c)-1
    hl = h1.low.to_numpy()[-300:]
    supports = [hl[p] for p in pivots(hl)]
    zone = 0.5*h1.atr.iloc[-1]
    lows, highs = pivots(l), pivots(-h)
    for s in range(i-2, max(i-24, 10), -1):          # sweep shami
        pl = [p for p in lows if p+3 < s]
        ph = [p for p in highs if p+3 < s]
        if not pl or not ph:
            continue
        level = l[pl[-1]]
        if not (l[s] < level < c[s]):
            continue
        if not any(abs(l[s]-x) <= zone for x in supports):
            continue
        b = next((j for j in range(s+1, i) if c[j] > h[ph[-1]]), None)
        if b is None:
            continue
        ob = next((j for j in range(b-1, s-4, -1) if c[j] < o[j]), None)
        if ob is None:
            continue
        top, bottom = h[ob], l[ob]
        if (l[b+1:i] <= top).any():                  # OB allaqachon test qilingan
            continue
        if l[i] <= top and c[i] > bottom and l[b:i+1].min() > l[s]:
            stop = l[s]-0.2*a
            if 0 < c[i]-stop <= 4*a:
                return c[i], stop, level
    return None


def find_signal(m15, h1, h4):
    """m15/h1/h4 faqat yopilgan shamlar."""
    a = m15.atr.iloc[-1]
    side = h4.trend.iloc[-1]
    if a < MIN_ATR or side == 0 or h1.trend.iloc[-1] != side:
        return None
    if side == 1:
        r = buy_setup(m15, h1, a)
    else:
        r = buy_setup(mirror(m15), mirror(h1), a)
    if not r:
        return None
    entry, stop, level = (x*side for x in r)
    return ("BUY" if side == 1 else "SELL"), entry, stop, entry+(entry-stop)*RR, level


def news_block(now):
    """Kalendar ochilmasa ham signal bloklanadi."""
    try:
        items = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                             timeout=30, headers={"User-Agent": "bot"}).json()
        for x in items:
            if x.get("country") == "USD" and x.get("impact") == "High":
                t = pd.to_datetime(x["date"], utc=True)
                if abs((t-now).total_seconds()) <= NEWS_MIN*60:
                    return x.get("title", "USD yangilik")
    except Exception:
        return "kalendar ochilmadi"
    return None


def send(text):
    # Ko'chirishda qo'shilgan bo'sh joy, qo'shtirnoq yoki "bot" so'zi olib tashlanadi.
    raw = os.environ.get("TG_TOKEN", "")
    found = re.search(r"\d{6,}:[A-Za-z0-9_-]{30,}", "".join(raw.split()))
    if not found:
        raise SystemExit(f"TG_TOKEN formati noto'g'ri (uzunligi {len(raw)}, "
                         "kutilgani taxminan 46: raqamlar, ':' va harflar).")
    chat = "".join(os.environ.get("TG_CHAT", "").split())
    url = f"https://api.telegram.org/bot{found.group()}/sendMessage"
    try:
        j = requests.post(url, json={"chat_id": chat, "text": text}, timeout=30).json()
    except Exception as e:
        raise SystemExit(f"Telegramga ulanib bo'lmadi: {type(e).__name__}") from None
    if not j.get("ok"):
        raise SystemExit(f"Telegram xatosi {j.get('error_code')}: {j.get('description')}")


def load(size):
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for tf in ("15min", "1h", "4h"):
        d = get(tf, size)
        out.append(prepare(d[d.end <= now].reset_index(drop=True)))
    return now, out


def live():
    now, (m15, h1, h4) = load(600)
    if now - m15.end.iloc[-1] > timedelta(minutes=14):
        return print("Sham eski, signal yo'q.")
    s = find_signal(m15.tail(150), h1, h4)
    if not s:
        return print("Signal yo'q.")
    news = news_block(now)
    if news:
        return print("Yangilik filtri:", news)
    side, entry, stop, tp, level = s
    send(f"{side} XAUUSD (M15)\nKirish: {entry:.2f}\nSL: {stop:.2f}\nTP: {tp:.2f}\n"
         f"0.01 lotda risk taxminan {abs(entry-stop):.2f} $ (1 lot = 100 untsiya bo'lsa)\n\n"
         f"Sabab: H4 va H1 trend mos, {level:.2f} darajada sweep, BOS, OB ga qaytish.\n"
         "XM narxi farq qilishi mumkin. Avval DEMO.")


def backtest():
    _, (m15, h1, h4) = load(5000)
    results, i = [], 200
    while i < len(m15)-1:
        t = m15.end.iloc[i]
        a = h1.iloc[:h1.end.searchsorted(t, "right")]
        b = h4.iloc[:h4.end.searchsorted(t, "right")]
        s = find_signal(m15.iloc[i-149:i+1], a.tail(300), b) if len(a) > 200 and len(b) > 200 else None
        if s:
            side, entry, stop, tp, _ = s
            k = 1 if side == "BUY" else -1
            for j in range(i+1, len(m15)):
                x = m15.iloc[j]
                hit_sl = (x.low <= stop) if k == 1 else (x.high >= stop)
                hit_tp = (x.high >= tp) if k == 1 else (x.low <= tp)
                if hit_sl or hit_tp:          # ikkalasi bo'lsa: SL
                    exit_ = stop if hit_sl else tp
                    results.append(((exit_-entry)*k-COST)/abs(entry-stop))
                    i = j
                    break
        i += 1
    n = len(results)
    wins = sum(r > 0 for r in results)
    send(f"BACKTEST {m15.datetime.iloc[200][:10]} - {m15.datetime.iloc[-1][:10]}\n"
         f"Savdolar: {n}\nYutgan: {wins}\nYutuq foizi: {100*wins/max(n,1):.0f}%\n"
         f"Jami: {sum(results):+.1f} R (1R = bitta savdo riski)\n"
         "Yangilik filtri hisobga olinmagan. 100 tadan kam savdo xulosaga yetmaydi.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "live"
    if mode == "test":
        send("Bot ulandi. Narx: %.2f" % get("15min", 1).close.iloc[-1])
    elif mode == "backtest":
        backtest()
    else:
        live()
