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
STEP = {"5min": 5, "15min": 15, "1h": 60, "4h": 240, "1day": 1440}


def get(tf, size, end=None, tries=3):
    try:
        j = requests.get("https://api.twelvedata.com/time_series", timeout=30, params={
            "symbol": "XAU/USD", "interval": tf, "outputsize": size,
            "timezone": "UTC", "apikey": os.environ["TWELVE_KEY"],
            **({"end_date": end} if end else {})}).json()
    except Exception as e:
        raise SystemExit(f"Twelve Data xatosi: {type(e).__name__}") from None
    if j.get("code") == 429 and tries > 1:     # daqiqalik limit: kutib qayta urinish
        time.sleep(65)
        return get(tf, size, end, tries - 1)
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
    d["ema20"] = d.close.ewm(span=20, adjust=False).mean()
    diff = d.close.diff()
    up = diff.clip(lower=0).rolling(14).mean()
    down = (-diff).clip(lower=0).rolling(14).mean()
    d["rsi"] = 100 * up / (up + down)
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


def fibo(side, h1, entry):
    """Oxirgi 48 ta H1 impulsidan necha foiz qaytildi (0.5 = 50%). Aniqlanmasa None."""
    w = h1.tail(48).reset_index(drop=True)
    if side == "BUY":
        i = w.high.idxmax()
        top, bot = w.high[i], w.low[:i+1].min()
        return (top - entry) / (top - bot) if top > bot else None
    i = w.low.idxmin()
    bot, top = w.low[i], w.high[:i+1].max()
    return (entry - bot) / (top - bot) if top > bot else None


def confirm(side, m5, m15, h1, d1, entry, t):
    """Tasdiqlar: xabarda ko'rsatiladi, backtestda alohida sinaladi.faqat xabar va backtest uchun."""
    k = 1 if side == "BUY" else -1
    day = d1.iloc[:d1.end.searchsorted(t, "right")]
    five = m5.iloc[:m5.end.searchsorted(t, "right")]
    r = m15.rsi.iloc[-1]
    f = fibo(side, h1, entry)
    return {
        "d1": bool(len(day) > 200 and day.trend.iloc[-1] == k),
        "rsi": bool(45 <= r <= 68 if k == 1 else 32 <= r <= 55),
        "m5": bool(len(five) > 20 and (five.close.iloc[-1] - five.ema20.iloc[-1]) * k > 0),
        "fibo": bool(f is not None and 0.5 <= f <= 0.786),
    }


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
    for tf in ("15min", "1h", "4h", "1day"):
        d = get(tf, size)
        out.append(prepare(d[d.end <= now].reset_index(drop=True)))
    return now, out


def recent_m5(now, since=None):
    """Yopilgan M5 shamlar. since berilsa, o'sha vaqtgacha sahifalab yuklaydi."""
    d = get("5min", 100 if since is None else 5000)
    for _ in range(4):
        if since is None or d.end.iloc[0] <= since:
            break
        old = get("5min", 5000, end=d.datetime.iloc[0])
        d = pd.concat([old, d]).drop_duplicates("datetime").sort_values("end").reset_index(drop=True)
    return prepare(d[d.end <= now].reset_index(drop=True))


def load_m5(now, start=None):
    """M5 shamlar. start berilsa, o'sha vaqtgacha bo'laklab orqaga yuklaydi."""
    parts, end = [], None
    for _ in range(5):
        d = get("5min", 100 if start is None else 5000, end)
        parts.insert(0, d)
        if start is None or d.end.iloc[0] <= start:
            break
        end = d.datetime.iloc[0]
    d = pd.concat(parts).drop_duplicates("datetime")
    return prepare(d[d.end <= now].reset_index(drop=True))


def live():
    now, (m15, h1, h4, d1) = load(600)
    if now - m15.end.iloc[-1] > timedelta(minutes=14):
        return print("Sham eski, signal yo'q.")
    s = find_signal(m15.tail(150), h1, h4)
    if not s:
        return print("Signal yo'q.")
    side, entry, stop, tp, level = s
    t = m15.end.iloc[-1]
    c = confirm(side, load_m5(now), m15, h1, d1, entry, t)
    news = news_block(now)
    if news:
        return print("Yangilik filtri:", news)
    send(f"{side} XAUUSD (M15)\nKirish: {entry:.2f}\nSL: {stop:.2f}\nTP: {tp:.2f}\n"
         f"0.01 lotda risk taxminan {abs(entry-stop):.2f} $ (1 lot = 100 untsiya bo'lsa)\n\n"
         f"Sabab: D1, H4, H1 trend mos, {level:.2f} darajada sweep, BOS, OB ga qaytish.\n"
         f"Tasdiq {sum(c.values())}/4: "
         + ", ".join(f"{n} {'✅' if c[k] else '❌'}" for k, n in
                     (("d1", "D1"), ("m5", "M5"), ("rsi", "RSI"), ("fibo", "Fibo"))) + "\n"
         "XM narxi farq qilishi mumkin. Avval DEMO.")


def simulate(m15, signals, allow):
    """Bir vaqtda bitta savdo. allow(tasdiqlar) signalni olish-olmaslikni hal qiladi."""
    results, free = [], 0
    for i, (s, c) in signals.items():
        if i < free or not allow(c):
            continue
        side, entry, stop, tp, _ = s
        k = 1 if side == "BUY" else -1
        for j in range(i+1, len(m15)):
            x = m15.iloc[j]
            hit_sl = (x.low <= stop) if k == 1 else (x.high >= stop)
            hit_tp = (x.high >= tp) if k == 1 else (x.low <= tp)
            if hit_sl or hit_tp:          # ikkalasi bo'lsa: SL
                exit_ = stop if hit_sl else tp
                results.append(((exit_-entry)*k-COST)/abs(entry-stop))
                free = j+1
                break
        else:
            break                         # savdo hali yopilmagan
    return results


def backtest():
    now, (m15, h1, h4, d1) = load(5000)
    m5 = recent_m5(now, since=m15.end.iloc[200])
    m5 = load_m5(pd.Timestamp.now(tz="UTC"), m15.end.iloc[200])
    signals = {}
    for i in range(200, len(m15)-1):
        t = m15.end.iloc[i]
        a = h1.iloc[:h1.end.searchsorted(t, "right")]
        b = h4.iloc[:h4.end.searchsorted(t, "right")]
        if len(a) <= 200 or len(b) <= 200:
            continue
        window = m15.iloc[i-149:i+1]
        s = find_signal(window, a.tail(300), b)
        if s:
            signals[i] = (s, confirm(s[0], m5, window, a, d1, s[1], t))
    lines = []
    for name, allow in (("HAMMASI birga", lambda c: all(c.values())),
                        ("Filtrsiz", lambda c: True),
                        ("+D1", lambda c: c["d1"]),
                        ("+RSI", lambda c: c["rsi"]),
                        ("+M5", lambda c: c["m5"]),
                        ("+Fibo", lambda c: c["fibo"])):
        res = simulate(m15, signals, allow)
        n, wins = len(res), sum(x > 0 for x in res)
        lines.append(f"{name}: {n} savdo, {wins} yutgan "
                     f"({100*wins/max(n,1):.0f}%), {sum(res):+.1f} R")
    send(f"BACKTEST {m15.datetime.iloc[200][:10]} - {m15.datetime.iloc[-1][:10]}\n"
         + "\n".join(lines) +
         "\nYangilik filtri hisobga olinmagan. 100 tadan kam savdo xulosaga yetmaydi.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "live"
    if mode == "test":
        send("Bot ulandi. Narx: %.2f" % get("15min", 1).close.iloc[-1])
    elif mode == "backtest":
        backtest()
    else:
        live()
