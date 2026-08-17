"""
MLP-автоэнкодер, обучающийся "нормальному" профилю процесса.
Аномалии (RAM-флудинг, CPU-зомби/спиннеры) дают высокую reconstruction error.

Ключевое свойство: процесс, который простаивает (cpu≈0) и стабилен
(рост RSS≈0), ВСЕГДА норма, какой бы большой RSS ни был. Браузер на 4 ГБ
без активности — норма. Сигнал аномалии — динамика (рост, cpu), не размер.

Архитектура: 8 → 16 → 6 → 16 → 8 (ReLU скрытые, tanh выход). ~11 КБ весов.
Консервируется в Go-бинарник через go:embed.

Признаки (порядок normalisation):
  0 log1p(cpu_pct)  1 log1p(mem_pct)  2 log1p(rss_mb)
  3 sign(rss_g)*log1p(|rss_g_mb/s|)   4 cpu_delta
  5 log1p(threads)  6 log1p(age_s)    7 log1p(io_bytes/s)
"""
from __future__ import annotations
import json, math, os, sys
from dataclasses import dataclass
import numpy as np

RNG = np.random.default_rng(20240721)
FEATURE_NAMES = ["cpu_log","mem_log","rss_log","rss_growth","cpu_delta",
                 "threads_log","age_log","io_log"]
LAYOUT = [8, 16, 6, 16, 8]


def _clip(x, lo=-10.0, hi=10.0):
    return np.clip(x, lo, hi)


def _to_features(cpu_pct, mem_pct, rss_mb, rss_growth, cpu_delta,
                 threads, age_s, io_rate):
    f = np.column_stack([
        np.log1p(np.maximum(np.asarray(cpu_pct, dtype=np.float32), 0.0)),
        np.log1p(np.maximum(np.asarray(mem_pct, dtype=np.float32), 0.0)),
        np.log1p(np.maximum(np.asarray(rss_mb, dtype=np.float32), 0.0)),
        np.sign(rss_growth) * np.log1p(np.abs(rss_growth)),
        np.asarray(cpu_delta, dtype=np.float32),
        np.log1p(np.maximum(np.asarray(threads, dtype=np.float32), 0.0)),
        np.log1p(np.maximum(np.asarray(age_s, dtype=np.float32), 0.0)),
        np.log1p(np.maximum(np.asarray(io_rate, dtype=np.float32), 0.0)),
    ]).astype(np.float32)
    return _clip(f)


def gen_normal(n):
    """Бенефисные процессы: размер свободен, динамика (cpu/рост) ≈ 0.
    2-компонентная смесь по размеру — модель видит много крупных легитимных
    процессов (браузеры, IDE, Electron)."""
    big = RNG.random(n) < 0.25
    # CPU: смесь idle + легитимных всплесков (рендер, индексация, компиляция).
    # Иначе модель считает 17% cpu аномалией и флагает NotificationCenter.
    cpu_idle = np.clip(RNG.exponential(scale=1.0, size=n) + RNG.uniform(0, 0.3, n), 0, 5)
    cpu_burst = np.clip(RNG.uniform(10, 60, size=n), 0, 60)
    cpu_pct = np.where(RNG.random(n) < 0.15, cpu_burst, cpu_idle)
    mem_small = np.clip(RNG.exponential(scale=0.5, size=n) + RNG.uniform(0, 0.3, n), 0, 30)
    mem_large = np.clip(RNG.uniform(3.0, 25.0, size=n), 0, 30)
    mem_pct = np.where(big, mem_large, mem_small)
    rss_small = np.clip(RNG.lognormal(mean=2.5, sigma=1.2, size=n), 0.5, 8192)
    rss_large = np.clip(RNG.lognormal(mean=6.5, sigma=1.0, size=n), 0.5, 8192)
    rss_mb = np.where(big, rss_large, rss_small)
    rss_growth = np.clip(RNG.normal(0.0, 0.8, size=n), -15, 15)
    cpu_delta = np.clip(RNG.normal(0.0, 2.0, size=n), -50, 50)
    threads = np.clip(RNG.lognormal(mean=2.5, sigma=1.1, size=n), 1, 1024)
    age_s = np.clip(RNG.lognormal(mean=7.0, sigma=2.2, size=n), 1, 30*24*3600)
    io_rate = np.clip(RNG.lognormal(mean=5.5, sigma=3.0, size=n), 0, 60*1024*1024)
    return _to_features(cpu_pct, mem_pct, rss_mb, rss_growth, cpu_delta,
                        threads, age_s, io_rate)


def gen_anomaly(n):
    out = np.zeros((n, 8), dtype=np.float32)
    kinds = RNG.integers(0, 4, size=n)
    for i in range(n):
        k = kinds[i]
        if k == 0:      # RAM-флуд
            cpu, mem, rss, g = RNG.uniform(5,40), RNG.uniform(35,95), RNG.uniform(1024,16384), RNG.uniform(50,2000)
            cd, thr, age, io = RNG.uniform(-5,15), RNG.uniform(1,64), RNG.uniform(5,600), RNG.uniform(1e5,5e7)
        elif k == 1:    # CPU-хог
            cpu, mem, rss, g = RNG.uniform(85,100), RNG.uniform(0.5,15), RNG.uniform(10,512), RNG.uniform(-5,20)
            cd, thr, age, io = RNG.uniform(20,60), RNG.uniform(1,8), RNG.uniform(30,3600), RNG.uniform(0,1e4)
        elif k == 2:    # спиннер/зомби-подобный
            cpu, mem, rss, g = RNG.uniform(70,99), RNG.uniform(0.1,3), RNG.uniform(0.5,8), RNG.uniform(-1,1)
            cd, thr, age, io = RNG.uniform(10,40), RNG.uniform(1,4), RNG.uniform(120,86400), RNG.uniform(0,500)
        else:           # смешанный
            cpu, mem, rss, g = RNG.uniform(60,100), RNG.uniform(40,90), RNG.uniform(2048,32768), RNG.uniform(100,1500)
            cd, thr, age, io = RNG.uniform(15,60), RNG.uniform(2,128), RNG.uniform(10,1800), RNG.uniform(1e6,1e8)
        out[i] = _to_features(cpu, mem, rss, g, cd, thr, age, io)
    return out


@dataclass
class Layer:
    w: np.ndarray
    b: np.ndarray


def init_layer(i, o):
    return Layer(RNG.standard_normal((i, o)).astype(np.float32) * math.sqrt(2.0/i),
                 np.zeros(o, dtype=np.float32))


def init_model():
    return [init_layer(LAYOUT[i], LAYOUT[i+1]) for i in range(len(LAYOUT)-1)]


def forward(x, layers):
    acts = [x]; a = x
    for li, L in enumerate(layers):
        z = a @ L.w + L.b
        a = np.maximum(z, 0.0) if li < len(layers)-1 else np.tanh(z)
        acts.append(a)
    return acts


def reconstruct(x, layers):
    return forward(x, layers)[-1]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            self.m[i] = self.b1*self.m[i] + (1-self.b1)*g
            self.v[i] = self.b2*self.v[i] + (1-self.b2)*(g*g)
            mhat = self.m[i] / (1-self.b1**self.t)
            vhat = self.v[i] / (1-self.b2**self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def train(epochs=400, batch=512, lr=2e-3):
    Xn = gen_normal(40000)
    mean, std = Xn.mean(axis=0), Xn.std(axis=0) + 1e-6
    Xn = (Xn - mean) / std
    Xa = (gen_anomaly(8000) - mean) / std
    layers = init_model()
    params = []
    for L in layers:
        params += [L.w, L.b]
    opt = Adam(params, lr=lr)
    n = Xn.shape[0]
    for ep in range(epochs):
        perm = RNG.permutation(n); Xs = Xn[perm]
        tot, nb = 0.0, 0
        for i in range(0, n, batch):
            xb = Xs[i:i+batch]
            acts = forward(xb, layers); recon = acts[-1]
            err = recon - xb
            tot += float(np.mean(err*err)); nb += 1
            grad = (2.0/xb.shape[0]) * err * (1.0 - recon*recon)
            grads = [None]*len(params)
            for li in reversed(range(len(layers))):
                a_prev = acts[li]
                grads[li*2] = a_prev.T @ grad
                grads[li*2+1] = grad.sum(axis=0)
                if li > 0:
                    grad = (grad @ layers[li].w.T) * (a_prev > 0)
            opt.step(grads)
        if (ep+1) % 50 == 0:
            en = np.mean((reconstruct(Xn, layers)-Xn)**2, axis=1)
            ea = np.mean((reconstruct(Xa, layers)-Xa)**2, axis=1)
            print(f"ep {ep+1:4d} loss={tot/nb:.6f} err_n={en.mean():.4f} err_a={ea.mean():.4f}", file=sys.stderr)
    return layers, mean, std, Xn, Xa


def pick_threshold(layers, Xn, Xa):
    en = np.mean((reconstruct(Xn, layers)-Xn)**2, axis=1)
    ea = np.mean((reconstruct(Xa, layers)-Xa)**2, axis=1)
    best_t, best_f1 = float(en.mean()), -1.0
    for t in np.linspace(float(en.mean()), float(np.percentile(ea, 25)), 200):
        tp, fn, fp = float(np.sum(ea>t)), float(np.sum(ea<=t)), float(np.sum(en>t))
        prec, rec = tp/(tp+fp+1e-9), tp/(tp+fn+1e-9)
        f1 = 2*prec*rec/(prec+rec+1e-9)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    floor = float(en.mean() + 6.0*en.std())
    return max(best_t, floor), {
        "err_normal_mean": float(en.mean()), "err_normal_p99": float(np.percentile(en, 99)),
        "err_anomaly_mean": float(ea.mean()), "err_anomaly_p10": float(np.percentile(ea, 10)),
        "f1_at_threshold": best_f1, "threshold": max(best_t, floor)}


def export(layers, mean, std, threshold, metrics, path):
    spec = {"layout": LAYOUT, "activation": "relu", "output_activation": "tanh",
            "feature_names": FEATURE_NAMES, "mean": mean.tolist(), "std": std.tolist(),
            "threshold": float(threshold), "metrics": metrics,
            "layers": [{"w": L.w.tolist(), "b": L.b.tolist()} for L in layers]}
    with open(path, "w") as f:
        json.dump(spec, f)
    print(f"[train] wrote {path}  size={os.path.getsize(path)}", file=sys.stderr)


def export_parity(layers, mean, std, path):
    X = np.vstack([gen_normal(500), gen_anomaly(200)])[:60]
    Xn = (X - mean) / std
    err = np.mean((reconstruct(Xn, layers)-Xn)**2, axis=1)
    with open(path, "w") as f:
        json.dump({"feature_names": FEATURE_NAMES, "mean": mean.tolist(),
                   "std": std.tolist(),
                   "cases": [{"input": x.tolist(), "recon_err": float(e)}
                             for x, e in zip(Xn, err)]}, f)
    print(f"[train] wrote {path}  cases=60", file=sys.stderr)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "weights.json"
    layers, mean, std, Xn, Xa = train()
    threshold, metrics = pick_threshold(layers, Xn, Xa)
    print("[train] metrics:", json.dumps(metrics, indent=2), file=sys.stderr)
    export(layers, mean, std, threshold, metrics, out)
    export_parity(layers, mean, std, os.path.join(os.path.dirname(out) or ".", "parity.json"))


if __name__ == "__main__":
    main()
