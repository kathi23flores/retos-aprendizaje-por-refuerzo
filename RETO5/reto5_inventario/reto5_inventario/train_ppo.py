"""
train_ppo.py
============
Reto 5 - Entrena un agente PPO (Stable-Baselines3) en InventoryEnv y compara su
beneficio económico neto contra una política clásica de punto de reorden (s, S).

Uso (desde la terminal integrada de VS Code):
    python train_ppo.py                       # entrenamiento completo (~400k pasos)
    python train_ppo.py --timesteps 50000     # prueba rápida
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")  # guarda PNG sin abrir ventanas (funciona en cualquier entorno)
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from inventory_env import InventoryEnv

OUT_DIR = "resultados"


# ============================================================ políticas de referencia
class SSPolicy:
    """Política (s, S): si la posición de inventario <= s, pedir hasta S (tope max_order)."""

    def __init__(self, s: int, S: int):
        self.s, self.S = s, S

    def __call__(self, obs, env: InventoryEnv) -> int:
        ip = env.inventory_position()
        if ip <= self.s:
            return int(min(max(self.S - ip, 0), env.max_order))
        return 0

    def __repr__(self):
        return f"(s={self.s}, S={self.S})"


class PPOPolicy:
    def __init__(self, model: PPO):
        self.model = model

    def __call__(self, obs, env):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


def random_policy(obs, env):
    return int(env.action_space.sample())


def no_order_policy(obs, env):
    return 0


# ============================================================ evaluación
def run_policy(env: InventoryEnv, policy, n_episodes: int, seed0: int):
    """Ejecuta `n_episodes` con semillas seed0..seed0+n-1 (misma demanda para todas las políticas)."""
    profits, service = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        done, demand_tot, lost_tot = False, 0, 0
        while not done:
            obs, _, term, trunc, info = env.step(policy(obs, env))
            demand_tot += info["demand"]
            lost_tot += info["lost"]
            done = term or trunc
        profits.append(env.episode_profit)
        service.append(1.0 - lost_tot / max(demand_tot, 1))
    return np.array(profits), np.array(service)


def trajectory(env: InventoryEnv, policy, seed: int):
    obs, _ = env.reset(seed=seed)
    inv, orders, done = [], [], False
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs, env))
        inv.append(info["inventory"])
        orders.append(info["order"])
        done = term or trunc
    return np.array(inv), np.array(orders)


def optimize_ss(env: InventoryEnv, n_episodes: int = 20, seed0: int = 10_000):
    """Búsqueda en malla de (s, S) para que la heurística sea una línea base fuerte y justa."""
    best, best_profit = None, -np.inf
    for s in range(0, 41, 2):
        for S in range(s + 2, env.capacity + 11, 2):
            profits, _ = run_policy(env, SSPolicy(s, S), n_episodes, seed0)
            if profits.mean() > best_profit:
                best, best_profit = SSPolicy(s, S), profits.mean()
    return best, best_profit


# ============================================================ callback de aprendizaje
class ProfitCallback(BaseCallback):
    """Registra el beneficio real (sin escalar) de cada episodio de entrenamiento."""

    def __init__(self):
        super().__init__()
        self.episode_profits: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode_profit" in info:
                self.episode_profits.append(info["episode_profit"])
        return True


# ============================================================ gráficos
def moving_avg(x, w):
    w = min(w, len(x))
    return np.convolve(x, np.ones(w) / w, mode="valid")


def make_plots(cb, horizon, results, ss_policy, ppo_policy, env):
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) Curva de aprendizaje
    plt.figure(figsize=(8, 4.5))
    ep = np.array(cb.episode_profits)
    plt.plot(ep, alpha=0.2, label="Beneficio por episodio")
    ma = moving_avg(ep, 100)
    plt.plot(np.arange(len(ma)) + min(100, len(ep)) - 1, ma, label="Media móvil (100)")
    plt.axhline(results["(s,S) optimizada"][0].mean(), color="r", ls="--", label="Política (s,S)")
    plt.xlabel("Episodio de entrenamiento")
    plt.ylabel("Beneficio neto por episodio")
    plt.title("Curva de aprendizaje de PPO")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/curva_aprendizaje.png", dpi=150); plt.close()

    # 2) Comparación de beneficio medio con IC 95 %
    names = list(results.keys())
    means = [results[n][0].mean() for n in names]
    cis = [1.96 * results[n][0].std(ddof=1) / np.sqrt(len(results[n][0])) for n in names]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(names, means, yerr=cis, capsize=5,
                   color=["#4c72b0", "#dd8452", "#8c8c8c", "#c44e52"][: len(names)])
    for b, m in zip(bars, means):
        plt.text(b.get_x() + b.get_width() / 2, m, f"{m:.0f}", ha="center",
                 va="bottom" if m >= 0 else "top")
    plt.ylabel("Beneficio neto medio por episodio (90 días)")
    plt.title("Comparación de políticas (IC 95 %)")
    plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/comparacion_beneficio.png", dpi=150); plt.close()

    # 3) Distribución de beneficios PPO vs (s,S)
    plt.figure(figsize=(8, 4.5))
    plt.hist(results["PPO"][0], bins=25, alpha=0.6, label="PPO")
    plt.hist(results["(s,S) optimizada"][0], bins=25, alpha=0.6, label="(s,S)")
    plt.xlabel("Beneficio neto por episodio"); plt.ylabel("Frecuencia")
    plt.title("Distribución del beneficio"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/distribucion_beneficio.png", dpi=150); plt.close()

    # 4) Trayectoria de inventario/pedidos (misma demanda)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for name, pol, c in [("PPO", ppo_policy, "#4c72b0"), (f"(s,S) {ss_policy}", ss_policy, "#dd8452")]:
        inv, orders = trajectory(env, pol, seed=777)
        axes[0].plot(inv, label=name, color=c)
        axes[1].step(range(len(orders)), orders, where="mid", label=name, color=c, alpha=0.8)
    axes[0].set_ylabel("Inventario final del día"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_ylabel("Pedido (unidades)"); axes[1].set_xlabel("Día"); axes[1].grid(alpha=0.3)
    fig.suptitle("Comportamiento sobre una misma secuencia de demanda")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/trayectoria.png", dpi=150); plt.close(fig)


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-episodes", type=int, default=200)
    ap.add_argument("--n-envs", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- 1) Validar el entorno con check_env
    print("== 1) Validando entorno con check_env ==")
    check_env(InventoryEnv(), skip_render_check=True)
    print("   Entorno válido ✔\n")

    # ---- 2) Entrenar PPO
    print(f"== 2) Entrenando PPO ({args.timesteps:,} pasos) ==")
    vec_env = make_vec_env(InventoryEnv, n_envs=args.n_envs, seed=args.seed)
    model = PPO(
        "MlpPolicy", vec_env,
        learning_rate=3e-4, n_steps=180, batch_size=360, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=[64, 64]),
        seed=args.seed, device="cpu", verbose=1,
    )
    cb = ProfitCallback()
    model.learn(total_timesteps=args.timesteps, callback=cb)
    model.save(f"{OUT_DIR}/ppo_inventario")
    print("   Modelo guardado en resultados/ppo_inventario.zip\n")

    # ---- 3) Política heurística (s, S) optimizada
    print("== 3) Optimizando la política (s, S) por búsqueda en malla ==")
    env = InventoryEnv()
    ss_policy, ss_train_profit = optimize_ss(env)
    print(f"   Mejor (s, S) = {ss_policy}  | beneficio en validación = {ss_train_profit:.1f}\n")

    # ---- 4) Evaluación en semillas NUEVAS (misma demanda para todas las políticas)
    print(f"== 4) Evaluando en {args.eval_episodes} episodios nuevos ==")
    ppo_policy = PPOPolicy(model)
    seed0 = 50_000
    results = {
        "PPO": run_policy(env, ppo_policy, args.eval_episodes, seed0),
        "(s,S) optimizada": run_policy(env, ss_policy, args.eval_episodes, seed0),
        "Aleatoria": run_policy(env, random_policy, args.eval_episodes, seed0),
        "No pedir": run_policy(env, no_order_policy, args.eval_episodes, seed0),
    }

    lines = ["RESULTADOS - Reto 5: Gestión dinámica de inventario (PPO vs (s,S))",
             f"Episodios de evaluación: {args.eval_episodes} | horizonte: {env.horizon} días",
             f"Política (s,S) óptima encontrada: {ss_policy}", "",
             f"{'Política':<18}{'Beneficio medio':>16}{'Desv.':>10}{'Nivel servicio':>16}"]
    for name, (p, sv) in results.items():
        lines.append(f"{name:<18}{p.mean():>16.2f}{p.std(ddof=1):>10.2f}{sv.mean()*100:>15.1f}%")

    diff = results["PPO"][0] - results["(s,S) optimizada"][0]   # comparación pareada
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    lines += ["", f"Diferencia pareada PPO - (s,S): {diff.mean():+.2f}  (IC 95 %: "
                  f"[{diff.mean()-half:+.2f}, {diff.mean()+half:+.2f}])"]
    if diff.mean() - half > 0:
        lines.append("Conclusión: PPO supera significativamente a la política (s,S).")
    elif diff.mean() + half < 0:
        lines.append("Conclusión: la política (s,S) supera significativamente a PPO "
                     "(pruebe más pasos con --timesteps).")
    else:
        lines.append("Conclusión: no hay diferencia estadísticamente significativa "
                     "entre PPO y la política (s,S).")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{OUT_DIR}/resumen.txt", "w", encoding="utf-8") as f:
        f.write(summary)
    with open(f"{OUT_DIR}/resultados_por_episodio.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episodio"] + [f"beneficio_{n}" for n in results])
        for i in range(args.eval_episodes):
            w.writerow([i] + [round(results[n][0][i], 2) for n in results])

    # ---- 5) Gráficos
    make_plots(cb, env.horizon, results, ss_policy, ppo_policy, env)
    print(f"\nGráficos y tablas guardados en la carpeta '{OUT_DIR}/'.")


if __name__ == "__main__":
    main()
