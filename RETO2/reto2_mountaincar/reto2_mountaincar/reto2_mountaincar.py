"""
Reto 2 (Nivel Intermedio) - Reward Shaping y resolución de MountainCar-v0
Aprendizaje por Refuerzo - UNA Puno, E.P. de Ingeniería de Sistemas

Qué hace este script
--------------------
1. Q-Learning tabular con discretización de estados (bins sobre posición y velocidad).
2. Reward shaping basado en POTENCIAL (Ng, Harada & Russell, 1999):
       F(s, s') = gamma * Phi(s') - Phi(s)
   con Phi(s) = energía mecánica normalizada (cinética + potencial).
   Al ser potencial-based, la política óptima del MDP original NO cambia.
3. Entrena dos agentes con la misma semilla/hiperparámetros:
       - Agente SIN shaping (baseline, recompensa original dispersa)
       - Agente CON shaping (energía mecánica)
4. Evalúa de forma greedy (epsilon = 0) con la recompensa ORIGINAL (sin moldear),
   sobre 100 episodios consecutivos. Criterio de éxito: promedio > -130.
5. Genera gráficas y un resumen en la carpeta ./resultados

Uso
---
    pip install gymnasium numpy matplotlib
    python reto2_mountaincar.py                # entrenamiento completo
    python reto2_mountaincar.py --render       # al final, muestra la política en ventana
    python reto2_mountaincar.py --episodios 10000 --seed 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")  # funciona también sin pantalla; se guardan PNG
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------------
# Constantes físicas de MountainCar-v0 (según el código fuente de Gymnasium)
# ----------------------------------------------------------------------------
MIN_POS, MAX_POS = -1.2, 0.6
MAX_VEL = 0.07
GOAL_POS = 0.5
GRAVITY = 0.0025


# ----------------------------------------------------------------------------
# Discretización del espacio de estados
# ----------------------------------------------------------------------------
class Discretizer:
    """Convierte (posición, velocidad) continuos en un índice discreto."""

    def __init__(self, n_pos: int = 32, n_vel: int = 32):
        self.n_pos, self.n_vel = n_pos, n_vel
        self.pos_edges = np.linspace(MIN_POS, MAX_POS, n_pos + 1)[1:-1]
        self.vel_edges = np.linspace(-MAX_VEL, MAX_VEL, n_vel + 1)[1:-1]
        self.n_states = n_pos * n_vel

    def __call__(self, obs: np.ndarray) -> int:
        p = int(np.digitize(obs[0], self.pos_edges))
        v = int(np.digitize(obs[1], self.vel_edges))
        return p * self.n_vel + v


# ----------------------------------------------------------------------------
# Función potencial: energía mecánica
# ----------------------------------------------------------------------------
def altura(pos: float) -> float:
    """Altura del terreno (el entorno usa cos(3x)*... en la fuerza; la forma es sin(3x))."""
    return np.sin(3.0 * pos) * 0.45 + 0.55


# Energía mecánica específica: E = 1/2 v^2 + g * h(x)
def energia(pos: float, vel: float) -> float:
    return 0.5 * vel**2 + GRAVITY * altura(pos)


# Normalizamos Phi al rango aproximado [0, 1] con la energía en la meta a máxima velocidad
_E_MIN = energia(-np.pi / 6, 0.0)  # fondo del valle (reposo)
_E_MAX = energia(GOAL_POS, MAX_VEL)  # meta con velocidad máxima


def potencial(obs: np.ndarray, escala: float) -> float:
    e = (energia(obs[0], obs[1]) - _E_MIN) / (_E_MAX - _E_MIN)
    return escala * e


# ----------------------------------------------------------------------------
# Agente Q-Learning
# ----------------------------------------------------------------------------
class QLearningAgent:
    def __init__(self, n_states: int, n_actions: int, alpha: float, gamma: float):
        self.Q = np.zeros((n_states, n_actions))
        self.alpha, self.gamma = alpha, gamma
        self.n_actions = n_actions

    def act(self, s: int, epsilon: float, rng: np.random.Generator) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        q = self.Q[s]
        # desempate aleatorio entre acciones con el mismo valor
        return int(rng.choice(np.flatnonzero(q == q.max())))

    def greedy(self, s: int) -> int:
        return int(np.argmax(self.Q[s]))

    def update(self, s, a, r, s2, terminated: bool):
        # Solo se corta el bootstrap si el episodio TERMINÓ (meta alcanzada);
        # si fue truncado por límite de 200 pasos, se sigue haciendo bootstrap.
        target = r if terminated else r + self.gamma * self.Q[s2].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


# ----------------------------------------------------------------------------
# Evaluación greedy con la recompensa ORIGINAL (sin moldear)
# ----------------------------------------------------------------------------
def evaluar(agent: QLearningAgent, disc: Discretizer, n_eps: int, seed: int) -> np.ndarray:
    env = gym.make("MountainCar-v0")
    rets = []
    for i in range(n_eps):
        obs, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            a = agent.greedy(disc(obs))
            obs, r, term, trunc, _ = env.step(a)
            total += r  # recompensa original (-1 por paso)
            done = term or trunc
        rets.append(total)
    env.close()
    return np.array(rets)


# ----------------------------------------------------------------------------
# Entrenamiento
# ----------------------------------------------------------------------------
def entrenar(
    usar_shaping: bool,
    episodios: int,
    seed: int,
    n_bins: int = 32,
    alpha: float = 0.15,
    gamma: float = 0.99,
    alpha_min: float = 0.02,
    eps_ini: float = 1.0,
    eps_min: float = 0.0,
    escala_shaping: float = 200.0,
    eval_cada: int = 250,
    verbose: bool = True,
):
    rng = np.random.default_rng(seed)
    env = gym.make("MountainCar-v0")
    disc = Discretizer(n_bins, n_bins)
    agent = QLearningAgent(disc.n_states, env.action_space.n, alpha, gamma)

    # epsilon decae linealmente durante el 70 % de los episodios
    decay_eps = int(0.7 * episodios)

    train_orig, train_shaped = [], []
    mejor_Q, mejor_media = agent.Q.copy(), -np.inf
    hist_eval = []  # (episodio, media_eval_original)
    nombre = "CON shaping" if usar_shaping else "SIN shaping"
    t0 = time.time()

    for ep in range(episodios):
        epsilon = max(eps_min, eps_ini - (eps_ini - eps_min) * ep / decay_eps)
        # α decae linealmente (alpha -> alpha_min) para estabilizar la convergencia tabular
        agent.alpha = max(alpha_min, alpha - (alpha - alpha_min) * ep / episodios)
        obs, _ = env.reset(seed=int(rng.integers(1 << 31)))
        s = disc(obs)
        done, ret_orig, ret_shaped = False, 0.0, 0.0

        while not done:
            a = agent.act(s, epsilon, rng)
            obs2, r, term, trunc, _ = env.step(a)
            s2 = disc(obs2)

            r_train = r
            if usar_shaping:
                # F = gamma*Phi(s') - Phi(s); Phi(terminal) = 0 conserva la invarianza de política
                phi_s = potencial(obs, escala_shaping)
                phi_s2 = 0.0 if term else potencial(obs2, escala_shaping)
                r_train = r + gamma * phi_s2 - phi_s

            agent.update(s, a, r_train, s2, term)
            s, obs = s2, obs2
            ret_orig += r
            ret_shaped += r_train
            done = term or trunc

        train_orig.append(ret_orig)
        train_shaped.append(ret_shaped)

        # Evaluación periódica (greedy, recompensa original) y checkpoint del mejor Q
        if (ep + 1) % eval_cada == 0:
            media = evaluar(agent, disc, 100, seed=10_000).mean()
            hist_eval.append((ep + 1, media))
            if media > mejor_media:
                mejor_media, mejor_Q = media, agent.Q.copy()
            if verbose:
                print(
                    f"[{nombre}] ep {ep + 1:5d} | eps={epsilon:.2f} | "
                    f"train(50)={np.mean(train_orig[-50:]):7.1f} | "
                    f"eval greedy(100)={media:7.1f} | mejor={mejor_media:7.1f} | "
                    f"{time.time() - t0:5.0f}s"
                )

    env.close()
    agent.Q = mejor_Q
    return agent, disc, np.array(train_orig), np.array(train_shaped), hist_eval


# ----------------------------------------------------------------------------
# Utilidades de gráfica
# ----------------------------------------------------------------------------
def media_movil(x: np.ndarray, w: int) -> np.ndarray:
    return np.convolve(x, np.ones(w) / w, mode="valid")


def graficar(res: dict, out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    # (1) Recompensa de entrenamiento (original) - media móvil
    for nombre, color in (("sin_shaping", "tab:red"), ("con_shaping", "tab:green")):
        r = res[nombre]["train_orig"]
        w = 100
        axs[0].plot(np.arange(w, len(r) + 1), media_movil(r, w), color=color,
                    label=nombre.replace("_", " "))
    axs[0].axhline(-130, ls="--", c="k", lw=1, label="Umbral -130")
    axs[0].set(title="Recompensa original durante el entrenamiento\n(media móvil 100 ep, con exploración)",
               xlabel="Episodio", ylabel="Recompensa original")
    axs[0].legend(); axs[0].grid(alpha=.3)

    # (2) Evaluación greedy periódica
    for nombre, color in (("sin_shaping", "tab:red"), ("con_shaping", "tab:green")):
        h = np.array(res[nombre]["hist_eval"])
        axs[1].plot(h[:, 0], h[:, 1], "o-", color=color, label=nombre.replace("_", " "))
    axs[1].axhline(-130, ls="--", c="k", lw=1, label="Umbral -130")
    axs[1].set(title="Evaluación greedy (ε=0), 100 episodios\nrecompensa ORIGINAL",
               xlabel="Episodio de entrenamiento", ylabel="Recompensa media")
    axs[1].legend(); axs[1].grid(alpha=.3)

    # (3) Histograma de la evaluación final
    for nombre, color in (("sin_shaping", "tab:red"), ("con_shaping", "tab:green")):
        axs[2].hist(res[nombre]["eval_final"], bins=20, alpha=.6, color=color,
                    label=f"{nombre.replace('_', ' ')} (μ={np.mean(res[nombre]['eval_final']):.1f})")
    axs[2].axvline(-130, ls="--", c="k", lw=1)
    axs[2].set(title="Distribución evaluación final (100 episodios)",
               xlabel="Recompensa original", ylabel="Frecuencia")
    axs[2].legend(); axs[2].grid(alpha=.3)

    fig.suptitle("Reto 2 - MountainCar-v0: Q-Learning con discretización y reward shaping", fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "reto2_curvas.png", dpi=130)
    plt.close(fig)


def graficar_potencial_y_politica(agent: QLearningAgent, disc: Discretizer, escala: float, out: Path):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ps = np.linspace(MIN_POS, MAX_POS, 120)
    vs = np.linspace(-MAX_VEL, MAX_VEL, 120)
    Phi = np.array([[potencial(np.array([p, v]), escala) for p in ps] for v in vs])
    im = axs[0].pcolormesh(ps, vs, Phi, shading="auto", cmap="viridis")
    axs[0].axvline(GOAL_POS, c="r", ls="--", label="Meta")
    axs[0].set(title="Potencial Φ(s) = energía mecánica normalizada", xlabel="Posición", ylabel="Velocidad")
    axs[0].legend(); fig.colorbar(im, ax=axs[0])

    pol = np.array([[agent.greedy(disc(np.array([p, v]))) for p in ps] for v in vs])
    im2 = axs[1].pcolormesh(ps, vs, pol, shading="auto", cmap="coolwarm", vmin=0, vmax=2)
    axs[1].set(title="Política greedy aprendida (0=izq, 1=nada, 2=der)", xlabel="Posición", ylabel="Velocidad")
    fig.colorbar(im2, ax=axs[1], ticks=[0, 1, 2])
    fig.tight_layout()
    fig.savefig(out / "reto2_potencial_politica.png", dpi=130)
    plt.close(fig)


def mostrar_politica(agent: QLearningAgent, disc: Discretizer, n_eps: int = 3):
    """Abre una ventana (pygame) y muestra al agente jugando."""
    env = gym.make("MountainCar-v0", render_mode="human")
    for i in range(n_eps):
        obs, _ = env.reset(seed=500 + i)
        done, total = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(agent.greedy(disc(obs)))
            total += r
            done = term or trunc
        print(f"Episodio visual {i + 1}: recompensa = {total:.0f}")
    env.close()


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Reto 2: MountainCar-v0 con reward shaping")
    ap.add_argument("--episodios", "--episodes", type=int, default=8000, dest="episodios")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bins", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--alpha-min", type=float, default=0.02, dest="alpha_min")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--escala", type=float, default=200.0, help="escala del potencial Φ")
    ap.add_argument("--solo-shaping", action="store_true", help="omitir el baseline sin shaping")
    ap.add_argument("--render", action="store_true", help="mostrar la política final en ventana")
    ap.add_argument("--out", type=str, default="resultados")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    res = {}
    configs = [("con_shaping", True)] + ([] if args.solo_shaping else [("sin_shaping", False)])
    agentes = {}
    for nombre, usar in configs:
        print(f"\n=== Entrenando agente {nombre.replace('_', ' ').upper()} ===")
        agent, disc, tr_o, tr_s, hist = entrenar(
            usar, args.episodios, args.seed, args.bins, args.alpha, args.gamma,
            alpha_min=args.alpha_min, escala_shaping=args.escala,
        )
        # Evaluación final: 100 episodios consecutivos, ε=0, recompensa ORIGINAL
        ev = evaluar(agent, disc, 100, seed=99_999)
        agentes[nombre] = (agent, disc)
        res[nombre] = dict(train_orig=tr_o, train_shaped=tr_s, hist_eval=hist, eval_final=ev)
        print(f"--> Evaluación final {nombre}: media={ev.mean():.2f} | "
              f"mejor={ev.max():.0f} | peor={ev.min():.0f} | éxitos(meta)={(ev > -200).sum()}/100")

    # Si se omitió el baseline, rellenar para las gráficas
    if args.solo_shaping:
        res["sin_shaping"] = dict(train_orig=np.zeros(100), train_shaped=np.zeros(100),
                                  hist_eval=[(0, np.nan)], eval_final=np.zeros(100))

    graficar(res, out)
    a, d = agentes["con_shaping"]
    graficar_potencial_y_politica(a, d, args.escala, out)
    np.save(out / "Q_con_shaping.npy", a.Q)

    media_final = float(res["con_shaping"]["eval_final"].mean())
    ok = media_final > -130
    resumen = {
        "entorno": "MountainCar-v0",
        "episodios_entrenamiento": args.episodios,
        "bins": f"{args.bins}x{args.bins}",
        "alpha": args.alpha, "gamma": args.gamma, "escala_potencial": args.escala,
        "seed": args.seed,
        "media_eval_con_shaping": media_final,
        "media_eval_sin_shaping": (None if args.solo_shaping
                                   else float(res["sin_shaping"]["eval_final"].mean())),
        "criterio": "media de recompensa original > -130 en 100 episodios consecutivos",
        "criterio_cumplido": bool(ok),
    }
    (out / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"CRITERIO DE ÉXITO (> -130 en 100 episodios): "
          f"{'CUMPLIDO ✔' if ok else 'NO cumplido ✘'}  (media = {media_final:.2f})")
    print(f"Resultados guardados en: {out.resolve()}")
    print("=" * 70)

    if args.render:
        mostrar_politica(a, d)


if __name__ == "__main__":
    main()
