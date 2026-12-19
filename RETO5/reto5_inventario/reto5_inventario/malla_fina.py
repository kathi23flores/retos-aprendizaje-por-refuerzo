import numpy as np
from stable_baselines3 import PPO
from inventory_env import InventoryEnv
from train_ppo import SSPolicy, PPOPolicy, run_policy

env = InventoryEnv()
mejor, mejor_media = None, -np.inf
for s in range(10, 36):
    for S in range(s + 1, 61):
        media = run_policy(env, SSPolicy(s, S), 30, 10_000)[0].mean()
        if media > mejor_media:
            mejor, mejor_media = SSPolicy(s, S), media

ss = run_policy(env, mejor, 200, 50_000)[0]
modelo = PPO.load("resultados/ppo_inventario", device="cpu")
ppo = run_policy(env, PPOPolicy(modelo), 200, 50_000)[0]
d = ppo - ss
h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
print(f"Mejor (s,S) en malla fina: {mejor}")
print(f"Beneficio (s,S): {ss.mean():.2f}   Beneficio PPO: {ppo.mean():.2f}")
print(f"Diferencia: {d.mean():+.2f}  IC 95 %: [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}]")
