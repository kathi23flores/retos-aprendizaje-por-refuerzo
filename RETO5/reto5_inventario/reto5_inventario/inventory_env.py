"""
inventory_env.py
================
Entorno personalizado de Gymnasium para la Gestión Dinámica de Inventario
(Reto 5 - Guía de Aprendizaje por Refuerzo, UNAP).

Modelado como MDP
-----------------
* Horizonte      : `horizon` días (episodio finito, termina por truncamiento).
* Estado s_t     : [inventario_en_mano, pedidos_en_tránsito (lead_time valores), día/horizonte]
                   (todo normalizado a [0, 1]).
* Acción a_t     : cantidad a pedir hoy, a ∈ {0, 1, ..., max_order}  (Discrete).
* Dinámica       : 1) llega el pedido realizado hace `lead_time` días,
                   2) se registra el nuevo pedido (llegará en `lead_time` días),
                   3) ocurre la demanda D_t ~ Poisson(demand_mean),
                   4) se vende min(inventario, D_t); el resto es demanda perdida.
* Recompensa     : beneficio neto diario (escalado por `reward_scale` para PPO):
        r_t = precio*ventas - costo_unit*pedido - costo_fijo*[pedido>0]
              - costo_almacén*inventario_final - penalización*demanda_perdida
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class InventoryEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        capacity: int = 60,            # capacidad máxima del almacén (unidades)
        max_order: int = 20,           # máximo pedido por día
        lead_time: int = 2,            # días de entrega del proveedor (>= 1)
        horizon: int = 90,             # días por episodio
        demand_mean: float = 8.0,      # λ de la demanda Poisson diaria
        price: float = 5.0,            # precio de venta por unidad
        unit_cost: float = 2.0,        # costo de compra por unidad
        fixed_order_cost: float = 10.0,  # costo fijo por pedido (si q > 0)
        holding_cost: float = 0.2,     # costo de almacenamiento por unidad/día
        shortage_penalty: float = 1.0,  # penalización por unidad de demanda perdida
        initial_inventory: int = 20,
        reward_scale: float = 0.01,    # solo para estabilizar el entrenamiento
        render_mode: str | None = None,
    ):
        super().__init__()
        assert lead_time >= 1, "lead_time debe ser >= 1"
        self.capacity = capacity
        self.max_order = max_order
        self.lead_time = lead_time
        self.horizon = horizon
        self.demand_mean = demand_mean
        self.price = price
        self.unit_cost = unit_cost
        self.fixed_order_cost = fixed_order_cost
        self.holding_cost = holding_cost
        self.shortage_penalty = shortage_penalty
        self.initial_inventory = initial_inventory
        self.reward_scale = reward_scale
        self.render_mode = render_mode

        # Acción: cantidad a pedir (0..max_order)
        self.action_space = spaces.Discrete(max_order + 1)
        # Observación: [inventario, pipeline_1..pipeline_L, día] normalizados
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(lead_time + 2,), dtype=np.float32
        )

        self.inventory = 0
        self.pipeline: list[int] = []
        self.t = 0
        self.episode_profit = 0.0

    # ------------------------------------------------------------------ utilidades
    def _get_obs(self) -> np.ndarray:
        obs = [self.inventory / self.capacity]
        obs += [q / self.max_order for q in self.pipeline]
        obs.append(self.t / self.horizon)
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    def inventory_position(self) -> int:
        """Posición de inventario = en mano + en tránsito (usada por la política (s, S))."""
        return int(self.inventory + sum(self.pipeline))

    # ------------------------------------------------------------------ API Gymnasium
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.inventory = int(self.initial_inventory)
        self.pipeline = [0] * self.lead_time
        self.t = 0
        self.episode_profit = 0.0
        return self._get_obs(), {}

    def step(self, action):
        q = int(action)
        if not self.action_space.contains(q):
            raise ValueError(f"Acción inválida: {action}")

        # 1) llega el pedido más antiguo (lo que exceda la capacidad se pierde)
        arrived = self.pipeline.pop(0)
        self.inventory = min(self.inventory + arrived, self.capacity)
        # 2) se registra el pedido de hoy
        self.pipeline.append(q)
        # 3) demanda estocástica Poisson
        demand = int(self.np_random.poisson(self.demand_mean))
        sales = min(self.inventory, demand)
        lost = demand - sales
        self.inventory -= sales

        # 4) beneficio neto del día
        profit = (
            self.price * sales
            - self.unit_cost * q
            - self.fixed_order_cost * (1 if q > 0 else 0)
            - self.holding_cost * self.inventory
            - self.shortage_penalty * lost
        )
        self.episode_profit += profit
        self.t += 1

        terminated = False
        truncated = self.t >= self.horizon
        info = {
            "demand": demand,
            "sales": sales,
            "lost": lost,
            "order": q,
            "inventory": self.inventory,
            "profit": profit,
        }
        if truncated:
            info["episode_profit"] = self.episode_profit
        return self._get_obs(), float(profit * self.reward_scale), terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            print(
                f"Día {self.t:3d} | inventario={self.inventory:3d} "
                f"| en tránsito={self.pipeline} | beneficio acumulado={self.episode_profit:8.2f}"
            )


if __name__ == "__main__":
    # Validación de integridad del entorno (requisito 2 del reto)
    from gymnasium.utils.env_checker import check_env

    env = InventoryEnv()
    check_env(env, skip_render_check=True)
    print("check_env: el entorno InventoryEnv es válido ✔")
