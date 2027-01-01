# Copyright (c) 2019-2020, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import numpy as np
from grid2op.dtypes import dt_float
from grid2op.Reward.baseReward import BaseReward

RHO = 0.95


# rl agent reward
class CombinedReward(BaseReward):
    def __init__(self, gen_redis_cost=0.00, line_switch_cost=0.00, logger=None):
        BaseReward.__init__(self, logger=logger)
        self.reward_min = dt_float(-1.00)
        self.reward_max = dt_float(+1.00)
        self.gen_redis_cost = dt_float(gen_redis_cost)
        self.line_switch_cost = dt_float(line_switch_cost)

        print(f"This is RL reward: μ_line = {self.line_switch_cost}, μ_gen = {self.gen_redis_cost}")

    def initialize(self, env):
        pass

    def _get_marginal_cost(self, env):
        gen_activeprod_t = env._gen_activeprod_t
        p_t = np.max(env.gen_cost_per_MW[gen_activeprod_t > 0.00]).astype(dt_float)

        # price is per MWh so be sure to convert the MW (of losses and generation) to MWh before multiplying by the cost
        return p_t

    def _get_redisp_cost(self, env, p_t):
        actual_dispatch = env._actual_dispatch
        cost_redispatch = (np.abs(actual_dispatch).sum() * p_t * env.delta_time_seconds / 3600.00)

        return cost_redispatch

    def _get_lines_capacity_usage(self, env):
        current_flows = np.abs(env.backend.get_line_flow(), dtype=dt_float)
        thermal_limits = np.abs(env.get_thermal_limit(), dtype=dt_float)
        thermal_limits += 1e-1 # for numerical stability

        relative_flow = np.divide(current_flows, thermal_limits, dtype=dt_float)
        lines_capacity_usage_score = dt_float(1.00) - relative_flow ** 2

        return lines_capacity_usage_score

    def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
        if not is_done and not has_error:
            line_cap = self._get_lines_capacity_usage(env)
            reward = np.sum(line_cap) # the same as MarginReward until here

            state_obs = env.current_obs
            action_dict = action.as_dict()

            if action_dict: # non-empty
                if "redispatch" in action_dict: # generator redispatch action taken
                    # compute the marginal cost
                    p_t = self._get_marginal_cost(env)
                    # redispatch amount
                    cost_redispatch = self._get_redisp_cost(env, p_t)
                    # operational cost
                    cost_operational = dt_float(self.gen_redis_cost * cost_redispatch)

                elif action_dict["set_line_status"]["nb_connected"]: # line reconnection action taken
                    # penalize this action only if rho above RHO
                    if np.max(state_obs.rho) > RHO:
                        cost_operational = dt_float(self.line_switch_cost * 1)

                    else:
                        cost_operational = 0

                elif action_dict["set_line_status"]["nb_disconnected"]: # line removal action taken
                    # operational cost
                    cost_operational = dt_float(self.line_switch_cost * 1)

            else: # do nothing action
                cost_operational = 0

            # penalize line switching or generator redispatch
            reward -= cost_operational

            # penalty on soft overflow
            reward = reward - 5 * sum(
                ((state_obs.rho - 0.99) * (state_obs.timestep_overflow - 1))
                [state_obs.timestep_overflow >= 2]
            )

            ## penalty on hard overflow
            hard_overflow = np.where(state_obs.rho > 2)[0]

            if len(hard_overflow) > 0:
                reward = reward - dt_float(len(hard_overflow) * 5)

            # penalty on cascade failure
            cooldown_line = state_obs.time_before_cooldown_line
            cascade_failure_list = np.where(cooldown_line == 12)[0]

            if len(cascade_failure_list) > 0:
                reward = reward - dt_float(len(cascade_failure_list) * 5)

            reward = max(reward, -10.00)

        elif is_done and has_error: # episode not completed
            reward = -60.00

        else: # illegal action
            reward = -10.00

        reward = np.interp(reward, [dt_float(-60.00), 59.00], [self.reward_min, self.reward_max])

        return reward


# safety margin reward
class MarginReward(BaseReward):
    def __init__(self, logger=None):
        BaseReward.__init__(self, logger=logger)

    def initialize(self, env):
        pass

    @staticmethod
    def _get_lines_capacity_usage(env):
        current_flows = np.abs(env.backend.get_line_flow(), dtype=dt_float)
        thermal_limits = np.abs(env.get_thermal_limit(), dtype=dt_float)

        relative_flow = np.divide(current_flows, thermal_limits, dtype=dt_float)
        lines_capacity_usage_score = dt_float(1.00) - relative_flow ** 2

        return lines_capacity_usage_score

    def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
        line_cap = self._get_lines_capacity_usage(env)
        reward = np.sum(line_cap)

        return reward


# switching and redispatch action cost
class ActionCost(BaseReward):
    def __init__(self, logger=None):
        BaseReward.__init__(self, logger=logger)

    def initialize(self, env):
        return super().initialize(env)

    def _get_marginal_cost(self, env):
        gen_activeprod_t = env._gen_activeprod_t
        p_t = np.max(env.gen_cost_per_MW[gen_activeprod_t > 0.00] ).astype(dt_float)

        # price is per MWh so be sure to convert the MW (of losses and generation) to MWh before multiplying by the cost
        return p_t

    def _get_redisp_cost(self, env, p_t):
        actual_dispatch = env._actual_dispatch
        cost_redispatch = (np.abs(actual_dispatch).sum() * p_t * env.delta_time_seconds / 3600.00)

        return cost_redispatch

    def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
        action_dict = action.as_dict()
        cost_redispatch = 0

        if action_dict and "redispatch" in action_dict: # generator redispatch action taken
            # compute the marginal cost
            p_t = self._get_marginal_cost(env)
            # redispatch amount
            cost_redispatch = self._get_redisp_cost(env, p_t)
            # operational cost
            cost_redispatch = dt_float(cost_redispatch)

        return cost_redispatch
