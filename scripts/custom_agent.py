# Copyright (c) 2019-2020, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import copy

import numpy as np
from dd_dqn_agent import DoubleDuelingDQN_Agent as BackupAgent
from grid2op.Agent import BaseAgent
from grid2op.dtypes import dt_float


class InferenceAgent(BaseAgent):
    def __init__(self, observation_space, action_space, init_grid_path, init_obs, power_flow_limits):
        """Initialize a new agent."""

        BaseAgent.__init__(self, action_space=action_space)
        self.obs_space = observation_space
        self.backup_agent = BackupAgent(observation_space, action_space, init_grid_path, init_obs, power_flow_limits, name = "DDDQN_infer")
        self.agent_count = 0

        print("This is RL agent: HybridGuidedAgent")

    def load(self, path):
        self.backup_agent.Qmain.load_network(path)

    def check_cooldown_legal(self, observation, action):
        lines_impacted, subs_impacted = action.get_topological_impact()
        line_need_cooldown = lines_impacted & observation.time_before_cooldown_line
        sub_need_cooldown = subs_impacted & observation.time_before_cooldown_sub

        if np.any(line_need_cooldown):
            return False

        if np.any(sub_need_cooldown):
            return False

        return True

    def choose_best_action_by_simul(self, observation, tested_action):
        # choose the best legal action based on simulated reward
        best_action = None
        highest_reward = None

        if len(tested_action) > 1:
            resulting_rewards = np.full(shape=len(tested_action), fill_value=np.nan, dtype=dt_float)

            for i, action in enumerate(tested_action):
                if self.check_cooldown_legal(observation, action) == False:
                    continue

                _simul_obs, simul_reward, _simul_has_error, _simul_info = observation.simulate(action)
                resulting_rewards[i] = simul_reward

            try:
                # there is a possibility that all of them are illegal actions; in that case, take do-nothing
                reward_idx = int(np.nanargmax(resulting_rewards)) # rewards.index(max(rewards))
                highest_reward = np.max(resulting_rewards)
                best_action = tested_action[reward_idx]

            except ValueError:
                print("Implementing do-nothing since all actions are illegal")
                best_action = self.action_space({})
                _simul_obs, highest_reward, _simul_has_error, _simul_info = observation.simulate(best_action)

        # only one action to be done
        elif len(tested_action) == 1:
            best_action = tested_action[0]
            _simul_obs, highest_reward, _simul_has_error, _simul_info = observation.simulate(best_action)

        return best_action, highest_reward

    def compare_with_model(self, action, reward):
        if reward > 0:
            return action

        chosen_action, _chosen_reward, _action_index = self.backup_agent.get_action_by_model()
        self.agent_count += 1

        return chosen_action

    def act(self, observation, reward, done):
        activate_agent_rho  = 0.95

        state = self.backup_agent.convert_obs(observation)
        self.backup_agent._save_current_frame(state)
        self.backup_agent.obs = observation
        self.obs = observation

        line_stat_s = copy.deepcopy(observation.line_status)
        cooldown = copy.deepcopy(observation.time_before_cooldown_line)

        # other cases
        rho = copy.deepcopy(observation.rho)
        max_value = np.max(rho)

        if max_value < activate_agent_rho:
            # action selection based on heuristics
            can_be_reco = ~line_stat_s & (cooldown == 0)
            action_reco = self.reco_line(observation, can_be_reco) # if reconnection is possible, just do it

            if action_reco is not None: # reconnect line
                return action_reco

            else: # do nothing
                return self.action_space({})

        elif max_value >= activate_agent_rho:
            action_topo, reward_topo = None, -10000 # give any negative number
            chosen_action = self.compare_with_model(action_topo, reward_topo) # the random aspect comes in here

            return chosen_action

    def reco_line(self, observation, can_be_reco):
        if np.any(can_be_reco):
            reco_actions = [self.action_space({"set_line_status": [(id_, +1)]}) for id_ in np.where(can_be_reco)[0]]
            chosen_action, _reward = self.choose_best_action_by_simul(observation, reco_actions)

            return chosen_action

        return None
