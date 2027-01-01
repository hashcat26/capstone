# Copyright (c) 2020, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of L2RPN Baselines, L2RPN Baselines a repository to host baselines for l2rpn competitions.

import copy
import json
import math
import os
import sys

import numpy as np
import pandapower as pp
import tensorflow as tf
from action_converter import ActionConverter
from dd_dqn_config import DoubleDuelingDQN_Config as cfg
from dd_dqn_network import DoubleDuelingDQN_Network
from grid2op.Agent import AgentWithConverter
from grid2op.dtypes import dt_float
from numpy import arange, diag, eye, ones, r_
from pandapower.converter.pypower.to_ppc import to_ppc
from pandapower.pf.ppci_variables import _get_pf_variables_from_ppci
from pandapower.pypower.idx_brch import F_BUS, T_BUS
from pandapower.pypower.makeBdc import makeBdc
from prioritized_replay_buffer import PrioritizedReplayBuffer
from scipy.sparse import csr_matrix as sparse

sys.path.append(os.path.dirname(__file__))


class DoubleDuelingDQN_Agent(AgentWithConverter):
    def __init__(self,
                 observation_space,
                 action_space,
                 init_grid_path,
                 init_obs,
                 power_flow_limits,
                 name=__name__,
                 is_training=False):

        # call parent constructor
        AgentWithConverter.__init__(self, action_space, action_space_converter=ActionConverter)
        self.obs_space = observation_space

        # intiliazing the LODF functions
        self.grid = pp.from_json(init_grid_path)
        self.init_obs = init_obs
        self.power_flow_limits = power_flow_limits
        _, _, init_grid_branch, _ = self.get_ptdf_lodf_branch()
        self.branch_idx_to_bus_dict = self.grid_info_and_branch_dict(init_grid_branch, self.init_obs, self.power_flow_limits)
        self.parse_observation_to_grid_time_zero(self.init_obs)                         # to intialize the system

        # loading the hybrid action space
        self.all_actions = []
        loaded_data = np.load(os.path.split(os.path.realpath(__file__))[0] + "/../actions/track1_169_hybrid_actions.npz")
        actions = loaded_data["hybrid_actions"] # each action in this array is a vector action

        for action in actions:
            self.all_actions.append(action_space.from_vect(action)) # converting each vector action into a grid2op action

        # loading the redispatch action space only
        self.redispatch_actions = []
        loaded_data = np.load(os.path.split(os.path.realpath(__file__))[0] + "/../actions/track1_51_redis_actions.npz")
        actions_redis = loaded_data["redis_actions"]

        for action in actions_redis:
            self.redispatch_actions.append(action_space.from_vect(action))

        self.redispatch_actions.pop(0) # removing the do-nothing action

        # store constructor parameters
        self.name = name
        self.num_frames = cfg.N_FRAMES # number of observations required for training
        self.is_training = is_training
        self.batch_size = cfg.BATCH_SIZE
        self.lr = cfg.LR

        # declare required variables
        self.Qmain = None
        self.obs = None
        self.state = []
        self.frames = []

        # declare training variables
        self.per_buffer = None
        self.done = False
        self.next_frames = None
        self.epoch_rewards = None
        self.epoch_alive = None
        self.Qtarget = None
        self.epsilon_1 = 0.00
        self.epsilon_2 = 0.00 # to get an idea of what epsilon to set from one simulation

        # number of generators + number of loads + number of lines * number of line features + number of buses
        self.observation_size = 22 + 37 + 59 * 8 + 36
        self.action_size = self.action_space.size()

        if cfg.VERBOSE:
            print(f"self.obs_space.size_obs() = {self.obs_space.size_obs()}")
            print(f"self.observation_size = {self.observation_size}")
            print(f"self.action_size = {self.action_size}")

        # load network graph
        self.Qmain = DoubleDuelingDQN_Network(
            self.action_size,
            self.observation_size,
            num_frames=self.num_frames,
            learning_rate=self.lr,
            learning_rate_decay_steps=cfg.LR_DECAY_STEPS,
            learning_rate_decay_rate=cfg.LR_DECAY_RATE
        )

        # setup training variables if needed
        if self.is_training:
            self._init_training()

    def get_ptdf_lodf_branch(self):
        """
        Builds LODF matrix from grid observations.
        As per the documentation of pandapower, baseMVA = 1 MVA (modeling assumption).
        """

        ppc = to_ppc(self.grid)
        base_mva, bus, _gen, branch, _, _, _, _, ref, _, _, _, _, _, _ = _get_pf_variables_from_ppci(ppc)

        ptdf_matrix = self.make_ptdf(base_mva, bus, branch, ref.item())
        lodf_matrix = self.make_lodf(branch, ptdf_matrix)

        return lodf_matrix, ptdf_matrix, branch, base_mva

    def make_lodf(self, branch, ptdf_matrix):
        """
        Builds LODF via PTDF.
        """

        n_lines, n_buses = ptdf_matrix.shape
        from_bus = branch[:, F_BUS]
        to_bus = branch[:, T_BUS]

        Cft = sparse((r_[ones(n_lines), -ones(n_lines)], (r_[from_bus, to_bus], r_[arange(n_lines), arange(n_lines)])), (n_buses, n_lines))
        H = ptdf_matrix * Cft
        h = diag(H, 0)

        # suppress runtime warnings for singular LODF calculations possibly caused by islanding
        with np.errstate(divide="ignore", invalid="ignore"):
            LODF = H / (ones((n_lines, n_lines)) - ones((n_lines, 1)) * h.T)
            LODF = LODF - diag(diag(LODF)) - eye(n_lines, n_lines)

        return LODF

    def make_ptdf(self, baseMVA, bus, branch, slack):
        """
        Returns PTDF for a given choice of slack.
        Assuming slack is a scalar.
        """

        slack_bus = slack
        n_buses = bus.shape[0]
        n_branches = branch.shape[0]
        no_ref = np.arange(1, n_buses)
        no_slack = np.flatnonzero(np.arange(n_buses) != slack_bus)

        Bbus, Bf, _, _, _ = makeBdc(bus, branch)
        Bbus, Bf = Bbus.todense(), Bf.todense()

        PTDF = np.zeros((n_branches, n_buses))
        PTDF[:, no_slack] = np.linalg.solve(Bbus[np.ix_(no_slack, no_ref)].T, Bf[:, no_ref].T).T

        return PTDF

    def grid_info_and_branch_dict(self, init_grid_branch, init_obs, power_flow_limits):
        """
        "power_flow_limits" array necessary, needed only once at the start
        "init_grid_branch" to keep track of the initial buses
        """

        branch_idx_to_bus_dict = {}
        result = zip(init_grid_branch[:, F_BUS], init_grid_branch[:, T_BUS])

        for count, a in enumerate(result):
            branch_idx_to_bus_dict[count] = (a[0], a[1])

        return branch_idx_to_bus_dict

    def parse_observation_to_grid_time_zero(self, obs):
        # slack bus assignment in the pandapower model
        assert len(self.grid.ext_grid) == 1 or self.grid.gen.slack.any()
        assert len(obs.gen_type) == len(self.grid.gen) + len(self.grid.ext_grid)

        self.grid.bus.min_vm_pu = 0.90
        self.grid.bus.max_vm_pu = 1.20

        # generators
        if len(self.grid.ext_grid) == 0:
            self.grid.gen.type = obs.gen_type
            self.grid.gen.controllable = obs.gen_redispatchable
            self.grid.gen.min_p_mw = obs.gen_pmin
            self.grid.gen.max_p_mw = obs.gen_pmax
            self.grid.gen.min_q_mvar = -obs.gen_pmax
            self.grid.gen.max_q_mvar = obs.gen_pmax

        else:
            self.grid.gen.type = obs.gen_type[:-1]
            self.grid.gen.controllable = obs.gen_redispatchable[:-1]
            self.grid.gen.min_p_mw = obs.gen_pmin[:-1]
            self.grid.gen.max_p_mw = obs.gen_pmax[:-1]
            self.grid.gen.min_q_mvar = -obs.gen_pmax[:-1]
            self.grid.gen.max_q_mvar = obs.gen_pmax[:-1]

            # last generator
            self.grid.ext_grid.type = obs.gen_type[-1]
            self.grid.ext_grid.min_p_mw = obs.gen_pmin[-1]
            self.grid.ext_grid.max_p_mw = obs.gen_pmax[-1]
            self.grid.ext_grid.min_q_mvar = -obs.gen_pmax[-1]
            self.grid.ext_grid.max_q_mvar = obs.gen_pmax[-1]
            assert obs.gen_redispatchable[-1]

        self.gen_min_p = obs.gen_pmin
        self.gen_max_p = obs.gen_pmax

        self.grid.load["p_mw"] = obs.load_p
        self.grid.load["q_mvar"] = obs.load_q

        # important for pandapower to build the topology associated with the current grid2op observations
        # first n_lines elements are lines followed by transformers
        self.grid.line["in_service"] = obs.line_status[:len(self.grid.line)]
        self.grid.trafo["in_service"] = obs.line_status[-len(self.grid.trafo):]

        pp.rundcpp(self.grid, init="results") # run dc power flow

    def _init_training(self):
        self.epsilon_1 = cfg.INITIAL_EPSILON
        self.epsilon_2 = cfg.INITIAL_EPSILON
        self.next_frames = []
        self.epoch_rewards = []
        self.epoch_alive = []
        self.per_buffer = PrioritizedReplayBuffer(cfg.PER_CAPACITY, cfg.PER_ALPHA)

        self.Qtarget = DoubleDuelingDQN_Network(
            self.action_size,
            self.observation_size,
            num_frames = self.num_frames
        )

    def _reset_state(self, current_obs):
        self.obs = current_obs
        self.state = self.convert_obs(self.obs)
        self.done = False

    def _reset_frame_buffer(self):
        self.frames = []

        if self.is_training:
            self.next_frames = []

    def _save_current_frame(self, state):
        self.frames.append(state.copy())

        if len(self.frames) > self.num_frames:
            self.frames.pop(0)

    def _save_next_frame(self, next_state):
        self.next_frames.append(next_state.copy())

        if len(self.next_frames) > self.num_frames:
            self.next_frames.pop(0)

    def _adaptive_epsilon_decay(self, step):
        ada_div = cfg.DECAY_EPSILON / 10.0
        step_off = step + ada_div
        ada_eps = cfg.INITIAL_EPSILON * -math.log10((step_off + 1) / (cfg.DECAY_EPSILON + ada_div))

        ada_eps_up_clip = min(cfg.INITIAL_EPSILON, ada_eps)
        ada_eps_low_clip = max(cfg.FINAL_EPSILON, ada_eps_up_clip)

        return ada_eps_low_clip

    def _save_hyperparameters(self, logpath, env, steps):
        hypers = {
            "lr": cfg.LR,
            "lr_decay_steps": cfg.LR_DECAY_STEPS,
            "lr_decay_rate": cfg.LR_DECAY_RATE,
            "batch_size": cfg.BATCH_SIZE,
            "stack_frames": cfg.N_FRAMES,
            "iter": steps,
            "e_start": cfg.INITIAL_EPSILON,
            "e_end": cfg.FINAL_EPSILON,
            "e_decay": cfg.DECAY_EPSILON,
            "discount": cfg.DISCOUNT_FACTOR,
            "per_alpha": cfg.PER_ALPHA,
            "per_beta": cfg.PER_BETA,
            "per_capacity": cfg.PER_CAPACITY,
            "update_freq": cfg.UPDATE_FREQ,
            "update_hard": cfg.UPDATE_TARGET_HARD_FREQ,
            "update_soft": cfg.UPDATE_TARGET_SOFT_TAU
        }

        hypers_filename = f"{self.name}-hypers.json"
        hypers_path = os.path.join(logpath, hypers_filename)

        with open(hypers_path, "w") as fp:
            json.dump(hypers, fp=fp, indent=2)

    # agent interface
    def convert_obs(self, observation):
        tmp_li_vect = [
            "prod_p", "load_p", "p_or", "a_or", "p_ex", "a_ex", "rho", "line_status",
            "timestep_overflow", "time_before_cooldown_line", "time_before_cooldown_sub"
        ]

        li_vect =  []

        for el in tmp_li_vect:
            v = observation._get_array_from_attr_name(el).astype(np.float32)
            v_fix = np.nan_to_num(v)
            v_norm = np.linalg.norm(v_fix)

            if v_norm > 1e6:
                v_res = (v_fix / v_norm) * 10.00

            else:
                v_res = v_fix

            if el == "rho" or el == "line_status":
                pass

            else:
                v_res = v_res / 100

            li_vect.append(v_res)

        return np.concatenate(li_vect)

    def convert_act(self, action):
        return super().convert_act(action)

    # baseline interface
    def reset(self, observation):
        self._reset_state(observation)
        self._reset_frame_buffer()

    def my_act(self, state, reward, done=False):
        # register current state to stacking buffer
        self._save_current_frame(state)

        # we need at least num_frames to predict
        if len(self.frames) < self.num_frames:
            return 0 # do nothing in the DDQN action space

        # infer with the last num_frames states
        action = self.common_choose_action()
        a = self.all_actions.index(action)

        return a

    def get_action_by_model(self):
        if len(self.frames) < self.num_frames:
            chosen_action = self.action_space({})
            _simul_obs, chosen_reward, _simul_has_error, _simul_info = self.obs.simulate(chosen_action)

            return chosen_action, chosen_reward

        observation = self.obs
        line_stat_s = copy.deepcopy(observation.line_status)
        cooldown = copy.deepcopy(observation.time_before_cooldown_line)

        can_be_reco = ~line_stat_s & (cooldown == 0) # if removed (and cooldown), then line can be connected
        can_be_remo = line_stat_s & (cooldown == 0) # if connected (and cooldown), then line can be removed

        # find all legal actions
        removed_indices = np.where(can_be_remo)[0]
        removed_indices += 51 # index specific to the structure of the action space

        mask = np.full(self.action_size, False)
        mask[1:51] = True # set indices 1 to 50 (zero-indexed) to be true - redispatch action space to be true
        mask[removed_indices] = True
        mask[0] = True # do-nothing is always legal
        focus_indices = np.where(mask)[0]

        _chosen_action_id, q_predictions = self.Qmain.predict_move(np.array(self.frames))
        focus_values = q_predictions[focus_indices]
        top_indices_within_focus = np.argsort(focus_values)[::-1][:5]
        top_actions_legal = focus_indices[top_indices_within_focus].tolist()
        removal_redispatch = [self.convert_act(act_id) for act_id in tuple(top_actions_legal)] # convert to grid2op action

        reconnect = []

        if np.any(can_be_reco):
            reconnect = [self.action_space({"set_line_status": [(id_, +1)]}) for id_ in np.where(can_be_reco)[0]]

        chosen_action, chosen_reward = self.choose_best_action_by_simul(observation, removal_redispatch + reconnect)
        action_index = self.all_actions.index(chosen_action)

        return chosen_action, chosen_reward, action_index

    def act(self, observation, reward, done):
        self.obs = observation
        transformed_observation = self.convert_obs(observation)
        encoded_act = self.my_act(transformed_observation, reward, done)

        return self.convert_act(encoded_act)

    def load(self, path):
        self.Qmain.load_network(path)

        if self.is_training:
            self.Qmain.update_target_hard(self.Qtarget.model)

    def save(self, path):
        self.Qmain.save_network(path)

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
                    if cfg.VERBOSE:
                        print(f"Illegal action [{i}]: {action}")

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

    def parse_observation_to_grid(self, obs):
        """
        Parsing grid2op observations and updating "backend" information to adapt to real-time grid2op observations.
        """

        self.grid.line["in_service"] = obs.line_status[:len(self.grid.line)]
        self.grid.trafo["in_service"] = obs.line_status[-len(self.grid.trafo):]

    def find_monitored_line_bus(self, obs):
        # can always rely on the "rho" provided by grid2op since always considers all the branches in the network
        monitored_line_index = np.argmax(obs.rho)
        monitored_from_bus, monitored_to_bus = self.branch_idx_to_bus_dict[monitored_line_index]

        return monitored_line_index, monitored_from_bus, monitored_to_bus

    def line_ids_for_disconnection(self, obs, branch, monitored_line_index, monitored_from_bus, monitored_to_bus, power_flow_limits, LODF):
        final_screening_indices = []
        final_screening_buses = []

        healthy_lines_indices = list(np.where(obs.line_status==True)[0])
        power_flow_healthy_lines = obs.p_or[healthy_lines_indices]

        if obs.p_or[monitored_line_index] > 0: # quick screening of potentially "dropped" lines
            check = list(zip(branch[:, F_BUS], branch[:, T_BUS]))

            # find the index of the maximally loaded line in the gridbranch matrix array to re-use that index later for decision making
            for index, bus_tuple in enumerate(check):
                if bus_tuple == (monitored_from_bus, monitored_to_bus):
                    true_monitored_line_index = index
                    break

            # candidate list of potentially dropped lines, but still boolean array
            first_screen = LODF[true_monitored_line_index, :] * power_flow_healthy_lines[:] < 0
            # indices of the lines according to the CURRENT LODF matrix
            first_screen_indices = list(np.where(first_screen)[0])

            # to check if the reduction in flow is "enough" to mitigate the line overflow?
            second_screen_indices = []

            for potential in first_screen_indices:
                if (
                    np.abs(
                        obs.p_or[monitored_line_index]
                        + LODF[true_monitored_line_index, potential]
                        * power_flow_healthy_lines[potential]
                    ) <= power_flow_limits[monitored_line_index]
                ):
                    second_screen_indices.append(potential)

            # does dropping the circuit create any new overloads?
            for dropped_index in second_screen_indices:
                check = (
                    np.abs(
                        power_flow_healthy_lines[:]
                        + LODF[:, dropped_index]
                        * power_flow_healthy_lines[dropped_index]
                    ) <= power_flow_limits[healthy_lines_indices]
                )

                if np.all(check == True):
                    final_screening_indices.append(dropped_index)

        else:
            check = list(zip(branch[:, F_BUS], branch[:, T_BUS]))

            # find the index of the maximally loaded line in the gridbranch matrix array to re-use that index later for decision making
            for index, bus_tuple in enumerate(check):
                if bus_tuple == (monitored_from_bus, monitored_to_bus):
                    true_monitored_line_index = index
                    break

            # candidate list of potentially dropped lines, but still boolean array
            first_screen = LODF[true_monitored_line_index, :] * power_flow_healthy_lines[:] > 0
            # indices of the lines according to the CURRENT LODF matrix
            first_screen_indices = list(np.where(first_screen)[0])

            # to check if the reduction in flow is "enough" to mitigate the line overflow?
            second_screen_indices = []

            for potential in first_screen_indices:
                if (
                    np.abs(
                        obs.p_or[monitored_line_index]
                        + LODF[true_monitored_line_index, potential]
                        * power_flow_healthy_lines[potential]
                    ) <= power_flow_limits[monitored_line_index]
                ):
                    second_screen_indices.append(potential)

            # does dropping the circuit create any new overloads?
            for dropped_index in second_screen_indices:
                check = (
                    np.abs(
                        power_flow_healthy_lines[:]
                        + LODF[:, dropped_index]
                        * power_flow_healthy_lines[dropped_index]
                    ) <= power_flow_limits[healthy_lines_indices]
                )

                if np.all(check == True):
                    final_screening_indices.append(dropped_index)

        # find the bus tuple associated with these indices
        for index in final_screening_indices:
            final_screening_buses.append((branch[index, F_BUS], branch[index, T_BUS]))

        return final_screening_buses

    def random_overflow_action(self, can_be_reco, observation):
        # case 3: line reconnections
        reconnect = []

        if np.any(can_be_reco):
            reconnect = [self.action_space({"set_line_status": [(id_, +1)]}) for id_ in np.where(can_be_reco)[0]]

        # case 4 : LODF actions
        removal = []
        monitored_line_index = np.argmax(observation.rho) # rho doesn't change size so argmax will return correct index
        self.parse_observation_to_grid(observation)
        LODF, _, branch, _  = self.get_ptdf_lodf_branch()

        # processing observation for decision making
        monitored_line_index, monitored_from_bus, monitored_to_bus = self.find_monitored_line_bus(observation)

        final_screening_buses = self.line_ids_for_disconnection(
            observation, branch, monitored_line_index, monitored_from_bus, monitored_to_bus, self.power_flow_limits, LODF
        )

        final_screening_buses_set = set(final_screening_buses)
        final_screening_true_line_ids = []

        if len(final_screening_buses) > 0: # feasible solution exists
            for line_index, bus_tuple in self.branch_idx_to_bus_dict.items():
                if bus_tuple in final_screening_buses_set:
                    final_screening_true_line_ids.append(line_index)

        if len(final_screening_true_line_ids) > 0:
            removal = [self.action_space( {"set_line_status": [(id_, -1)]} ) for id_ in final_screening_true_line_ids]

        tested_actions = []

        if len(removal) > 0 and len(reconnect) > 0:
            print("CASE 3: Feasible LODF (removal) and reconnection")
            tested_actions = removal + reconnect + self.redispatch_actions

        elif len(removal) > 0:
            print("CASE 4: Feasible LODF (removal) only")
            tested_actions = removal + self.redispatch_actions

        elif len(reconnect) > 0:
            print("CASE-5 : Feasible reconnection only")
            tested_actions = reconnect

        else:
            print("CASE 6 : None")
            random_index = np.random.randint(0, len(self.redispatch_actions))
            chosen_action = self.redispatch_actions[random_index]

            return chosen_action

        chosen_action, _reward_topo = self.choose_best_action_by_simul(observation, tested_actions) # exactly how LODF greedy works

        return chosen_action

    def reco_line(self, observation, can_be_reco):
        if np.any(can_be_reco):
            reco_actions = [self.action_space({"set_line_status": [(id_, +1)]}) for id_ in np.where(can_be_reco)[0]]
            chosen_action, reward = self.choose_best_action_by_simul(observation, reco_actions)

            return chosen_action, reward

        return None, None

    def random_redis_action(self):
        act_id = np.random.randint(0, 51) # between 0 and 50, both inclusive

        return self.convert_act(act_id) # grid2op action

    # training procedure
    def train(self,
              env,
              iterations,
              save_path,
              activate_agent_rho):

        # loop variables
        num_steps = iterations
        step_eps1 = 0
        self.epsilon_1 = cfg.INITIAL_EPSILON
        step_eps2 = 0
        self.epsilon_2 = cfg.INITIAL_EPSILON # not being used in the setting
        alive_steps = 0
        total_reward = 0
        self.done = True

        # create file system related variables
        os.makedirs(save_path, exist_ok=True)

        model_path = os.path.join(save_path, self.name + ".h5")
        checkpoint_path = os.path.join(save_path, "checkpoints")
        log_path = os.path.join(save_path, "logs")

        os.makedirs(checkpoint_path, exist_ok=True)
        os.makedirs(log_path, exist_ok=True)

        self.tf_writer = tf.summary.create_file_writer(log_path, name=self.name)
        self._save_hyperparameters(save_path, env, num_steps)

        # training loop
        while step_eps1 < num_steps:
            # initialize first time or new episode
            if self.done:
                new_obs = env.reset()
                self.reset(new_obs)

            # processing heuristics
            observation = self.obs

            line_stat_s = copy.deepcopy(observation.line_status)
            cooldown = copy.deepcopy(observation.time_before_cooldown_line)

            can_be_reco = ~line_stat_s & (cooldown == 0) # if removed (and cooldown), then line can be connected
            can_be_removed = line_stat_s & (cooldown == 0) # if connected (and cooldown), then line can be removed

            # find all legal actions
            removed_indices = np.where(can_be_removed)[0]
            removed_indices += 51 # index specific to the structure of the action space
            reco_indices = np.where(can_be_reco)[0]

            mask = np.full(self.action_size, False)
            mask[1:51] = True # set indices 1 to 50 (zero-indexed) to be true - redispatch action space to be true
            mask[removed_indices] = True
            mask[0] = True # do-nothing is always legal
            focus_indices = np.where(mask)[0]

            rho = copy.deepcopy(observation.rho)
            max_rho_value = np.max(rho)

            if max_rho_value < activate_agent_rho:
                action_reco, _reco_reward = self.reco_line(observation, can_be_reco) # if reconnection is possible, just do it

                if action_reco is not None: # reconnect line
                    act = action_reco

                else: # do nothing
                    act = self.action_space({})

            # choose action or action selection based on ε-greedy
            elif max_rho_value >= activate_agent_rho:
                if max_rho_value >=1.0: # trying to print sparsely to monitor progress
                    print("LODF_Redispatch ε-greedy")
                    print("Current step for epsilon 1:", step_eps1)
                    print("Max Rho:",  max_rho_value )
                    print(f"Step for epsilon 1: [{step_eps1}] - Random [{self.epsilon_1}]")

                    if len(reco_indices) > 0:
                        print("Legal reconnection possibilities LODF e-greedy: ", reco_indices)

                    print("Current step for epsilon 2:", step_eps2)
                    print(f"Step for epsilon 2: [{step_eps2}] - Random [{self.epsilon_2}]")

                # choose valid action
                if np.random.rand(1) < self.epsilon_1:
                    act = self.random_overflow_action(can_be_reco, observation) # choosing a random legal grid2op action

                elif len(self.frames) < self.num_frames:
                    act = self.action_space({}) # do nothing grid2op action

                else:
                    _chosen_action_id, q_predictions = self.Qmain.predict_move(np.array(self.frames))
                    focus_values = q_predictions[focus_indices]
                    top_indices_within_focus = np.argsort(focus_values)[::-1][:5] # top-5 Q-values
                    top_actions_legal = focus_indices[top_indices_within_focus].tolist()
                    print("Top 5 legal actions: ", top_actions_legal)

                    removal_redispatch = [self.convert_act(act_id) for act_id in tuple(top_actions_legal)]
                    reconnect = []

                    if np.any(can_be_reco):
                        reconnect = [self.action_space({"set_line_status": [(id_, +1)]}) for id_ in np.where(can_be_reco)[0]]

                    act, _highest_reward = self.choose_best_action_by_simul(observation, removal_redispatch + reconnect)

            if act is None:
                act = self.action_space({})

            # execute action
            new_obs, reward, self.done, info = env.step(act)

            if self.done and len(info["exception"]) != 0:
                reward = -100 # episode over without reaching the end

            new_state = self.convert_obs(new_obs)
            self._save_current_frame(self.state)
            a = self.all_actions.index(act) # conversion from grid2op action to DDQN output index

            if info["is_illegal"] and cfg.VERBOSE:
                print(f"Illegal selected action: {a}")

            if (max_rho_value >= activate_agent_rho) and cfg.VERBOSE:
                print(f"Actual reward: {reward:.3f}, Actual action: {a}")

            self._save_next_frame(new_state)

            if max_rho_value >= activate_agent_rho:
                # save to experience buffer only if above rho
                if len(self.next_frames) == self.num_frames:
                    if info["is_illegal"]:
                        # since illegal action translates to do nothing
                        self.per_buffer.add(np.array(self.frames), 0, reward, np.array(self.next_frames), self.done)

                    else:
                        self.per_buffer.add(np.array(self.frames), a, reward, np.array(self.next_frames), self.done)

                # perform training at given frequency
                if step_eps1 % cfg.UPDATE_FREQ == 0 and len(self.per_buffer) >= self.batch_size:
                    # perform training
                    self._batch_train(step_eps1)

                    if cfg.UPDATE_TARGET_SOFT_TAU > 0.00:
                        tau = cfg.UPDATE_TARGET_SOFT_TAU
                        # update target network towards primary network
                        self.Qmain.update_target_soft(self.Qtarget.model, tau)

                # every UPDATE_TARGET_HARD_FREQ trainings, update target completely
                if cfg.UPDATE_TARGET_HARD_FREQ > 0 and step_eps1 % (cfg.UPDATE_FREQ * cfg.UPDATE_TARGET_HARD_FREQ) == 0:
                    self.Qmain.update_target_hard(self.Qtarget.model)

            # decay chance of random action
            self.epsilon_1 = self._adaptive_epsilon_decay(step_eps1)
            self.epsilon_2 = self._adaptive_epsilon_decay(step_eps2)

            total_reward += reward

            if self.done:
                self.epoch_rewards.append(total_reward)
                self.epoch_alive.append(alive_steps)

                if cfg.VERBOSE:
                    print(f"Survived [{alive_steps}] steps")
                    print(f"Total reward: [{total_reward}]")
                    print(f"Total trained episodes: [{len(self.epoch_rewards)}]")

                alive_steps = 0
                total_reward = 0

            else:
                alive_steps += 1

            # save the network every 100 iterations
            if step_eps1 > 0 and step_eps1 % 100 == 0:
                self.save(os.path.join(checkpoint_path, str(step_eps1) + "_" + self.name + ".h5"))

            if max_rho_value >= activate_agent_rho:
                # iterate to next loop
                step_eps1 += 1

            # this controls the decay of epsilon_2 which is very imporant for correct exploration; decrease for quicker decay
            if max_rho_value >= 0.96:
                # iterate to next loop
                step_eps2 += 1 # can use this step for making a less severe epsilon decay; also monitor two decays in one go

            # make new obs the current obs
            self.obs = new_obs
            self.state = new_state

        # save model after all steps
        self.save(model_path)

    def _batch_train(self, step):
        # sample from experience buffer
        sample_batch = self.per_buffer.sample(self.batch_size, cfg.PER_BETA)
        s_batch = sample_batch[0]
        a_batch = sample_batch[1]
        r_batch = sample_batch[2]
        s2_batch = sample_batch[3]
        d_batch = sample_batch[4]
        w_batch = sample_batch[5]
        idx_batch = sample_batch[6]

        Q = np.zeros((self.batch_size, self.action_size))

        # reshape frames to 1D
        input_size = self.observation_size * self.num_frames
        input_t = np.reshape(s_batch, (self.batch_size, input_size))
        input_t_1 = np.reshape(s2_batch, (self.batch_size, input_size))

        # save the graph just the first time
        if step == 0:
            tf.summary.trace_on()

        # T batch predict
        Q = self.Qmain.model.predict([input_t], batch_size=self.batch_size)

        # log graph once and disable graph logging
        if step == 0:
            with self.tf_writer.as_default():
                tf.summary.trace_export(self.name + "-graph", step)

        # T+1 batch predict
        Q1 = self.Qmain.model.predict([input_t_1], batch_size=self.batch_size)
        Q2 = self.Qtarget.model.predict([input_t_1], batch_size=self.batch_size)

        # compute batch Qtarget using DDQN
        for i in range(self.batch_size):
            doubleQ = Q2[i, np.argmax(Q1[i])]
            Q[i, a_batch[i]] = r_batch[i]

            if d_batch[i] == False:
                Q[i, a_batch[i]] += cfg.DISCOUNT_FACTOR * doubleQ

        # batch train
        loss = self.Qmain.train_on_batch([input_t], Q, w_batch)

        # update PER buffer
        priorities = self.Qmain.batch_sq_error
        # can't be zero, no upper limit
        priorities = np.clip(priorities, a_min=1e-8, a_max=None)
        self.per_buffer.update_priorities(idx_batch, priorities)

        # log some useful metrics every even updates
        if step % (cfg.UPDATE_FREQ * 2) == 0:
            with self.tf_writer.as_default():
                mean_reward = np.mean(self.epoch_rewards)
                mean_alive = np.mean(self.epoch_alive)

                if len(self.epoch_rewards) >= 50:
                    mean_reward_50 = np.mean(self.epoch_rewards[-50:])
                    mean_alive_50 = np.mean(self.epoch_alive[-50:])

                else:
                    mean_reward_50 = mean_reward
                    mean_alive_50 = mean_alive

                tf.summary.scalar("mean_reward", mean_reward, step)
                tf.summary.scalar("mean_alive", mean_alive, step)
                tf.summary.scalar("mean_reward_50", mean_reward_50, step)
                tf.summary.scalar("mean_alive_50", mean_alive_50, step)
                tf.summary.scalar("loss", loss, step)
                tf.summary.scalar("lr", self.Qmain.train_lr, step)
                tf.summary.scalar("epsilon_1", self.epsilon_1, step)
                tf.summary.scalar("epsilon_2", self.epsilon_2, step)
                tf.summary.scalar("num_episodes", len(self.epoch_rewards), step)

            if cfg.VERBOSE:
                print("Loss =", loss)
