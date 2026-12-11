"""
Minimal learning check for the multi-agent competition environment.

Trains a single shared policy across all agents (parameter sharing) with PPO,
and prints the mean per-agent episode return before vs. after training. This is
a sanity check that the reward signal is learnable, not a tuned training setup.

Parameter sharing is done with SuperSuit's ``pettingzoo_env_to_vec_env_v1``,
which exposes the N homogeneous agents as an N-way vectorized env backed by a
*single* underlying ParallelEnv instance. That single-instance property is what
lets this work with BlueSky, which is a process-global singleton.

Run:
    .venv/bin/python train_zoo.py [total_timesteps]     # train, then save to MODEL_PATH
    .venv/bin/python train_zoo.py replay [model_path]   # load MODEL_PATH, render (human)

"""

import sys
from sb3_contrib import RecurrentPPO

import numpy as np
import supersuit as ss
import torch
from gymnasium import spaces
from pettingzoo.utils import BaseParallelWrapper
from bluesky_zoo.competition_v0 import  CompetitionZooEnv_v2
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper
from stable_baselines3.common.vec_env import VecNormalize
from bluesky_gym.utils import logger
from sb3_contrib.common.recurrent.type_aliases import RNNStates
import torch as th
import time



class FlattenObs(BaseParallelWrapper):
    """Flatten each agent's Dict observation into a 1-D Box.

    SuperSuit's flatten_v0 only flattens multi-dimensional Box spaces, not
    Dict spaces, so we do the Dict->vector flattening here (via gymnasium's
    space flattening) before handing the env to the SuperSuit vector stack.
    """

    def __init__(self, env):
        super().__init__(env)
        self._flat = {a: spaces.flatten_space(env.observation_space(a))
                      for a in env.possible_agents}

    def observation_space(self, agent):
        return self._flat[agent]

    def _flatten(self, observations):
        return {a: spaces.flatten(self.env.observation_space(a), obs)
                for a, obs in observations.items()}

    def reset(self, seed=None, options=None):
        observations, infos = self.env.reset(seed=seed, options=options)
        return self._flatten(observations), infos

    def step(self, actions):
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        return self._flatten(observations), rewards, terminations, truncations, infos


SEED = 0
N_AGENTS = 10        # competition config; lower it for quicker local iteration
EVAL_EPISODES = 12   # per-agent episodes to average over
MODEL_PATH = "ppo_competition"
TRAIN = False

def make_vec_env():
    env = CompetitionZooEnv_v2(render_mode=None, **params_selected['options'])
    env = FlattenObs(env)          # Dict obs -> flat Box, so plain MlpPolicy works
    env = ss.black_death_v3(env)   # keep terminated agents (zero-padded) until episode end
    env = ss.pettingzoo_env_to_vec_env_v1(env)   # -> N sub-envs, one shared policy
    env = SB3VecEnvWrapper(env)    # SB3 VecEnv API directly (NOT concat_vec_envs_v1; see module docstring)
    return VecMonitor(env)         # records per-episode returns in info["episode"]


def evaluate(venv, n_episodes, model=None):
    """ Average per-agent episode return; random actions when model is None.
    """
    returns = []
    obs = venv.reset()
    while len(returns) < n_episodes:
        if model is None:
            actions = np.stack([venv.action_space.sample() for _ in range(venv.num_envs)])
        else:
            actions, _ = model.predict(obs, deterministic=True)
        obs, _, _, infos = venv.step(actions)
        for info in infos:
            if "episode" in info:            # VecMonitor logs a completed sub-env episode
                returns.append(info["episode"]["r"])
    return float(np.mean(returns)), float(np.std(returns))


def main(exp_name,prev_exp, env_name, prev_env_name):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model_dir = f"models/{prev_env_name}/{prev_env_name}_{str(algorithm.__name__)}"
    model_path = f"{model_dir}/model_{prev_exp}"
    vecnormalize_path = f"{model_dir}/norm_{prev_exp}"

    base_env = make_vec_env()
    venv = VecNormalize.load(vecnormalize_path, base_env)
    venv.training = True      # Don't update normalization statistics during evaluation
    venv.norm_reward = True

    # Define and train model
    model = algorithm.load(f"{model_path}", env=venv,custom_objects={"n_steps": params_selected['n_steps']})
    model.batch_size = params_selected['batch_size']
    model.n_epochs = params_selected['n_epochs']
    model.vf_coef=params_selected['vf_coef']
    learning_rate = params_selected['learning_rate']
    model.learning_rate = learning_rate
    if callable(learning_rate):
        model.lr_schedule = learning_rate
    else:
        model.lr_schedule = lambda _progress_remaining: learning_rate
    model.target_kl=params_selected['target_kl']
    model.max_grad_norm=params_selected['max_grad_norm']
    model.normalize_advantage=params_selected['normalize_advantage']
    model.ent_coef=params_selected['ent_coef']
    model.gae_lambda = params_selected['gae_lambda'] if 'gae_lambda' in params_selected.keys() else 0.95
    model.clip_range = lambda _progress_remaining: params_selected['clip_range']
    model.clip_range_vf= lambda _progress_remaining: params_selected['clip_range_vf'] if params_selected['clip_range_vf'] is not None else None
    if 'clean_optimizer' in params_selected.keys() and params_selected['clean_optimizer']:
        print("Cleaning optimizer state to avoid stale momentum from previous training")
        model.policy.optimizer.state.clear()

    if TRAIN:
        # Reference value before training to compare against
        #base_mean, base_std = evaluate(venv, EVAL_EPISODES, model=model)
        #print(f"\nBEFORE (random policy):  mean episode return = {base_mean:8.2f} +/- {base_std:.2f}")
        model.learn(total_timesteps=params_selected['total_timesteps'], callback=csv_logger_callback, progress_bar=False)
        model_dir = f"models/{env_name}/{env_name}_{str(algorithm.__name__)}"
        model_path = f"{model_dir}/model_{exp_name}"
        vecnormalize_path = f"{model_dir}/norm_{exp_name}"
        model.save(model_path)
        venv.save(vecnormalize_path)

    # After training evaluation and comparisson against random policy
    trained_mean, trained_std = evaluate(venv, EVAL_EPISODES, model=model)
    #print(f"\nBEFORE (random policy):        mean episode return = {base_mean:8.2f} +/- {base_std:.2f}")
    print(f"AFTER  :  mean episode return = {trained_mean:8.2f} +/- {trained_std:.2f}")
    #print("learned something" if trained_mean > base_mean else "no improvement")
    print(f"saved policy to {model_path}.zip  (replay: python train_zoo.py replay)")
    venv.close()
    #replay(model_path, n_episodes=10)


def replay(model_path=MODEL_PATH, vecnormalize_path=None, n_episodes=3, seed=SEED):
    """Load the saved shared policy and render its greedy behaviour (human mode).
    """
    base_env = make_vec_env()
    print(vecnormalize_path)
    if vecnormalize_path:
        normalizer = VecNormalize.load(vecnormalize_path, base_env)
        normalizer.training = False      # Don't update normalization statistics during evaluation     

    model = algorithm.load(model_path)
    env = FlattenObs(CompetitionZooEnv_v2(render_mode="human", **params_selected['options']))
    agent_order = list(env.possible_agents)
    agent_indices = {agent: index for index, agent in enumerate(agent_order)}
    for ep in range(n_episodes):
        obs, _ = env.reset() #seed=seed + ep)

        shape = model.policy.lstm_hidden_state_shape
        zero = th.zeros(
            (shape[0], env.num_agents, shape[2]),
            device=model.device,
        )
        lstm_states = RNNStates(
            pi=(zero, zero.clone()),
            vf=(zero.clone(), zero.clone()),
        )

        episode_starts = np.ones(len(agent_order), dtype=bool)
        while env.agents:
            active_agents = list(env.agents)
            batch = np.stack([
                obs[agent] if agent in active_agents
                else np.zeros(
                    env.observation_space(agent).shape,
                    dtype=env.observation_space(agent).dtype,
                )
                for agent in agent_order
            ])
            obs_tensor, _ = model.policy.obs_to_tensor(batch)
            episode_starts_tensor = torch.as_tensor(
                episode_starts, dtype=torch.float32, device=model.device
            )

            with torch.no_grad():
                actions, values, _, lstm_states = model.policy(
                    obs_tensor,
                    lstm_states=lstm_states,
                    episode_starts=episode_starts_tensor,
                    deterministic=True,
                )
            for val in values:
                raw_value = normalizer.unnormalize_reward(val.detach().cpu().numpy())
                #print(f"critic value (raw reward scale): {raw_value.squeeze():.3f}")
            #print('---------------')
            action_dict = {
                agent: actions[agent_indices[agent]]
                for agent in active_agents
            }
            obs, rewards, terminations, truncations, infos = env.step(action_dict)
            #time.sleep(1)
            episode_starts = np.zeros(len(agent_order), dtype=bool)
            for agent in active_agents:
                done = terminations[agent] or truncations[agent]
                episode_starts[agent_indices[agent]] = done
                if done:
                    print(f"episode {ep} {agent}: "
                          f"terminated={terminations[agent]} rewards {rewards} "
                          f"truncated={truncations[agent]} info={infos[agent]}")
        print('-----------------------')
    env.close()
    normalizer.close()

params_3={'options':{"reach_reward": 10.0,"n_agents":3,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':2048,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'clean_optimizer':True,
        'gae_lambda':0.4,
        'ent_coef':0.001,     #increase so we do not end in local min
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.2, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':20e4}

#acho que ideia do gamma 0.4 pode ser boa mas antes disso eles tem de aprender a andar smooth
params_3_3={'options':{"reach_reward": 30.0,"n_agents":3,"n_obstacles":5, "drift_penalty":-1, "smooth_penalty":-1},
        'n_steps':2048,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'clean_optimizer':True,
        'ent_coef':0.001,     #increase so we do not end in local min
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.2, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':20e4}

#drift and smoooth increase penalty para obrigr as acoes a serem mais iguais e obrigar a perceber as consequencias
params_3_5={'options':{"reach_reward": 30.0,"n_agents":3,"n_obstacles":5, "drift_penalty":-1, "smooth_penalty":-1},
        'n_steps':2048,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,     #increase so we do not end in local min
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.2, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':20e4}
        
#estava a bater e a sair positivo, logo mais negativo
params_3_8={'options':{"reach_reward": 30.0,"n_agents":5,"n_obstacles":5,"intrusion_penalty":-5, "drift_penalty":-1, "smooth_penalty":-1},
        'n_steps':2048,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,     #increase so we do not end in local min
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.2, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':20e4}

params_3_20={'options':{"reach_reward": 30.0,"n_agents":5,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':2048,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':2,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'gae_lambda':0.95,
        'ent_coef':0.001,     #increase so we do not end in local min
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.1, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':20e4}

params_3_26={'options':{"reach_reward": 30.0,"n_agents":5,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':2048,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.05, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':25e4}

params_3_10={'options':{"reach_reward": 30.0,"n_agents":10,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':2048,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':2,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.05, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':25e4}

#use 2 epochs for finetune since estava a funcionar bem

"""exp_name_all = ['exp16_2_24','exp16_3_5','exp16_3_6','exp16_3_7','exp16_3_8']
params_selected_all = [params_3_3,params_3_3,params_3_5,params_3_5,params_3_5] #,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5]
env_name_all = ['CompetitionEnv-v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2']

exp_name_all = ['exp16_3_8','exp16_3_9','exp16_3_10','exp16_3_11','exp16_3_12','exp16_3_13','exp16_3_14','exp16_3_15','exp16_3_16','exp16_3_17','exp16_3_18','exp16_3_19','exp16_3_20','exp16_3_21','exp16_3_22','exp16_3_23','exp16_3_24','exp16_3_25','exp16_3_26','exp16_3_27','exp16_3_28','exp16_3_29','exp16_3_30','exp16_3_31'] 
params_selected_all = [params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5]
env_name_all = ['CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2']
"""

exp_name_all = ['exp16_3_25','exp16_3_26','exp16_3_27','exp16_3_28','exp16_3_29','exp16_3_30','exp16_3_31','exp16_3_32','exp16_3_33','exp16_3_34','exp16_3_35','exp16_3_36','exp16_3_37','exp16_3_38','exp16_3_39','exp16_3_40','exp16_3_41','exp16_3_42'] 
params_selected_all = [params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_5,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8]
env_name_all = ['CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2']

"""
exp_name_all = ['exp16_3_39'] #,'exp16_3_40','exp16_3_41','exp16_3_42'] 
params_selected_all = [params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8,params_3_8]
env_name_all = ['CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2','CompetitionZooEnv_v2']
"""

#print(len(exp_name_all), len(exp_name_all2))
#print(len(params_selected_all),len(params_selected_all2))
#print(len(env_name_all), len(env_name_all2))

"""exp_name_all = exp_name_all + exp_name_all1[1:]
params_selected_all = params_selected_all + params_selected_all1[1:]
env_name_all = env_name_all + env_name_all1[1:]
#print(len(exp_name_all), len(params_selected_all), len(env_name_all))
#print(a)"""

#apatir run 16
#adcionei speed aos intrusers para eles saberem a que velocidade vao
#eles agr devem ter defaulted para uma baixa
#mas assim pode ser que acelerem quando e preciso sair pa dar lugar a outro ou assim
#o angulo tb so tinha dos outros portnanto adicionei de si
#adicionei transversability e masks no introders

algorithm = RecurrentPPO

TRAIN=True

#if __name__ == "__main__":
#    args = sys.argv[1:]
for i in range(1,len(exp_name_all)):
    params_selected = params_selected_all[i]
    print('00000000000000000000')
    
    if not TRAIN:
        exp_name=exp_name_all[i]
        env_name = env_name_all[i]
        model_dir = f"models/{env_name}/{env_name}_{str(algorithm.__name__)}"
        model_path = f"{model_dir}/model_{exp_name}"
        vecnormalize_path = f"{model_dir}/norm_{exp_name}"
        print(f"replaying trained model saved under {model_path}")
        replay(model_path,n_episodes=10,vecnormalize_path=vecnormalize_path)
    else:     
        if i == 0:
            prev_exp = None
            LOAD = False
        else:
            prev_exp = exp_name_all[i-1]
            LOAD = True
        exp_name=exp_name_all[i]
        env_name = env_name_all[i]
        log_dir = f'./logs/{env_name}/'
        file_name = f'{env_name}_{str(algorithm.__name__)}_{exp_name}.csv'
        csv_logger_callback = logger.CSVLoggerCallback(log_dir, file_name)
        
        main(exp_name,prev_exp, env_name_all[i], env_name_all[i-1])
