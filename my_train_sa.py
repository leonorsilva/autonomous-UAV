"""
This file is an example train and test loop for the different environments.
Selecting different environments is done through setting the 'env_name' variable.

TODO:
* add rgb_array rendering for the different environments to allow saving videos
"""
import time
import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3, DDPG
from gymnasium.wrappers import FlattenObservation
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from bluesky_gym.wrappers.uncertainty import NoisyObservationWrapper
from stable_baselines3.common.monitor import Monitor
from bluesky_gym.wrappers.uncertainty import NoisyObservationWrapper
from sb3_contrib import RecurrentPPO


import torch as th
import numpy as np

import bluesky_gym
import bluesky_gym.envs
from typing import Callable
import torch.nn as nn
from stable_baselines3.common.logger import configure as configure_sb3_logger


from bluesky_gym.utils import logger

bluesky_gym.register_envs()



def linear_schedule(initial_value: float, final_value: float = 0.0) -> Callable[[float], float]:
    """
    Linear learning rate schedule.

    :param initial_value: Initial learning rate.
    :return: schedule that computes
      current learning rate depending on remaining progress
    """
    def func(progress_remaining: float) -> float:
        """
        Progress will decrease from 1 (beginning) to 0.

        :param progress_remaining:
        :return: current learning rate
        """
        return max(final_value, progress_remaining * initial_value)

    return func

def main(exp_name, prev_exp, params_selected, noisy=False):
    #starting point
    options = params_selected['options']
    model_dir = f"models/{env_name}/{env_name}_{str(algorithm.__name__)}"
    model_path = f"{model_dir}/model_{exp_name}"
    vecnormalize_path = f"{model_dir}/norm_{exp_name}"

    def make_env(render_mode=None, noisy=False):
        if noisy:
            return Monitor(NoisyObservationWrapper(FlattenObservation(
                            gym.make(env_name, **options, render_mode=render_mode)
                    ), noise_level=0.1))
        else:
            return Monitor(FlattenObservation(
                gym.make(env_name, **options, render_mode=render_mode)
        ))

    base_env = DummyVecEnv([lambda: make_env(noisy=noisy)])
    if LOAD:
        env = VecNormalize.load(f"{model_dir}/norm_{prev_exp}", base_env)
        env.training = True
        env.norm_reward = True
    else:
        env = VecNormalize(
            base_env,
            norm_obs=False,
            norm_reward=True,
            gamma=0.99,
            clip_reward=30.0,
        )
    if LOAD:
        model = algorithm.load(f"{model_dir}/model_{prev_exp}", env=env,custom_objects={"n_steps": params_selected['n_steps']})
        
        if CLEAN_CRITIC:
            source_model = algorithm.load(
                f"{model_dir}/model_{prev_exp}",
                env=env,
                custom_objects={"n_steps": params_selected["n_steps"]},
            )

            model = algorithm(
                "MlpPolicy",
                env,
                verbose=1,
                n_steps=params_selected["n_steps"],
                batch_size=params_selected["batch_size"],
                n_epochs=params_selected["n_epochs"],
                vf_coef=params_selected["vf_coef"],
                target_kl=params_selected["target_kl"],
                max_grad_norm=params_selected["max_grad_norm"],
                normalize_advantage=params_selected["normalize_advantage"],
                ent_coef=params_selected["ent_coef"],
                learning_rate=params_selected["learning_rate"],
                clip_range=params_selected["clip_range"],
                clip_range_vf=params_selected["clip_range_vf"],
                policy_kwargs=params_selected["policy_kwargs"],
                device="cuda",
            )
            model.policy.mlp_extractor.policy_net.load_state_dict(
                source_model.policy.mlp_extractor.policy_net.state_dict()
            )
            model.policy.action_net.load_state_dict(
                source_model.policy.action_net.state_dict()
            )
            #model.policy.value_net.apply(lambda m: m.reset_parameters() if isinstance(m, nn.Linear) else None)
            # 2. Clear optimizer momentum so it doesn't fight the reset
            #model.policy.optimizer.state.clear()
            #model.policy.net_arch= params_selected['policy_kwargs']['net_arch']
            
            for p in model.policy.mlp_extractor.policy_net.parameters():
                #if isinstance(p, nn.Linear):
                #    nn.init.orthogonal_(p.weight, gain=nn.init.calculate_gain('tanh'))
                #    nn.init.constant_(p.bias, 0)
                p.requires_grad = False
            for p in model.policy.action_net.parameters():
                p.requires_grad = False
        else:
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
        
    else:
        model = algorithm("MlpLstmPolicy", env, verbose=1,
                          n_steps=params_selected['n_steps'],
                          batch_size=params_selected['batch_size'],
                          n_epochs=params_selected['n_epochs'],
                          vf_coef=params_selected['vf_coef'],  # Reduced from 0.5 to balance actor vs critic
                          target_kl=params_selected['target_kl'],  # Early-stopping safety net against divergence
                          max_grad_norm=params_selected['max_grad_norm'],
                          normalize_advantage=params_selected['normalize_advantage'],
                          ent_coef=params_selected['ent_coef'],
                          learning_rate=params_selected['learning_rate'],
                          clip_range=params_selected['clip_range'], #linear_schedule(0.2),
                          clip_range_vf=params_selected['clip_range_vf'], #linear_schedule(0.2),
                          policy_kwargs=params_selected['policy_kwargs'],
                          # net_arch=[dict(pi=[164, 164], vf=[64, 64])]
                          device="cuda")  #added on exp3 """
    
    if TRAIN:
        if CLEAN_CRITIC:
            model.n_epochs=5
            model.learning_rate=5e-4
            model.batch_size=64
            model.lr_schedule = lambda _progress_remaining: 1e-3
            model.clip_range = lambda _progress_remaining: 0
            model.clip_range_vf= lambda _progress_remaining: 0.2
            
            model.learn(total_timesteps=5e4, callback=csv_logger_callback)
            #model.save(f"models/{env_name}/{env_name}_{str(algorithm.__name__)}/model_{exp_name}")

            model.n_epochs= params_selected['n_epochs']
            learning_rate = params_selected['learning_rate']
            model.learning_rate = learning_rate
            model.lr_schedule = (
                learning_rate
                if callable(learning_rate)
                else lambda _progress_remaining: learning_rate
            )
            model.clip_range = lambda _progress_remaining: params_selected['clip_range']
            model.clip_range_vf= lambda _progress_remaining: params_selected['clip_range_vf'] if params_selected['clip_range_vf'] is not None else None
            for p in model.policy.mlp_extractor.policy_net.parameters():
                p.requires_grad = True
            for p in model.policy.action_net.parameters():
                p.requires_grad = True

        sb3_logger = configure_sb3_logger(
            folder=f"./logs/{env_name}/{algorithm.__name__}_{exp_name}_metrics",
            format_strings=["stdout", "csv"],
        )

        model.set_logger(sb3_logger)
        model.learn(total_timesteps=params_selected['total_timesteps'], callback=csv_logger_callback)
        model.save(model_path)
        env.save(vecnormalize_path)
        del model
    env.close()
    
    # Test the trained model
    eval_base_env = DummyVecEnv([lambda: make_env(render_mode="human")])
    env = VecNormalize.load(vecnormalize_path, eval_base_env)
    env.training = False
    #env.norm_reward =False
    model = algorithm.load(model_path, env=env)

    from sb3_contrib.common.recurrent.type_aliases import RNNStates

    for i in range(EVAL_EPISODES):
        obs = env.reset()
        tot_rew = 0.0
        episode_starts = np.ones((env.num_envs,), dtype=bool)

        # Initialize the actor and critic LSTM states for this episode.
        shape = model.policy.lstm_hidden_state_shape
        zero = th.zeros(
            (shape[0], env.num_envs, shape[2]),
            device=model.device,
        )
        lstm_states = RNNStates(
            pi=(zero, zero.clone()),
            vf=(zero.clone(), zero.clone()),
        )

        done = False
        while not done:
            obs_tensor, _ = model.policy.obs_to_tensor(obs)

            with th.no_grad():
                actions, values, _, lstm_states = model.policy(
                    obs_tensor,
                    lstm_states,
                    th.as_tensor(
                        episode_starts,
                        dtype=th.float32,
                        device=model.device,
                    ),
                    deterministic=True,
                )

            actions = actions.cpu().numpy()
            if model.policy.squash_output:
                actions = model.policy.unscale_action(actions)
            else:
                actions = np.clip(
                    actions, env.action_space.low, env.action_space.high
                )

            obs, rewards, dones, infos = env.step(actions)
            episode_starts = dones
            tot_rew += float(env.unnormalize_reward(rewards[0]))
            done = bool(dones[0])

            raw_value = env.unnormalize_reward(values.detach().cpu().numpy())
            print(f"critic value (raw reward scale): {raw_value.squeeze():.3f}")

        print(f"episode reward: {tot_rew}")
    env.close()

"""lstm_states = None
episode_starts = np.ones((env.num_envs,), dtype=bool)
for i in range(EVAL_EPISODES):
    done = False
    obs = env.reset()
    tot_rew = 0.0
    while not done:
        action, lstm_states = model.predict(obs,state=lstm_states,episode_start=episode_starts, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        episode_starts = dones
        tot_rew += float(rewards[0])
        done = bool(dones[0])
    print(tot_rew)
env.close()"""
    

#aprende a seguir os waypoints e a n sair do sector
params_0={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":0, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':256,
        'batch_size':64,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':None,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,
        'learning_rate':1e-3,
        'clip_range':0.2, #linear_schedule(0.2),
        'clip_range_vf':0.2, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':5e4}
#fine tune, n correu bem
params_0_1={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":0, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':1024,
        'batch_size':256,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,
        'learning_rate':5e-4,
        'clip_range':0.2, #linear_schedule(0.2),
        'clip_range_vf':0.2, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':2e4}

#adiciona 2 obs
params_2={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":2, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':4096,
        'batch_size':1024,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,
        'learning_rate':5e-4,
        'clip_range':0.2,
        'clip_range_vf':0.1, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':8e4}


#adiciona 5 obs
params_2_3={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':2048,
        'batch_size':1024,   #batch maior function melhor pq estamos a fine tune e a advantage e calculada por batch logo resultaria em gradientes com mais ruido
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,
        'learning_rate':5e-4,
        'clip_range':0.2, #linear_schedule(0.2),
        'clip_range_vf':0.1, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':5e4}

#increase negative reward drift since it doing turns and avoiding obs and gets positive reward
params_2_6={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':2048,
        'batch_size':1024,   #batch maior function melhor pq estamos a fine tune e a advantage e calculada por batch logo resultaria em gradientes com mais ruido
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.01,     #aumentar entropy dado que ele entra as vezes nos obstaculos e pode ser que ele tente outras acoes e veja q sao melhores. pq o critic esta bem mais negativo dentro dos obs, portanto esta certo
        'learning_rate':5e-4,
        'clip_range':0.2, 
        'clip_range_vf':0.1, 
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':15e4}

params_2_7={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':2048,
        'batch_size':1024,   #batch maior function melhor pq estamos a fine tune e a advantage e calculada por batch logo resultaria em gradientes com mais ruido
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,     #aumentar entropy dado que ele entra as vezes nos obstaculos e pode ser que ele tente outras acoes e veja q sao melhores. pq o critic esta bem mais negativo dentro dos obs, portanto esta certo
        'learning_rate':5e-4,
        'clip_range':0.05, 
        'clip_range_vf':0.2, 
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':15e4}

#adicionei o goal ao obs, e o timestep left pa diferenciar nos circulos, e no waypoint pus o nr do waypoint em vez de if is goal e diminui entropy dado q temos uma boa policy

#reason to consider vf_clip 0.1 on obstacles is because since the agents where trainned to follow the path it would be normal to go against the
#obstacles quite frequently, but we did not want the agent to forget that it needs to go to the goal by correcting the penalties for the obstacles
#and propagating that critic value over the temporal difference, since the previous states were still ok, it just could not get into the obstacle

#nao mt bom com obs de frente, situacao rara. no resto bastante bom
params_2_14={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':4096,
        'batch_size':1024,   #batch maior function melhor pq estamos a fine tune e a advantage e calculada por batch logo resultaria em gradientes com mais ruido
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,     #aumentar entropy dado que ele entra as vezes nos obstaculos e pode ser que ele tente outras acoes e veja q sao melhores. pq o critic esta bem mais negativo dentro dos obs, portanto esta certo
        'learning_rate':5e-4,
        'clip_range':0.05, 
        'clip_range_vf':0.2, 
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':15e4}

#needs better generalization, if this is not perfect then we have problems with more agents
params_2_21={'options':{"reach_reward": 10.0,"n_intruders":0,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':4096,
        'batch_size':1024,   #batch maior function melhor pq estamos a fine tune e a advantage e calculada por batch logo resultaria em gradientes com mais ruido
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,     #aumentar entropy dado que ele entra as vezes nos obstaculos e pode ser que ele tente outras acoes e veja q sao melhores. pq o critic esta bem mais negativo dentro dos obs, portanto esta certo
        'learning_rate':1e-4,
        'clip_range':0.05, 
        'clip_range_vf':0.2, 
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':15e4}


#adiciona 3 intruders mas agr esta sem obs
params_3={'options':{"reach_reward": 10.0,"n_intruders":3,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':4096,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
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
        'total_timesteps':20e4}


#adiciona 5 intruders mas agr esta sem obs
params_3_3={'options':{"reach_reward": 10.0,"n_intruders":5,"n_obstacles":5, "drift_penalty":-0.1, "smooth_penalty":-0.05},
        'n_steps':4096,   #ou seja esta a vr mais ou menos 10 episodios, mas cuidado com o nr de colisoes pode ser pouco
        'batch_size':1024,
        'n_epochs':5,
        'vf_coef':0.5,  # Reduced from 0.5 to balance actor vs critic
        'target_kl':0.01,  # Early-stopping safety net against divergence
        'max_grad_norm':0.5,
        'normalize_advantage':True,
        'ent_coef':0.001,
        'learning_rate':1e-4,
        'clip_range':0.05, #linear_schedule(0.2),
        'clip_range_vf':0.2, #linear_schedule(0.2),
        'policy_kwargs':dict(net_arch=dict(pi=[256, 256], vf=[256,256]),lstm_hidden_size=128,n_lstm_layers=1,),
        'total_timesteps':20e4}


env_name = 'CompetitionEnv-v2'

algorithm = RecurrentPPO


TRAIN = True
CLEAN_CRITIC = False  #deveria ser mts vezes false dado que nos temos o padinning e portanto o critic devia dar peso era as novas posicoes
LOAD = False
EVAL_EPISODES = 10
params_selected = params_2



#exp_name = ['exp15_0','exp15_1','exp16_2', 'exp16_2_3','exp16_2_4','exp16_2_5','exp16_2_6','exp16_2_7','exp16_2_8','exp16_2_9','exp16_2_11','exp16_2_12','exp16_2_13'] 
#params_selected = [params_0,params_0_1,params_2, params_2_3,params_2_3, params_2_3, params_2_6, params_2_7, params_2_7, params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7,params_2_7]
#noise = [False,False,False, False, False, False, False, False, False, False, False, False,False,False,False,False,False,False,False,False,False,False,False]

#nao mt bom com obstaculos de frente
#exp_name = ['exp16_2_13','exp16_2_14','exp16_2_15','exp16_2_16','exp16_2_17','exp16_2_18','exp16_2_19','exp16_2_20']
#params_selected = [params_2_7,params_2_14, params_2_14, params_2_14,params_2_14,params_2_14,params_2_14,params_2_14,params_2_14]
#noise = [False,False,False,False,False,False,False,False,False,False,False,False,False,False,False]

#exp_name = ['exp16_2_20','exp16_2_21','exp16_2_22','exp16_2_23','exp16_2_24'] 
#params_selected = [params_2_14,params_2_21, params_2_21, params_2_21,params_2_21,params_2_21,params_2_21,params_2_21,params_2_21]
#noise = [False,False,False,False,False,False,False,False,False,False,False,False,False,False,False]

exp_name = ['exp16_2_24','exp16_2_25','exp16_2_26','exp16_2_27','exp16_2_28','exp16_2_29','exp16_2_30','exp16_2_31'] #,'exp16_2_32','exp16_2_33','exp16_2_34','exp16_2_35','exp16_2_36','exp16_2_37','exp16_2_38','exp16_2_39','exp16_2_40','exp16_2_41','exp16_2_42','exp16_2_43','exp16_2_44']
params_selected = [ params_2_21, params_3, params_3, params_3,params_3,params_3,params_3,params_3,params_3, params_3,params_3,params_3,params_3,params_3,params_3,params_3,params_3,params_3,params_3,params_3]
noise = [False, False, False, False,False, False, False, False,False, False, False, False, False, False, False,False, False, False, False, False, False, False, False, False]
#1 esta bom

for i in range(6,len(exp_name)):
    CLEAN_CRITIC = False
    TRAIN = False
    if i == 0:
        prev_exp = None
        LOAD = False
    else:
        prev_exp = exp_name[i-1]
        LOAD = True
    log_dir = f'./logs/{env_name}/'
    file_name = f'{env_name}_{str(algorithm.__name__)}_{exp_name[i]}.csv'
    csv_logger_callback = logger.CSVLoggerCallback(log_dir, file_name)
    
    main(exp_name[i], prev_exp, params_selected[i], noisy=noise[i])
    LOAD = True
    print('-------------------')
    time.sleep(2)
