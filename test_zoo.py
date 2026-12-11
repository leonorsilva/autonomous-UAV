"""
Manual test for the multi-agent competition environment.

Runs a few episodes with human rendering and neutral (fly-straight) actions
for every agent, printing each agent's objective scoring metrics as it leaves
the episode. Not an automated test — a quick visual/behavioural check.
"""

import numpy as np
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from bluesky_gym.utils import logger
from bluesky_zoo.competition_v0 import  CompetitionZooEnv_v2
from train_zoo import FlattenObs

env_name = 'CompetitionEnv-v2'
algorithm = RecurrentPPO
exp_name = 'exp16_2_29'
log_dir = f'./logs/{env_name}/'
file_name = f'{env_name}_{str(algorithm.__name__)}_{exp_name}.csv'
csv_logger_callback = logger.CSVLoggerCallback(log_dir, file_name)
model_dir = f"models/{env_name}/{env_name}_{str(algorithm.__name__)}"
model_path = f"{model_dir}/model_{exp_name}"
vecnormalize_path = f"{model_dir}/norm_{exp_name}"



env = FlattenObs(CompetitionZooEnv_v2(render_mode="human", n_agents=3))   # competition config

model = algorithm.load(model_path)


n_eps = 3
for i in range(n_eps):
    observations, infos = env.reset(seed=i)

    starts = {agent: True for agent in env.agents}
    
    lstm_states = {agent: None for agent in env.agents}

    while env.agents:
        actions = {}
        for agent in list(env.agents):
            #obs = spaces.flatten(env.observation_space(agent), observations[agent])
            action, lstm_states[agent] = model.predict(
                observations[agent],
                state=lstm_states[agent],
                episode_start=np.array([starts[agent]], dtype=bool),
                deterministic=True,
            )
            actions[agent] = action

        observations, rewards, terminations, truncations, infos = env.step(actions)
        for agent in sorted(infos):
            starts[agent] = (terminations[agent] or truncations[agent])
            if terminations[agent] or truncations[agent]:
                print(f"episode {i} {agent}: terminated={terminations[agent]} "
                    f"truncated={truncations[agent]} info={infos[agent]}")
        if all(terminations.values()) or all(truncations.values()):
            print('-----------------------')
env.close()
