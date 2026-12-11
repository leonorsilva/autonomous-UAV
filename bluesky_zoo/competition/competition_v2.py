"""
Multi-agent competition environment: 2D navigation with conflict resolution
and static obstacle avoidance, as a PettingZoo ``ParallelEnv``.

Multi-agent version of ``bluesky_gym.envs.competition_env.CompetitionEnv``:
every aircraft is a controlled agent flying to its own goal waypoint by
changing heading and speed, while avoiding the other agents, static obstacles
(restricted areas / weather cells), and while staying inside the sector.
There are no scripted intruders. Each episode is a ``core.scenario.Scenario``:
pass one to the constructor (``scenario=``) for a fixed evaluation episode
(its ``intruder_routes`` must be empty), or leave it out to get seeded random
generation for training.

Agent lifecycle (PettingZoo Parallel API)
-----------------------------------------
An agent terminates when it reaches its goal waypoint: its final observation,
reward and info are returned in that step, after which it leaves
``self.agents`` and its aircraft is deleted from the simulation (so it stops
posing conflicts to the remaining agents). The episode ends when every agent
has terminated, or truncates for all remaining agents once the simulated time
reaches ``episode_time_limit``.

Customizing the MDP
-------------------
Same contract as the single-agent env: competitors design their own MDP by
overriding the three hooks (all take an aircraft id):

    * ``_get_obs(ac_id)``    — return the observation dict. If you change it,
      also rebuild the observation space in your subclass ``__init__``.
    * ``_get_reward(ac_id)`` — return the scalar reward. Does NOT affect the
      scored metrics or termination.
    * ``_get_action(ac_id, action)`` — map the action vector to BlueSky commands.

The scored metrics live in the per-agent ``info`` dicts and are produced by
``_update_metrics`` / ``_get_info``. Do NOT override those — they are the
fixed, objective competition score. Note that intrusions are recorded
symmetrically: one conflict between A and B counts as an event (and occupancy
time) in *both* agents' metrics — per-agent scoring, not a global conflict
count.

Episode length is measured in *simulated time*, not env steps: the episode
truncates when the shared clock reaches ``episode_time_limit`` seconds, and
metric sampling is fixed to the 1-second simulation step. A competitor can
therefore change ``action_frequency`` freely without changing either the
scoring resolution or the simulated-time budget of an episode.

Limitations
-----------
BlueSky is a process-global singleton, so only one BlueSky-backed environment
instance can be active per process. Tools that interleave two instances
(e.g. ``pettingzoo.test.parallel_seed_test``) do not work with this env.
"""

import numpy as np
import bluesky as bs
import bluesky_gym.envs.common.functions as fn

import math
from shapely import box, covers, intersects

from shapely.geometry import LineString, Point, Polygon

from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from core.tools import kwikqdrdist
from core.scenario import ScenarioGenerator, agent_callsigns
from core.observations import (
    WaypointObservation2, OwnAirspeedObservation, IntruderObservation2,
    ObstacleObservation3, SectorBoundaryObservation2, GoalObservation
)
from bluesky_zoo.competition_v0 import CompetitionZooEnv
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label


from core.actions import HeadingAction, SpeedAction, combine_action_spaces
from core.rendering import (
    PygameCanvas, TopDownProjection,
    draw_intruder, draw_polygon, draw_waypoint, draw_line,
    BRIGHT_GREEN, SLATE_GRAY, LIGHT_GRAY, BLACK,
)

NM2KM = 1.852


class CompetitionZooEnv_v2(CompetitionZooEnv):
    """Multi-agent RL competition environment (see module docstring)."""

    metadata = {"name": "competition_v0", "render_modes": ["human", "rgb_array"], "render_fps": 120}

    def __init__(self, render_mode=None, scenario=None,
                 n_agents=10, n_obstacles=5, max_obstacles=5,
                 # MDP tuning (competitor-facing)
                 d_heading=45.0, d_speed=20 / 3, action_frequency=10,
                 reach_reward=1.0, drift_penalty=-0.01, intrusion_penalty=-1.0,
                 restricted_area_penalty=-1.0, sector_exit_penalty=-1.0,
                 smooth_penalty = -0.05,
                 # scenario / scoring parameters (fixed for the competition)
                 episode_time_limit=3000.0,    # simulated seconds
                 intrusion_distance=5.0,       # NM
                 distance_margin=5.0,          # km, waypoint capture radius
                 ac_spd=150.0, altitude=350, center=(52.0, 4.0)):
        assert action_frequency >= 1, "action_frequency must be a positive integer"

        super().__init__(render_mode=render_mode, scenario=scenario, n_agents=n_agents, n_obstacles=n_obstacles, d_heading=d_heading, d_speed=d_speed, action_frequency=action_frequency, reach_reward=reach_reward, drift_penalty=drift_penalty, intrusion_penalty=intrusion_penalty, restricted_area_penalty=restricted_area_penalty, sector_exit_penalty=sector_exit_penalty, episode_time_limit=episode_time_limit, intrusion_distance=intrusion_distance, distance_margin=distance_margin, ac_spd=ac_spd, altitude=altitude, center=center)
        self.max_obstacles = max_obstacles
        self.agent_global_path = {}
        self.agent_global_bottle = {}
        self.agent_global_bottlemask = {}
        self.agent_global_path_index = {}
        self._inside_obstacle={}
        self.reward_nxt_waypoint={}

        self.smooth_penalty = smooth_penalty
        
        # --- observation components (simple base MDP) ---
        self.waypoint_obs = WaypointObservation2(n=1, distance_norm=170.0)
        self.goal_obs = GoalObservation(n=1, distance_norm=170.0)
        self.airspeed_obs = OwnAirspeedObservation(spd_mean=ac_spd, spd_std=20.0)
        self.intruder_obs = IntruderObservation2(n=10, stack=4, sort_by="distance", frame="body")
        self.obstacle_obs = ObstacleObservation3(n=20, distance_norm=170.0)
        self.sector_obs = SectorBoundaryObservation2(n=12, distance_norm=170.0)

        # spaces are homogeneous: one space object shared by all agents
        observation_space = spaces.Dict({
            **self.airspeed_obs.space(),
            **self.waypoint_obs.space(),
            **self.goal_obs.space(),
            **self.intruder_obs.space(),
            **self.obstacle_obs.space(),
            **self.sector_obs.space(),
        })

        self.observation_spaces = {a: observation_space for a in self.possible_agents}

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.prev_action = None
        self.intruder_obs = IntruderObservation2(n=10, stack=4, sort_by="distance", frame="body", agents=[spec.ac_id for spec in self.scenario.agents])

        spec = self.scenario.agents[0]

        self.obstacle_list = []
        for i, obs in enumerate(self.scenario.obstacles):

            list_aux =  np.array([c for v in obs.vertices for c in v])
            self.obstacle_list.append(list_aux.reshape(-1, 2))

        observations = {}
        infos = {}
        self._build_grid(self.scenario.sector, self._obstacle_area_names, resolution=0.05)
        for spec in self.scenario.agents:

            self.agent_global_path[spec.ac_id], self.agent_global_bottle[spec.ac_id], self.agent_global_bottlemask[spec.ac_id] = self._generate_agent_optimal_route(spec.start, self._goal[spec.ac_id], resolution=0.05)
            self.agent_global_path_index[spec.ac_id] = 0
            self.reward_nxt_waypoint[spec.ac_id] = 0
            #print(self.agent_global_path)

        for spec in self.scenario.agents:
            observations[spec.ac_id] = self._get_obs(spec.ac_id, self.prev_action) 
            infos[spec.ac_id] = self._get_info(spec.ac_id) 

        if self.render_mode == "human":
            self._render_frame()

        return observations, infos

    # ------------------------------------------------------------------- step
    def step(self, actions):
        step_agents = list(self.agents)   # output dicts cover exactly these agents
        observations, rewards, terminations, truncations, infos = {}, {}, {}, {}, {}

        for agent in step_agents:
            self._get_action(agent, actions[agent])
        for agent in step_agents:
            self._reward_baseline[agent] = dict(self.metrics[agent])

        # fixed-length loop: remaining agents get their full sim seconds even
        # when others reach their goal mid-step
        
        for _ in range(self.action_frequency):
            if not self.agents:
                break
            bs.sim.step()
            self.sim_time += self.sim_dt
            for agent in self.agents:
                self._update_metrics(agent)   # every sim step (fixed 1 s DT)

            reached = [a for a in self.agents if self._waypoint_reached[a]]
            # snapshot final obs/reward/info while the aircraft still exist
            for agent in reached:
                observations[agent] = self._get_obs(agent,actions)
                reward = self._get_reward(agent,actions[agent])
                self.metrics[agent]["total_reward"] += reward
                rewards[agent] = reward
                terminations[agent] = True
                truncations[agent] = False
                infos[agent] = self._get_info(agent)
            # then delete: every delete shifts the traf arrays, so a fresh
            # id2idx per aircraft is required
            for agent in reached:
                idx = bs.traf.id2idx(agent)
                if idx >= 0:
                    bs.traf.delete(idx)
                self.agents.remove(agent)

            if self.render_mode == "human":
                self._render_frame()

        truncate_all = self.sim_time >= self.episode_time_limit

        #esta a ser td calculado para onde eles querem ir e n onde estao, mas pode ser o rnn trate dissso
        
        for agent in self.agents:
            observations[agent] = self._get_obs(agent,actions)
            reward = self._get_reward(agent,actions[agent])
            self.metrics[agent]["total_reward"] += reward
            rewards[agent] = reward
            terminations[agent] = False
            truncations[agent] = truncate_all
            infos[agent] = self._get_info(agent)
        if truncate_all:
            self.agents = []

        self.prev_action = actions

        return observations, rewards, terminations, truncations, infos

    # -------------------------------------------------------------- MDP hooks
    def _get_obs(self, ac_id,actions):
        inside = not self._outside_sector[ac_id]
        inside_obs = self._inside_obstacle[ac_id]

        idx = bs.traf.id2idx(ac_id)
        lat, lon = bs.traf.lat[idx], bs.traf.lon[idx]

        cell = self.coord_to_grid([lat,lon], 0.05)

        next_waypoint = self.next_waypoint(ac_id)

        dic_agent={}
        
        for i, agent in enumerate(self.agents):
            #transversability, masks, agent.id, is_goal, waypoint[agent], transversability position, masks position
            dic_agent[i] = [self.agent_global_bottle[agent][self.agent_global_path_index[agent]], 
                            self.agent_global_bottlemask[agent][self.agent_global_path_index[agent]], 
                            agent, 
                            (len(self.agent_global_path[agent])-self.agent_global_path_index[agent])==1, 
                            self.agent_global_path[agent][self.agent_global_path_index[agent]],
                            self.clearance[cell[0],cell[1]],
                            self.bottleneck_labels[cell[0],cell[1]]]

        
        return {
            **self.airspeed_obs.observe(ac_id),
            **self.waypoint_obs.observe(ac_id, [next_waypoint[0]], [next_waypoint[1]], is_goal=len(self.agent_global_path[ac_id])-self.agent_global_path_index[ac_id]),
            **self.goal_obs.observe(ac_id, self.agent_global_path[ac_id][-1][0], self.agent_global_path[ac_id][-1][1], dist=(self.metrics[ac_id]["flight_time"] / self.episode_time_limit)),
            **self.intruder_obs.observe(ac_id, actions, dic_agent),
            #**self.obstacle_obs.observe(ac_id, self.obstacle_centre_lat,
            #                            self.obstacle_centre_lon, self.obstacle_radius),
            **self.obstacle_obs.observe(ac_id, self.scenario.obstacles, inside_obs),
            **self.sector_obs.observe(ac_id, self.scenario.sector, inside),
        }


    def _get_reward(self, ac_id, action):
        """Simple base reward, computed from the metric deltas over this env step
        (so it is action-frequency invariant) plus the current drift to the goal.
        Reads only committed sim/metric state, never state produced by _get_obs."""
        m = self.metrics[ac_id]
        base = self._reward_baseline[ac_id]
        ac_idx = bs.traf.id2idx(ac_id)
        goal_lat, goal_lon = self._goal[ac_id]

        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], goal_lat, goal_lon)
        drift = abs(np.deg2rad(fn.bound_angle_positive_negative_180(bs.traf.hdg[ac_idx] - qdr)))

        reached = m["waypoint_reached"] - base["waypoint_reached"]
        d_intrusion = m["intrusion_time"] - base["intrusion_time"]
        d_restricted = m["time_in_restricted_area"] - base["time_in_restricted_area"]
        d_outside = m["time_outside_sector"] - base["time_outside_sector"]
        
        unfinished = 0 
        if m["flight_time"] >= self.episode_time_limit and not reached:
            #not super harsh since sometimes there is no solution
            unfinished = -20
            print('n acabou')

        return (self.reach_reward * reached
                #+ self.drift_penalty * drift
                + unfinished
                + self.intrusion_penalty * d_intrusion
                + self.restricted_area_penalty * d_restricted
                + self.sector_exit_penalty * d_outside
                #+ self.reward_nxt_waypoint[ac_id]
                + self.drift_penalty * action[0]**2
                + ((self.smooth_penalty * (( action - self.prev_action[ac_id])[1])**2) if self.prev_action is not None else 0))

    def next_waypoint(self, ac_id):
        idx = bs.traf.id2idx(ac_id)
        lat, lon = bs.traf.lat[idx], bs.traf.lon[idx]
        #nao sei se isto funciona com mais do que 1 agent
        self.reward_nxt_waypoint[ac_id] = 0

        if self.agent_global_path_index[ac_id] >= len(self.agent_global_path[ac_id]) - 1:
            return self.agent_global_path[ac_id][-1]
        if abs(lat - self.agent_global_path[ac_id][self.agent_global_path_index[ac_id]][0]) < 0.25 and abs(lon - self.agent_global_path[ac_id][self.agent_global_path_index[ac_id]][1]) < 0.25:
            self.agent_global_path_index[ac_id] += 1
            self.reward_nxt_waypoint[ac_id] += 0.5
        return self.agent_global_path[ac_id][self.agent_global_path_index[ac_id]]

    # ---------------------------------------------------------- scoring layer
    def _init_metrics(self, ac_id):
        self.metrics[ac_id] = {
            "total_reward": 0.0,
            "flight_time": 0.0,
            "waypoint_reached": 0,
            "intrusion_events": 0,
            "intrusion_time": 0.0,
            "sector_exit_events": 0,
            "time_outside_sector": 0.0,
            "restricted_area_events": 0,
            "time_in_restricted_area": 0.0,
        }
        self._in_intrusion_with[ac_id] = set()
        self._obstacles_occupied[ac_id] = set()
        self._inside_obstacle[ac_id] = [0]*self.max_obstacles
        self._outside_sector[ac_id] = False
        self._waypoint_reached[ac_id] = False

    def _update_metrics(self, ac_id, dt=None):
        """Objective, competition-scored metrics. Called on every simulation
        step (fixed 1 s sampling, independent of action_frequency); never called
        from the reward. Uses the deterministic core.tools.kwikqdrdist copy.
        Intrusions are recorded in each participant's own metrics (symmetric)."""
        if dt is None:
            dt = self.sim_dt
        idx = bs.traf.id2idx(ac_id)
        lat, lon, alt = bs.traf.lat[idx], bs.traf.lon[idx], bs.traf.alt[idx]
        m = self.metrics[ac_id]
        m["flight_time"] += dt

        # intrusions with the other live agents (rising-edge events + occupancy time)
        now_intr = set()
        for other in self.agents:
            if other == ac_id:
                continue
            j = bs.traf.id2idx(other)
            if j < 0:
                continue
            _, d_nm = kwikqdrdist(lat, lon, bs.traf.lat[j], bs.traf.lon[j])
            if d_nm < self.intrusion_distance:
                now_intr.add(other)
        m["intrusion_events"] += len(now_intr - self._in_intrusion_with[ac_id])
        m["intrusion_time"] += len(now_intr) * dt
        self._in_intrusion_with[ac_id] = now_intr

        # restricted-area entries
        now_obs = set()
        self._inside_obstacle[ac_id] = [0]*self.max_obstacles
        for i,name in enumerate(self._obstacle_area_names):
            if self._check_inside(name, lat, lon, alt):
                now_obs.add(name)
                self._inside_obstacle[ac_id][i] = 1
        m["restricted_area_events"] += len(now_obs - self._obstacles_occupied[ac_id])
        if now_obs:
            m["time_in_restricted_area"] += dt
        self._obstacles_occupied[ac_id] = now_obs

        # sector exit
        outside = not self._check_inside("sector", lat, lon, alt)
        if outside and not self._outside_sector[ac_id]:
            m["sector_exit_events"] += 1
        if outside:
            m["time_outside_sector"] += dt
        self._outside_sector[ac_id] = outside

        # waypoint capture (the only terminal condition)
        goal_lat, goal_lon = self._goal[ac_id]
        _, d_goal_nm = kwikqdrdist(lat, lon, goal_lat, goal_lon)
        if d_goal_nm * NM2KM < self.distance_margin and not self._waypoint_reached[ac_id]:
            self._waypoint_reached[ac_id] = True
            m["waypoint_reached"] = 1


    def _build_grid(
        self, sector_poly, obstacle_names, resolution=1.0
    ):
        """Generates an optimal A* path for the RL agent from start to goal,

        avoiding obstacle polygons within the sector. A grid cell is blocked
        unless the sector covers the full cell, or if it intersects an obstacle.
        """
        # 1. Get the bounding box of the sector to create a grid
        self.minx = min(point[0] for point in sector_poly)
        self.miny = min(point[1] for point in sector_poly)
        self.maxx = max(point[0] for point in sector_poly)
        self.maxy = max(point[1] for point in sector_poly)

        self.width = int(math.ceil((self.maxx - self.minx) / resolution))
        self.height = int(math.ceil((self.maxy - self.miny) / resolution))

        

        # 2. Build the occupancy grid (0 = free, 1 = obstacle or outside sector)
        grid_x, grid_y = np.meshgrid(np.arange(self.width), np.arange(self.height), indexing="ij")
        cell_min_x = self.minx + grid_x * resolution
        cell_min_y = self.miny + grid_y * resolution
        cells = box(
            cell_min_x,
            cell_min_y,
            cell_min_x + resolution,
            cell_min_y + resolution,
        )

        sector_geometry = Polygon(sector_poly)
        obstacle_geometries = [
            Polygon(vertices) for vertices in self.obstacle_list[:len(obstacle_names)]
        ]
        blocked = np.logical_not(covers(sector_geometry, cells))
        for obstacle_geometry in obstacle_geometries:
            blocked |= intersects(obstacle_geometry, cells)
        self.grid = blocked.astype(np.uint8)

        self.clearance = distance_transform_edt(self.grid == 0)
        self.bottleneck_mask = (self.grid == 0) & (self.clearance <= 1.5)
        self.bottleneck_labels, _ = label(
            self.bottleneck_mask,
            structure=np.ones((3, 3), dtype=np.uint8),
        )
        """with np.printoptions(threshold=np.inf, linewidth=200):
            np.savetxt("grid.txt", self.grid, fmt="%d")
            np.savetxt("clearance.txt", self.clearance, fmt="%d")
            np.savetxt("bottleneck_mask.txt", self.bottleneck_mask, fmt="%d")
            np.savetxt("bottleneck_labels.txt", self.bottleneck_labels, fmt="%d")
            print(a)"""


    def _generate_agent_optimal_route(
        self, start, goal, resolution=1.0
    ):

        # 3. Run A* on the grid
        start_cell = self.coord_to_grid(start,resolution)
        goal_cell = self.coord_to_grid(goal,resolution)

        grid_path = self._run_astar(start_cell, goal_cell, self.grid)

        if not grid_path:
            # Fallback: if A* fails, return straight line from start to goal
            bottleneck =  [self.clearance[start_cell[0], start_cell[1]], self.clearance[goal_cell[0], goal_cell[1]]]
            bottleneck_labels = [self.bottleneck_labels[start_cell[0], start_cell[1]], self.bottleneck_labels[goal_cell[0], goal_cell[1]]]
            return [start, goal], bottleneck, bottleneck_labels

        bottleneck =[]
        bottleneck_labels =[]
        for point in grid_path:
            bottleneck =  bottleneck + [self.clearance[point[0], point[1]]]
            bottleneck_labels =  bottleneck_labels + [self.bottleneck_labels[point[0], point[1]]]
        goal_cell = self.coord_to_grid(goal, resolution)
        bottleneck = bottleneck + [self.clearance[goal_cell[0], goal_cell[1]]]
        bottleneck_labels = bottleneck_labels + [self.bottleneck_labels[goal_cell[0], goal_cell[1]]]

        # 4. Convert grid path back to real-world coordinates
        optimal_waypoints = [self.grid_to_coord(cell,resolution) for cell in grid_path]
        optimal_waypoints = optimal_waypoints[::2]
        optimal_waypoints.append(goal)  # Ensure the goal is included as the last waypoint
        # print("Optimal waypoints (lat, lon):")
        # print(optimal_waypoints)
        # print(self.goal_lat, self.goal_lon)
        #del grid_path
        #del grid
        #del sector_geometry
        #del obstacle_geometries
        return optimal_waypoints, bottleneck, bottleneck_labels   


    def _run_astar(self, start, goal, grid):
        """Helper A* search implementation (using 8-directional movement)"""
        import heapq

        rows, cols = grid.shape
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: abs(start[0] - goal[0]) + abs(start[1] - goal[1])}
        open_set_hash = {start}

        while open_set:
            current = heapq.heappop(open_set)[1]
            open_set_hash.remove(current)

            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]

            # 8-directional movement for smoother agent paths
            neighbors = [
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            ]
            for dx, dy in neighbors:
                neighbor = (current[0] + dx, current[1] + dy)
                if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols:
                    if grid[neighbor[0]][neighbor[1]] == 1:
                        continue
                    # Diagonal movement costs slightly more (sqrt(2) approx 1.414)
                    move_cost = 1.414 if dx != 0 and dy != 0 else 1.0
                    tentative_g = g_score[current] + move_cost

                    if tentative_g < g_score.get(neighbor, float("inf")):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        h = abs(neighbor[0] - goal[0]) + abs(neighbor[1] - goal[1])
                        f_score[neighbor] = tentative_g + h
                        if neighbor not in open_set_hash:
                            heapq.heappush(open_set, (f_score[neighbor], neighbor))
                            open_set_hash.add(neighbor)
        return None

    # Helper functions to convert between (x, y) coordinates and grid (row, col)
    def coord_to_grid(self, pt,resolution):
        c = int((pt[0] - self.minx) / resolution)
        r = int((pt[1] - self.miny) / resolution)
        return (
            max(0, min(c, self.width - 1)),
            max(0, min(r, self.height - 1)),
        )

    def grid_to_coord(self, cell,resolution):
        c,r = cell
        #+0.5 so it is the middle
        x = self.minx + (c + 0.5) * resolution
        y = self.miny + (r + 0.5) * resolution
        return (x, y)