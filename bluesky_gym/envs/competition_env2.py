"""
Competition environment: 2D navigation with conflict resolution and static
obstacle avoidance.

The agent must fly to a goal waypoint by changing heading and speed while
avoiding intruder aircraft (which follow fixed pre-planned routes), static
obstacles (restricted areas / weather cells), and while staying inside the
sector. Each episode is a ``core.scenario.Scenario``: pass one to the
constructor (``scenario=``) for a fixed evaluation episode, or leave it out to
get seeded random generation for training.

Customizing the MDP
-------------------
This env ships a deliberately simple base MDP. Competitors design their own by
overriding the three MDP hooks (all take an aircraft id, so the same code is
reusable in a future multi-agent version):

    * ``_get_obs(ac_id)``    — return the observation dict. If you change it,
      also rebuild ``self.observation_space`` in your subclass ``__init__``.
    * ``_get_reward(ac_id)`` — return the scalar reward. Does NOT affect the
      scored metrics or termination.
    * ``_get_action(ac_id, action)`` — map the action vector to BlueSky commands.

Example (subclass)::

    class MyEnv(CompetitionEnv):
        def _get_reward(self, ac_id):
            return -0.001  # your reward shaping

Or via a standard gymnasium wrapper::

    env = gym.wrappers.TransformReward(gym.make("CompetitionEnv-v0"), lambda r: r)

The scored metrics live in ``info`` and are produced by ``_update_metrics`` /
``_get_info``. Do NOT override those — they are the fixed, objective competition
score. Constructor keyword arguments (``d_heading``, ``d_speed``,
``action_frequency``, the reward weights) are the no-code tuning path.

Episode length is measured in *simulated time*, not env steps: the env
truncates when ``flight_time`` reaches ``episode_time_limit`` seconds. Metric
sampling is likewise fixed to the 1-second simulation step. Together this means
a competitor can change ``action_frequency`` freely without changing either the
scoring resolution or the simulated-time budget of an episode — so there is no
``max_episode_steps`` TimeLimit wrapper on this env.
"""
import math
import time
import numpy as np
from shapely import box, covers, intersects

from shapely.geometry import LineString, Point, Polygon
from shapely import predicates
import bluesky as bs
import bluesky_gym.envs.common.functions as fn

import gymnasium as gym
from gymnasium import spaces

from bluesky_gym.envs.competition_env import CompetitionEnv

from core.tools import kwikqdrdist
from core.scenario import ScenarioGenerator
from core.observations import (
    WaypointObservation2, OwnAirspeedObservation, IntruderObservation3,
    ObstacleObservation3, SectorBoundaryObservation2, GoalObservation
)

from core.rendering import (
    PygameCanvas, TopDownProjection,
    draw_aircraft, draw_intruder, draw_polygon, draw_waypoint, draw_line,
    BRIGHT_GREEN, RED_ORANGE, SLATE_GRAY, LIGHT_GRAY,
)

NM2KM = 1.852


class CompetitionEnv2(CompetitionEnv):
    """RL competition environment (see module docstring)."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 120}

    # Render option: draw the intruder route polylines.
    DRAW_ROUTES = True

    def __init__(self, render_mode=None, scenario=None,
                 n_intruders=10, n_obstacles=5, max_obstacles=5,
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

        super().__init__(render_mode=render_mode, scenario=scenario, n_intruders=n_intruders, n_obstacles=n_obstacles, d_heading=d_heading, d_speed=d_speed, action_frequency=action_frequency, reach_reward=reach_reward, drift_penalty=drift_penalty, intrusion_penalty=intrusion_penalty, restricted_area_penalty=restricted_area_penalty, sector_exit_penalty=sector_exit_penalty, episode_time_limit=episode_time_limit, intrusion_distance=intrusion_distance, distance_margin=distance_margin, ac_spd=ac_spd, altitude=altitude, center=center)
        self.max_obstacles = max_obstacles
        self.agent_global_path = []
        self.agent_global_path_index = 0

        self.smooth_penalty = smooth_penalty

        # --- observation components (simple base MDP) ---
        self.waypoint_obs = WaypointObservation2(n=1, distance_norm=170.0)
        self.goal_obs = GoalObservation(n=1, distance_norm=170.0)
        self.airspeed_obs = OwnAirspeedObservation(spd_mean=ac_spd, spd_std=20.0)
        self.intruder_obs = IntruderObservation3(n=10, stack=4, sort_by="distance", frame="body")
        self.obstacle_obs = ObstacleObservation3(n=20, distance_norm=170.0)
        #ObstacleObservation3(n=n_obstacles, distance_norm=170.0, radius_norm=float(np.sqrt(1000.0 / np.pi)))
        self.sector_obs = SectorBoundaryObservation2(n=12, distance_norm=170.0)

        self.observation_space = spaces.Dict({
            **self.airspeed_obs.space(),
            **self.waypoint_obs.space(),
            **self.goal_obs.space(),
            **self.intruder_obs.space(),
            **self.obstacle_obs.space(),
            **self.sector_obs.space(),
        })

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
        self._intruders_in_intrusion = set()
        self._obstacles_occupied = set()
        self._inside_obstacle = [0]*self.max_obstacles
        self._outside_sector = False
        self._waypoint_reached = False

    def step(self, action):
        self._get_action(self.agent, action)
        self._reward_baseline = dict(self.metrics[self.agent])

        for _ in range(self.action_frequency):
            bs.sim.step()
            self._update_metrics(self.agent)   # every sim step (fixed 1 s DT)
            if self.render_mode == "human":
                self._render_frame()
            if self._waypoint_reached:
                break

        observation = self._get_obs(self.agent)
        reward = self._get_reward(self.agent,action)
        self.metrics[self.agent]["total_reward"] += reward
        terminated = self._waypoint_reached
        truncated = self.metrics[self.agent]["flight_time"] >= self.episode_time_limit
        info = self._get_info(self.agent)
        self.prev_action = action

        return observation, reward, terminated, truncated, info

    def _update_metrics(self, ac_id, dt=None):
        """Objective, competition-scored metrics. Called on every simulation
        step (fixed 1 s sampling, independent of action_frequency); never called
        from the reward. Uses the deterministic core.tools.kwikqdrdist copy."""
        if dt is None:
            dt = self.sim_dt
        idx = bs.traf.id2idx(ac_id)
        lat, lon, alt = bs.traf.lat[idx], bs.traf.lon[idx], bs.traf.alt[idx]
        m = self.metrics[ac_id]
        m["flight_time"] += dt

        # intrusions with other aircraft (rising-edge events + occupancy time)
        now_intr = set()
        for int_id in self.intruder_ids:
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue
            _, d_nm = kwikqdrdist(lat, lon, bs.traf.lat[j], bs.traf.lon[j])
            if d_nm < self.intrusion_distance:
                now_intr.add(int_id)
        m["intrusion_events"] += len(now_intr - self._intruders_in_intrusion)
        m["intrusion_time"] += len(now_intr) * dt
        self._intruders_in_intrusion = now_intr

        # restricted-area entries
        now_obs = set()
        self._inside_obstacle = [0]*self.max_obstacles
        for i, name in enumerate(self._obstacle_area_names):
            if self._check_inside(name, lat, lon, alt):
                now_obs.add(name)
                self._inside_obstacle[i] = 1
        m["restricted_area_events"] += len(now_obs - self._obstacles_occupied)
        if now_obs:
            m["time_in_restricted_area"] += dt
        self._obstacles_occupied = now_obs

        # sector exit
        outside = not self._check_inside("sector", lat, lon, alt)
        if outside and not self._outside_sector:
            m["sector_exit_events"] += 1
        if outside:
            m["time_outside_sector"] += dt
        self._outside_sector = outside

        # waypoint capture (the only terminal condition)
        _, d_goal_nm = kwikqdrdist(lat, lon, self.goal_lat, self.goal_lon)
        if d_goal_nm * NM2KM < self.distance_margin and not self._waypoint_reached:
            self._waypoint_reached = True
            m["waypoint_reached"] = 1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.prev_action = None


        spec = self.scenario.agents[0]

        self.obstacle_list = []
        for i, obs in enumerate(self.scenario.obstacles):

            list_aux =  np.array([c for v in obs.vertices for c in v])
            self.obstacle_list.append(list_aux.reshape(-1, 2))

        self.agent_global_path = self._generate_agent_optimal_route(self.scenario.sector, self._obstacle_area_names, spec.start, spec.goal, resolution=0.05)
        self.agent_global_path_index = 0
        #print(self.agent_global_path)

        observation = self._get_obs(self.agent)
        info = self._get_info(self.agent)


        return observation, info

    def _get_reward(self, ac_id,action):
        """Simple base reward, computed from the metric deltas over this env step
        (so it is action-frequency invariant) plus the current drift to the goal.
        Reads only committed sim/metric state, never state produced by _get_obs."""
        m = self.metrics[ac_id]
        base = self._reward_baseline
        ac_idx = bs.traf.id2idx(ac_id)

        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], self.goal_lat, self.goal_lon)
        drift = abs(np.deg2rad(fn.bound_angle_positive_negative_180(bs.traf.hdg[ac_idx] - qdr)))

        reached = m["waypoint_reached"] - base["waypoint_reached"]
        d_intrusion = m["intrusion_time"] - base["intrusion_time"]
        d_restricted = m["time_in_restricted_area"] - base["time_in_restricted_area"]
        d_outside = m["time_outside_sector"] - base["time_outside_sector"]
        #print('reward ',self.restricted_area_penalty * d_restricted)
        unfinished = 0 
        if m["flight_time"] >= self.episode_time_limit and not reached:
            #not super harsh since sometimes there is no solution
            unfinished = -20

        #mudar o next waypoint reward
        return (self.reach_reward * reached
                #+ self.drift_penalty * drift
                + unfinished
                + self.intrusion_penalty * d_intrusion
                + self.restricted_area_penalty * d_restricted  #**2     
                + self.sector_exit_penalty * d_outside 
                + self.reward_nxt_waypoint
                + self.drift_penalty * action[0]**2
                + (sum(self.smooth_penalty * ( action - self.prev_action)**2) if self.prev_action is not None else 0))


    def next_waypoint(self, ac_id):
        idx = bs.traf.id2idx(ac_id)
        lat, lon = bs.traf.lat[idx], bs.traf.lon[idx]
        #nao sei se isto funciona com mais do que 1 agent
        self.reward_nxt_waypoint = 0

        if self.agent_global_path_index >= len(self.agent_global_path) - 1:
            return self.agent_global_path[-1]
        if abs(lat - self.agent_global_path[self.agent_global_path_index][0]) < 0.25 and abs(lon - self.agent_global_path[self.agent_global_path_index][1]) < 0.25:
            self.agent_global_path_index += 1
            self.reward_nxt_waypoint += 0.5
        return self.agent_global_path[self.agent_global_path_index]


    # -------------------------------------------------------------- MDP hooks
    def _get_obs(self, ac_id):
        inside = not self._outside_sector
        inside_obs = self._inside_obstacle

        """ obstacle_obs_list = {}
        for i in range(self.n_obstacles):
            obstacle_obs_list = {
                **obstacle_obs_list,
                **self.obstacle_obs.observe(
                    ac_id, self.scenario.obstacles[i].vertices, self._inside_obstacle[i], name=f"_{i}"
                )
            } """ 
        next_waypoint = self.next_waypoint(ac_id)
        #self.obstacle_obs.observe(ac_id, self.scenario.obstacles, inside_obs)['obstacle_sin_bearing']
        #print(self.waypoint_obs.observe(ac_id, [next_waypoint[0]], [next_waypoint[1]], is_goal=self.agent_global_path_index >= len(self.agent_global_path) - 1))
        #print(self.obstacle_obs.observe(ac_id, self.scenario.obstacles, inside_obs))

        return {
            **self.airspeed_obs.observe(ac_id),
            **self.waypoint_obs.observe(ac_id, [next_waypoint[0]], [next_waypoint[1]], is_goal=len(self.agent_global_path)-self.agent_global_path_index),
            **self.goal_obs.observe(ac_id, self.agent_global_path[-1][0], self.agent_global_path[-1][1], dist=(self.metrics[self.agent]["flight_time"] / self.episode_time_limit)),
            **self.intruder_obs.observe(ac_id),
            #**self.obstacle_obs.observe(ac_id, self.obstacle_centre_lat,
            #                            self.obstacle_centre_lon, self.obstacle_radius),
            **self.obstacle_obs.observe(ac_id, self.scenario.obstacles, inside_obs),
            **self.sector_obs.observe(ac_id, self.scenario.sector, inside),
        }

    def _generate_agent_optimal_route(
        self, sector_poly, obstacle_names, start, goal, resolution=1.0
    ):
        """Generates an optimal A* path for the RL agent from start to goal,

        avoiding obstacle polygons within the sector. A grid cell is blocked
        unless the sector covers the full cell, or if it intersects an obstacle.
        """
        # 1. Get the bounding box of the sector to create a grid
        minx = min(point[0] for point in sector_poly)
        miny = min(point[1] for point in sector_poly)
        maxx = max(point[0] for point in sector_poly)
        maxy = max(point[1] for point in sector_poly)

        width = int(math.ceil((maxx - minx) / resolution))
        height = int(math.ceil((maxy - miny) / resolution))

        # Helper functions to convert between (x, y) coordinates and grid (row, col)
        def coord_to_grid(pt):
            c = int((pt[0] - minx) / resolution)
            r = int((pt[1] - miny) / resolution)
            return (
                max(0, min(c, width - 1)),
                max(0, min(r, height - 1)),
            )

        def grid_to_coord(cell):
            c,r = cell
            #+0.5 so it is the middle
            x = minx + (c + 0.5) * resolution
            y = miny + (r + 0.5) * resolution
            return (x, y)

        # 2. Build the occupancy grid (0 = free, 1 = obstacle or outside sector)
        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height), indexing="ij")
        cell_min_x = minx + grid_x * resolution
        cell_min_y = miny + grid_y * resolution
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
        grid = blocked.astype(np.uint8)

        # 3. Run A* on the grid
        start_cell = coord_to_grid(start)
        goal_cell = coord_to_grid(goal)

        grid_path = self._run_astar(start_cell, goal_cell, grid)


        if not grid_path:
            # Fallback: if A* fails, return straight line from start to goal
            return [start, goal]

        # 4. Convert grid path back to real-world coordinates
        optimal_waypoints = [grid_to_coord(cell) for cell in grid_path]
        optimal_waypoints = optimal_waypoints[::2]
        optimal_waypoints.append(goal)  # Ensure the goal is included as the last waypoint
        # print("Optimal waypoints (lat, lon):")
        # print(optimal_waypoints)
        # print(self.goal_lat, self.goal_lon)
        del grid_path
        del grid
        del sector_geometry
        del obstacle_geometries
        return optimal_waypoints    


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
    