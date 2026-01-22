import sys
from pathlib import Path

# # Add parent directory to path so we can import vehicle module
# sys.path.insert(0, str(Path(__file__).parent.parent))

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import EzPickle
import pygame
from Box2D import b2World
from world.track import racingTrack
from vehicle.car_dynamics import Car
# from vehicle.vehicle_dynamics import racingCar
from utils.polygon_detector import IrregularPolygon, ConePolygonDetector
from utils.collision_detector import CollisionDetector

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for real-time plotting      
    
    
FPS = 50
WINDOW_W = 1000
WINDOW_H = 800
SCALE = 6.0
ZOOM = 10
MAX_STEPS = 2000  # ~200 seconds at 50 FPS

control_mode = True

debug = False

STATE_W = 96  # less than Atari 160x192
STATE_H = 96
GRID_SIZE = 0.1  # meters per grid cell (adjust for desired resolution)

visualize_bev = False

class RacingCarEnv(gym.Env, EzPickle):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "state_pixels",
        ],
        "render_fps": FPS,
    }

    def __init__(
        self, 
        render_mode: str | None = None,
        verbose: bool = False
    ):
        
        # super().__init__()
        EzPickle.__init__(
            self, 
            render_mode,
            verbose
        )
        
        self.render_mode = render_mode
        self.car = None  # Placeholder for the car object
        self.t = 0.0  # Simulation time
        self.world = b2World(gravity=(0, 0))
        self.dt = 1/FPS
        
        # Add collision detector to world
        self.collision_detector = CollisionDetector(self)
        self.world.contactListener = self.collision_detector
        
        self.screen: pygame.Surface | None = None
        self.car: Car | None = None
        # self.car: racingCar | None = None
        self.verbose = verbose
        self.clock = None
        # self.track = None
        # self._create_track()
        self.track = racingTrack(self.world)

        
        # Collision tracking
        self.collision_detected = False

        self.lap_started = False
        self.lap_completed = False

        self.prev_start_inside = False
        self.prev_finish_inside = False

        self.lap_started_then_exited = False
        self._lap_start_rewarded = False       
        
        if control_mode:
            self.action_space = spaces.Box(
                    np.array([-1, 0, 0]).astype(np.float32),
                    np.array([+1, +1, +1]).astype(np.float32),
                )  # steer, gas, brake            
        else:
            self.action_space = spaces.Box(
                low=np.array([0.0, 0.0]),      # min values
                high=np.array([1.0, 1.0]),       # max values
                dtype=np.float64
            )
    
        # Observation space (flattened BEV grid for MLP policy)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(STATE_H * STATE_W,),  # Flatten to 1D for MLP
            dtype=np.float32,
        )
        
        # Matplotlib figure for real-time visualization
        if visualize_bev:
            self.fig = None
            self.ax = None
            self.im = None
        
        

    def step(self, action):
        # Implement the step logic here
        # pass
        assert self.car is not None

        ## get car control from action
        self._get_control(action)

        ## update car and world

        self.car.step(1.0 / FPS)
        self.world.Step(1.0 / FPS, 6 * 30, 2 * 30)

        self.t += 1.0 / FPS
        
        ## render
        if self.render_mode == "human":
            self.render()
        
        # Get observation FIRST to update state (lap completion, track position, etc)
        observation = self._get_obs()

        
        # Then compute reward based on updated state
        reward = self._compute_reward()
        if not debug:
            terminated = self._check_termination()
        else:
            terminated = False
        # terminated = False
        # print(, ) 

        # if (self.track_outer_boundary.is_point_inside(self.car.hull.position) and self.track_inner_boundary.is_point_inside(self.car.hull.position)):
        #     print(self.car.hull.position)

        truncated = False
        
        # Visualize BEV grid in real-time
        if visualize_bev:
            # Reshape flattened observation back to grid for visualization
            grid_viz = observation.reshape((STATE_H, STATE_W))
            self._visualize_bev_grid(grid_viz)
        
        info = self._get_info()
        
        
        return observation, reward, terminated, truncated, info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.car = Car(self.world, 0.0, 0.0, 0.0)

        # self.track.load_random_track()
        self.track.destroy()
        self._create_track()

        # Reset lap tracking variables
        self.prev_start_line_inside = False
        self.prev_finish_line_inside = False
        self.lap_completed = False
        self.lap_started = False
        self.lap_started_then_exited = False
        self._lap_start_rewarded = False        
        # self.car = racingCar(self.world, 0.0, 0.0, 0.0)
        # # Reset finish line state for new lap
        # self.prev_finish_line_inside = False
        # self.lap_completed = False
        # self.lap_started = False
        # self.lap_started_then_exited = False
        # self._lap_start_rewarded = False  # Reset lap start reward flag
        # # Reset collision state for new episode
        self.collision_detected = False
        self.collision_detector.collision_count = 0  # Reset collision counter
        # Reset time
        self.t = 0.0
        # Reset tracking variables for reward computation
        self.prev_car_pos = np.array(self.car.hull.position)
        self.prev_steer_angle = 0.0
        
        # Implement the reset logic here
        # pass
        return self._get_obs(), {}
    
    def _get_control(self, action):
        action = action.astype(np.float64)

        if control_mode == False:
            
            # steer = (action[0] * 2.0 - 1.0) * self.car.config.max_steering  # Scale to [-1, 1]
            # velocity = (action[1] * 2.0 - 1.0) * self.car.config.max_speed  # Scale to [-max_speed, max_speed]
            
            # steer = (action[0] * 2.0 - 1.0) * self.car.max_steer  # Scale to [-1, 1]
            # velocity = (action[1] * 2.0 - 1.0) * self.car.max_speed  # Scale to [-max_speed, max_speed]   
            
            steer = (action[0] * 2.0 - 1.0)  # Scale to [-1, 1]
            velocity = (action[1] * 2.0 - 1.0)
            # print(f"Steer: {steer:.3f}, Velocity: {velocity:.3f}")         
            
            # self.car.config.
            
            self.car.steer(-steer)

            if velocity > 0:
                self.car.gas(velocity)
                self.car.brake(0.0)
            else:
                self.car.gas(0.0)
                self.car.brake(-velocity)    
            # pass    
        
        else:
            # action = action.astype(np.float64)
            self.car.steer(-action[0])
            self.car.gas(action[1])
            self.car.brake(action[2])
                        
    def render(self):
        # Implement the render logic here
        if self.render_mode is None:
            assert self.spec is not None
            gym.logger.warn(
                "You are calling render method without specifying any render mode. "
                "You can specify the render_mode at initialization, "
                f'e.g. gym.make("{self.spec.id}", render_mode="rgb_array")'
            )
            return
        else:
            return self._render(self.render_mode)
    
    def _render(self, mode: str):
        
        assert mode in self.metadata["render_modes"]
        
        pygame.font.init()
        if self.screen is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        if "t" not in self.__dict__:
            return  # reset() not called yet

        assert self.car is not None
        
        self.surf = pygame.Surface((WINDOW_W, WINDOW_H))

        angle = -self.car.hull.angle
        # angle = 0.0
    
        zoom = 0.1 * SCALE * max(1 - self.t, 0) + ZOOM * SCALE * min(self.t, 1)
        scroll_x = -(self.car.hull.position[0]) * zoom
        scroll_y = -(self.car.hull.position[1]) * zoom
        trans = pygame.math.Vector2((scroll_x, scroll_y)).rotate_rad(angle)
        trans = (WINDOW_W / 2 + trans[0], WINDOW_H / 4 + trans[1])
        
        

        # self._render_track(zoom, trans, angle)
        self.track.draw(
            self.surf,
            zoom,
            trans,
            angle
        )
        
        self.car.draw(
            self.surf,
            zoom,
            trans,
            angle,
            mode not in ["state_pixels_list", "state_pixels"],
        )    
        
        self.surf = pygame.transform.flip(self.surf, False, True)

        if mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            assert self.screen is not None
            self.screen.fill(0)
            self.screen.blit(self.surf, (0, 0))
            pygame.display.flip()
        

    def _get_obs(self):
        # occupancy_grid = self._generate_bev_grid()
        occupancy_grid = self._generate_bev_grid_new()

        car_pos = (self.car.hull.position[0], self.car.hull.position[1])

        # ---------------------------
        # Track boundary check
        # ---------------------------
        self.on_track = (
            self.track_outer_boundary.is_point_inside(car_pos)
            and not self.track_inner_boundary.is_point_inside(car_pos)
        )

        # ===========================
        # LAP LOGIC
        # ===========================

        start_inside = (
            self.starting_line is not None
            and self.starting_line.polygon.is_point_inside(car_pos)
        )

        finish_inside = (
            self.finishing_line is not None
            and self.finishing_line.polygon.is_point_inside(car_pos)
        )

        # ----------------------------------
        # SCENARIO A: Separate start & finish
        # ----------------------------------
        if self.starting_line is not None and self.finishing_line is not None:

            # Lap start
            if start_inside and not self.prev_start_inside and not self.lap_started:
                self.lap_started = True
                # self._lap_start_rewarded = True
                print("Lap started (separate start line)")

            # Lap completion
            if (
                finish_inside
                and not self.prev_finish_inside
                and self.lap_started
                and not self.lap_completed
            ):
                self.lap_completed = True
                print("Lap completed (separate finish line)")

        # ----------------------------------
        # SCENARIO B: Shared start/finish line
        # ----------------------------------
        elif self.starting_line is not None and self.finishing_line is None:

            # First entry → start lap
            if start_inside and not self.prev_start_inside and not self.lap_started:
                self.lap_started = True
                # self._lap_start_rewarded = True
                self.lap_started_then_exited = False
                print("Lap started (shared line)")

            # Detect exit after lap started
            if (
                not start_inside
                and self.prev_start_inside
                and self.lap_started
            ):
                self.lap_started_then_exited = True

            # Re-entry → complete lap
            if (
                start_inside
                and not self.prev_start_inside
                and self.lap_started
                and self.lap_started_then_exited
                and not self.lap_completed
            ):
                self.lap_completed = True
                print("Lap completed (shared line)")

        # ---------------------------
        # Update previous states
        # ---------------------------
        self.prev_start_inside = start_inside
        self.prev_finish_inside = finish_inside

        return occupancy_grid.flatten()
    
    def _get_info(self):
        return {}
    

    def _compute_reward(self):

        step_reward = 0.0
        
        # 1. SPEED REWARD (reward higher speed)
        current_speed = abs(self.car.hull.linearVelocity[0]**2 + self.car.hull.linearVelocity[1]**2)**0.5
        
        if current_speed < 0.1:
            speed_reward = - 0.5
        else:
            speed_reward = current_speed * 0.1  # Scale factor: adjust to control influence
        step_reward += speed_reward
        
        # 2. ON-TRACK BONUS (optional: small reward for staying on track)
        on_track = False
        if self.track_outer_boundary and self.track_inner_boundary is not None:
            car_pos = (self.car.hull.position[0], self.car.hull.position[1])
            on_track = (self.track_outer_boundary.is_point_inside(car_pos) and 
                       not self.track_inner_boundary.is_point_inside(car_pos))
        
        # 3. COLLISION PENALTY (penalize hitting cones)
        if self.collision_detected:
            step_reward -= 50.0  # Large penalty for collision
            self.collision_detected = False  # Reset flag
        
        # 4. OFF-TRACK PENALTY (penalize leaving track)
        if not on_track and self.car is not None:
            step_reward -= 50.0  # Penalty for being off track
        
        # 6. LAP START REWARD (small reward for entering finish line region)
        if self.lap_started and not self._lap_start_rewarded:
            self._lap_start_rewarded = True
            print("Lap start bonus! Small reward granted.")
            step_reward += 50.0  # Small reward for starting lap
        
        # 7. LAP COMPLETION REWARD (large reward for completing lap)
        if self.lap_completed:
            print("Lap completed! Big reward granted.")
            step_reward += 300.0  # Large reward for completing lap
            # self.lap_completed = False  # Reset flag
            # self._lap_start_rewarded = False  # Allow next lap start reward
        
        return step_reward
        
            
    def _check_termination(self):
        """
        Check if episode should terminate.
        
        Episode ends if:
        1. Car goes off track
        2. Car hits cones
        3. Max steps reached
        """
        if self.car is None:
            return False

        # Check lap completion (highest priority)
        if self.lap_completed:
            print("Episode terminated: Lap completed!")
            # Reset lap completion flag to prevent immediate termination in next episode
            self.lap_completed = False
            return True        
        
        # Check off-track termination
        if self.track_outer_boundary and self.track_inner_boundary is not None:
            car_pos = (self.car.hull.position[0], self.car.hull.position[1])
            # off_track = not (self.track_outer_boundary.polygon.is_point_inside(car_pos) and 
            #                not self.track_inner_boundary.polygon.is_point_inside(car_pos))
            
            on_track = self.track_outer_boundary.is_point_inside(car_pos) and not self.track_inner_boundary.is_point_inside(car_pos)
            
        
        
        # print(self.track_outer_boundary.is_point_inside(car_pos), self.track_inner_boundary.polygon.is_point_inside(car_pos)) 
        # print()
        
        if not on_track:
            # print("Car Position:", car_pos)
            # print(self.track_outer_boundary.is_point_inside(car_pos), self.track_inner_boundary.is_point_inside(car_pos)) 
            
            print("Episode terminated: Off track!")
            return True
        
        # Check collision termination
        collision_threshold = 2  # Allow 3 collisions before terminating
        if self.collision_detector.collision_count >= collision_threshold:
            print(f"Episode terminated: Too many collisions ({self.collision_detector.collision_count})!")
            return True
        
        # Check max steps
        max_steps = MAX_STEPS  # ~200 seconds at 50 FPS
        if self.t > max_steps / FPS:
            print("Episode terminated: Max steps reached!")
            return True
        
        return False
    
    
    def _generate_bev_grid_new(self):
        # occupancy_grid = np.zeros((STATE_H, STATE_W), dtype=np.float32)
        
        if self.car is None:
            # return occupancy_grid
            return np.zeros((STATE_H, STATE_W), dtype=np.float32)


        car_pos = np.array(self.car.hull.position)
        car_angle = self.car.hull.angle 
        
        # Car position in grid: bottom center for look-ahead view
        CAR_GRID_X = STATE_W // 2  # 48 (center horizontally)
        CAR_GRID_Y = STATE_H             # Bottom (look-ahead distance)        
    
        gy, gx = np.meshgrid(np.arange(STATE_H), np.arange(STATE_W), indexing='ij')

                
        # Transform matrix: world to car frame
        cos_a = np.cos(-car_angle)
        sin_a = np.sin(-car_angle)
        # sin_a = np.cos(-car_angle)
        # cos_a = -np.sin(-car_angle)
        
            # Vectorized transformations
        x_grid = (gx - CAR_GRID_X) * GRID_SIZE
        y_grid = (CAR_GRID_Y - gy) * GRID_SIZE

        x_world = car_pos[0] + x_grid * cos_a + y_grid * sin_a
        y_world = car_pos[1] - x_grid * sin_a + y_grid * cos_a  # MINUS sign
        # Stack for batch processing
        points = np.stack([x_world.ravel(), y_world.ravel()], axis=1)
        
        # Batch checks if your polygon class supports it
        in_outer = self.track_outer_boundary.are_points_inside_vectorized(points)
        in_inner = self.track_inner_boundary.are_points_inside_vectorized(points)
        
        # Reshape and create mask
        in_outer = in_outer.reshape(STATE_H, STATE_W)
        in_inner = in_inner.reshape(STATE_H, STATE_W)
        
        occupancy_grid = ((in_outer & ~in_inner) * 1.0).astype(np.float32)

        return occupancy_grid
    
    def _visualize_bev_grid(self, occupancy_grid):
        """
        Visualize the BEV occupancy grid using matplotlib in real-time.
        
        Args:
            occupancy_grid: (STATE_H, STATE_W) occupancy grid with values 0, 1, 2
        """
        try:
            # Initialize figure and image on first call
            if self.fig is None:
                plt.ion()  # Turn on interactive mode
                self.fig, self.ax = plt.subplots(figsize=(7, 7))
                self.fig.suptitle('BEV Occupancy Grid (Bird\'s Eye View)', fontsize=14, fontweight='bold')
                self.im = None  # Ensure im is None initially
            
            # Create or update image
            if self.im is None:
                # First time creating the image
                self.im = self.ax.imshow(occupancy_grid, cmap='gray', vmin=0, vmax=1, origin='upper')
                self.ax.set_xlabel('X - Forward Direction (cells)', fontsize=10)
                self.ax.set_ylabel('Y - Left Direction (cells)', fontsize=10)
                self.ax.grid(True, alpha=0.3)
                
                # Add colorbar
                cbar = self.fig.colorbar(self.im, ax=self.ax)
                cbar.set_label('0=Free, 1=Obstacle, 2=Car', rotation=270, labelpad=20)
                
                self.fig.tight_layout()
                self.fig.show()
            else:
                # Update existing image
                self.im.set_data(occupancy_grid)
            
            # Update title with current time and info
            self.ax.set_title(f'Time: {self.t:.2f}s | Car Position: Bottom (48, 90) - Look Ahead View', fontsize=11)
            
            # Redraw
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception as e:
            print(f"Visualization error: {e}")
    


    def _create_track(self):

        self.track.load_random_track()
        
        orange_cones = self.track.get_orange_cones()
        
        blue_cones = self.track.get_blue_cones()
        blue_vertices = [(cone.body.position[0], cone.body.position[1]) for cone in blue_cones]
        self.track_outer_boundary = IrregularPolygon(blue_vertices)

        yellow_cones = self.track.get_yellow_cones()
        yellow_vertices = [(cone.body.position[0], cone.body.position[1]) for cone in yellow_cones]
        self.track_inner_boundary = IrregularPolygon(yellow_vertices)
        
        
        
        # Initialize both to None
        self.starting_line = None
        self.finishing_line = None
        
        if len(orange_cones) >= 4:
            # Always create starting line from first 4 cones
            self.starting_line = ConePolygonDetector(orange_cones[:4])
            
            if len(orange_cones) == 4:
                # 4 cones: same region for start and finish
                # self.finishing_line = None
                print("Track setup: 4 orange cones (same start/finish line)")
            else:
                # More than 4 cones: separate finish line region
                self.finishing_line = ConePolygonDetector(orange_cones[4:])
                print(f"Track setup: {len(orange_cones)} orange cones (separate start/finish lines)")
        else:
            print(f"Warning: Only {len(orange_cones)} orange cones, need at least 4")

if __name__ == "__main__":
        
    def register_input():
            # Use static variables to keep state between calls

        global quit, restart
        
        if control_mode:
            if not hasattr(register_input, "a"):
                register_input.a = np.array([0.0, 0.0, 0.0], dtype=np.float32)

            a = register_input.a      
            
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT:
                        a[0] = -1.0
                    if event.key == pygame.K_RIGHT:
                        a[0] = +1.0
                    if event.key == pygame.K_UP:
                        a[1] = +1.0
                    if event.key == pygame.K_DOWN:
                        a[2] = +0.8  # set 1.0 for wheels to block to zero rotation
                    if event.key == pygame.K_RETURN:
                        restart = True
                    if event.key == pygame.K_ESCAPE:
                        quit = True

                if event.type == pygame.KEYUP:
                    if event.key == pygame.K_LEFT:
                        a[0] = 0
                    if event.key == pygame.K_RIGHT:
                        a[0] = 0
                    if event.key == pygame.K_UP:
                        a[1] = 0
                    if event.key == pygame.K_DOWN:
                        a[2] = 0
                
        else:
            if not hasattr(register_input, "a"):
                register_input.a = np.array([0.0, 0.0], dtype=np.float32)

            a = register_input.a      

            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT:
                        a[0] = max(a[0] - 0.1, -1.0)
                    if event.key == pygame.K_RIGHT:
                        a[0] = min(a[0] + 0.1, 1.0)
                    if event.key == pygame.K_UP:
                        a[1] = min(a[1] + 0.1, 1.0)
                    if event.key == pygame.K_DOWN:
                        a[1] = max(a[1] - 0.1, 0.0)
                    if event.key == pygame.K_RETURN:
                        restart = True
                    if event.key == pygame.K_ESCAPE:
                        quit = True

                if event.type == pygame.QUIT:
                    quit = True

        return a.copy()
        
    pygame.init()
    pygame.display.init()
    
    env = RacingCarEnv(render_mode="human")
    
    # Initialize global variables
    quit = False
    restart = False
    env.reset()
    
    total_reward = 0.0
    
    while not quit:
        observation, reward, terminated, truncated, info = env.step(register_input())
        # print(f"Reward: {reward:.2f}, Terminated: {terminated}, Truncated: {truncated}, Info: {info}")
        
        total_reward += reward
        print(f"Total Reward: {total_reward:.2f}", end='\r')
        
        if terminated or truncated or restart:
            env.reset()
            restart = False
            total_reward = 0.0
        
    env.close()