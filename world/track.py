from world.cone import Cone, ConeType
import numpy as np
import Box2D
import os
import random
import pygame
import bisect
from scipy.interpolate import splprep, splev

# track_folder = "tracks/debug"
track_folder = "tracks/simple"


draw_waypoints = False

class racingTrack:
    def __init__(self, world):
        self.world = world
        self.cones = []
        # self.load_random_track(track_folder)
        # self.racing_line = self.calculate_racing_line(3)
        # self.racing_line = self.calculate_centerline()
        # print(f"Racing line waypoints: {(self.racing_line)}")
        
    def load_random_track(self):
        # List all CSV files in the folder
        track_files = [f for f in os.listdir(track_folder) if f.endswith('.csv')]
        if not track_files:
            raise FileNotFoundError(f"No CSV track files found in {track_folder}")

        # Choose one randomly
        chosen_track = random.choice(track_files)
        csv_path = os.path.join(track_folder, chosen_track)
        print(f"Loading track: {chosen_track}")
        # Load the chosen track
        self.load_from_csv(csv_path)
        # pass

    def load_from_csv(self, csv_path):
        # Placeholder for loading a racing track from CSV
        # print(f"Loading racing track from: {csv_path}")
        data = np.genfromtxt(
            csv_path,
            delimiter=",",
            dtype=str
        )

        # Track counts for each color
        color_counts = {}
        global_index = 1

        for row in data:
            cone_type = self._parse_cone_type(row[0])
            y = float(row[1])
            x = -float(row[2])

            cone = Cone(
                world=self.world,
                cone_type=cone_type,
                position=(x, y),

            )
            self.cones.append(cone)
            # global_index += 1

        # pass
    def _parse_cone_type(self, value: str) -> ConeType:
        value = value.strip().lower()
        for cone_type in ConeType:
            if cone_type.value == value:
                return cone_type
        raise ValueError(f"Unknown cone type: {value}")
    
    def get_all_cones(self):
        return self.cones
        # pass

    def get_yellow_cones(self):
        yellow_cones = [cone for cone in self.cones if cone.cone_type == ConeType.YELLOW]
        return yellow_cones
    
    def get_blue_cones(self):
        blue_cones = [cone for cone in self.cones if cone.cone_type == ConeType.BLUE]
        return blue_cones
    
    def get_orange_cones(self):
        orange_cones = [cone for cone in self.cones if cone.cone_type == ConeType.BIG_ORANGE]
        return orange_cones

    def get_cones_by_type(self, cone_type):
        pass

    def get_nearest_cones(self, position, radius):
        pass

    def destroy(self):
        # pass
        for cone in self.cones:
            cone.destroy()
        self.cones.clear()
        
        
    def draw(self, surface, zoom, trans, angle):
        self._render_track(surface, zoom, trans, angle)

    def _render_track(self, surface, zoom, trans, angle):
        
        # pass
        self._draw_cones(surface, zoom, trans, angle)
            
            
        if hasattr(self, 'racing_line'):
            self._draw_racing_line(surface, zoom, trans, angle) if draw_waypoints else None

    def _draw_cone(self, cone, surface, zoom, trans, angle):
        cone_pos = pygame.math.Vector2(cone.body.position) * zoom
        cone_pos = cone_pos.rotate_rad(angle)
        
        x = int(trans[0] + cone_pos[0])
        y = int(trans[1] + cone_pos[1])

        radius = int(cone.radius * zoom)

        pygame.draw.circle(
            surface,
            cone.get_color(),
            (x, y),
            radius,
        )
        
    def _draw_cones(self, surface, zoom, trans, angle):
        for cone in self.get_blue_cones():
            self._draw_cone(cone, surface, zoom, trans, angle)
        

    
        for cone in self.get_yellow_cones():
            self._draw_cone(cone, surface, zoom, trans, angle)

        for cone in self.get_orange_cones():
            self._draw_cone(cone, surface, zoom, trans, angle)    
    
    def _draw_racing_line(self, surface, zoom, trans, angle):
        
        for waypoint in self.racing_line:
            waypoint_pos = pygame.math.Vector2(waypoint) * zoom
            waypoint_pos = waypoint_pos.rotate_rad(angle)
            
            radius = int(0.1 * zoom)
            
            x = int(trans[0] + waypoint_pos[0])
            y = int(trans[1] + waypoint_pos[1])
            
            pygame.draw.circle(
                surface,
                (0, 255, 0),
                (x, y),
                radius,
            )            
            
            
            
            # pass
        # racing_line_pos = [pygame.math.Vector2(pos) * zoom for pos in self.racing_line]
        # rotated_positions = [pos.rotate_rad(angle) for pos in racing_line_pos]
        # screen_positions = [
        #     (int
        
    # def load_track(self, track_path):
        # Placeholder for loading a racing track
        # print(f"Loading racing track: {track_name}")
        
        # pass
    
    
    def calculate_centerline(self, interval=1.0, smoothing=0.1):
            """
            Calculate the centerline (midline) between blue and yellow cones.
            Returns ordered points starting from the starting line.
            
            Args:
                interval: Distance between consecutive points in meters
                smoothing: Spline smoothing factor (0-1, higher = smoother)
            """
            blue_cones = self.get_blue_cones()
            yellow_cones = self.get_yellow_cones()
            
            if len(blue_cones) < 2 or len(yellow_cones) < 2:
                print("Warning: Not enough cones for centerline")
                return []
            
            # Get positions (already sorted from CSV)
            blue_pos = np.array([cone.body.position for cone in blue_cones])
            yellow_pos = np.array([cone.body.position for cone in yellow_cones])
            
            # Calculate raw centerline points
            centerline_points = self._calculate_raw_centerline(blue_pos, yellow_pos)
            
            if len(centerline_points) < 2:
                return []
            
            # Order points from starting line
            ordered_points = self._order_from_start_line(centerline_points)
            
            # Smooth the centerline
            smoothed_points = self._smooth_centerline(ordered_points, smoothing)
            
            # Resample at regular intervals
            # final_points = self._resample_centerline(smoothed_points, interval)
            
            return smoothed_points
    
    def _calculate_raw_centerline(self, blue_pos, yellow_pos):
        """
        Calculate raw centerline points by pairing corresponding cones.
        """
        # Use the side with fewer cones as reference
        if len(blue_pos) <= len(yellow_pos):
            reference = blue_pos
            other = yellow_pos
        else:
            reference = yellow_pos
            other = blue_pos
        
        center_points = []
        
        # Simple pairing: use same index since cones are pre-sorted
        for i in range(len(reference)):
            if i < len(other):
                # Calculate midpoint between corresponding cones
                midpoint = (
                    (reference[i][0] + other[i][0]) / 2,
                    (reference[i][1] + other[i][1]) / 2
                )
                center_points.append(midpoint)
            else:
                # If no corresponding cone, project reference point to estimated center
                center_points.append(tuple(reference[i]))
        
        return center_points
    
    def _order_from_start_line(self, points):
        """
        Order points starting from the starting line (orange cones region).
        """
        if not points:
            return points
        
        # Get starting point from orange cones
        start_point = self._get_starting_line_center()
        if start_point is None:
            return points
        
        # Convert to numpy array for easier calculations
        points_array = np.array(points)
        
        # Find point closest to starting line
        distances = np.linalg.norm(points_array - start_point, axis=1)
        closest_idx = np.argmin(distances)
        
        # Reorder to start from closest point
        ordered_array = np.roll(points_array, -closest_idx, axis=0)
        
        # Ensure correct direction (away from starting line)
        ordered_array = self._ensure_correct_direction(ordered_array, start_point)
        
        return ordered_array.tolist()
    
    def _get_starting_line_center(self):
        """
        Calculate the center of the starting line from orange cones.
        """
        orange_cones = self.get_orange_cones()
        
        if not orange_cones or len(orange_cones) < 2:
            return None
        
        # Get positions of first 2 orange cones (minimum for a line)
        # For proper starting line, we typically use 4 cones (2 pairs)
        orange_positions = [cone.body.position for cone in orange_cones]
        
        if len(orange_positions) >= 4:
            # Calculate center of starting line (first 4 cones)
            start_cones = orange_positions[:4]
            return tuple(np.mean(start_cones, axis=0))
        elif len(orange_positions) >= 2:
            # Fallback: use first 2 cones
            start_cones = orange_positions[:2]
            return tuple(np.mean(start_cones, axis=0))
        
        return None
    
    def _ensure_correct_direction(self, points, start_point):
        """
        Ensure the centerline goes in the correct direction away from start.
        """
        if len(points) < 3:
            return points
        
        # Check direction by examining first few points
        # Vector from start to first point
        vec1 = points[1] - points[0]
        
        # Vector from start to second point
        vec2 = points[2] - points[0]
        
        # Calculate angle to determine if we're moving away properly
        # Check if the path generally moves away from starting point
        
        # Calculate average distance of first 5 points from start
        check_points = min(5, len(points))
        avg_first = np.mean(points[:check_points], axis=0)
        distance_first = np.linalg.norm(avg_first - start_point)
        
        # Calculate average distance of next 5 points
        if len(points) >= check_points * 2:
            avg_next = np.mean(points[check_points:check_points*2], axis=0)
            distance_next = np.linalg.norm(avg_next - start_point)
            
            # If next points are closer to start than first points, reverse direction
            if distance_next < distance_first * 0.8:
                points = np.flipud(points)
                # Roll to keep same starting point
                start_idx = np.argmin(np.linalg.norm(points - start_point, axis=1))
                points = np.roll(points, -start_idx, axis=0)
        
        return points
    
    def _smooth_centerline(self, points, smoothing_factor):
        """
        Smooth the centerline using spline interpolation.
        """
        if len(points) < 4:
            return points
        
        points_array = np.array(points)
        
        # Calculate cumulative distance for parameterization
        distances = np.cumsum(np.sqrt(np.sum(np.diff(points_array, axis=0)**2, axis=1)))
        distances = np.insert(distances, 0, 0)
        
        # Normalize to [0, 1]
        if distances[-1] > 0:
            t = distances / distances[-1]
        else:
            t = np.linspace(0, 1, len(points))
        
        # Fit smoothing spline
        try:
            # Convert to separate coordinate arrays
            x = points_array[:, 0]
            y = points_array[:, 1]
            
            # Determine smoothing parameter
            s = smoothing_factor * len(points)
            
            # Fit spline
            tck, u = splprep([x, y], u=t, s=s, k=3)
            
            # Evaluate at more points for smoothness
            new_u = np.linspace(0, 1, max(100, len(points) * 2))
            x_smooth, y_smooth = splev(new_u, tck)
            
            smoothed = np.column_stack((x_smooth, y_smooth))
            return smoothed.tolist()
        except Exception as e:
            print(f"Smoothing failed: {e}")
            return points
    
    def _resample_centerline(self, points, interval):
        """
        Resample centerline at regular distance intervals.
        """
        if len(points) < 2:
            return points
        
        points_array = np.array(points)
        
        # Calculate cumulative distances
        cum_dist = [0]
        for i in range(1, len(points_array)):
            dist = np.linalg.norm(points_array[i] - points_array[i-1])
            cum_dist.append(cum_dist[-1] + dist)
        
        total_dist = cum_dist[-1]
        if total_dist == 0:
            return points_array.tolist()
        
        # Number of segments needed
        num_segments = int(total_dist / interval)
        if num_segments < 1:
            return [tuple(points_array[0]), tuple(points_array[-1])]
        
        # Generate evenly spaced points
        target_distances = np.linspace(0, total_dist, num_segments + 1)
        
        resampled = []
        current_idx = 0
        
        for target_dist in target_distances:
            # Find segment containing target distance
            while (current_idx < len(cum_dist) - 1 and 
                   cum_dist[current_idx + 1] < target_dist - 1e-6):
                current_idx += 1
            
            if current_idx >= len(points_array) - 1:
                break
            
            # Linear interpolation within segment
            segment_start = points_array[current_idx]
            segment_end = points_array[current_idx + 1]
            segment_len = cum_dist[current_idx + 1] - cum_dist[current_idx]
            
            if segment_len > 0:
                t = (target_dist - cum_dist[current_idx]) / segment_len
                t = max(0, min(1, t))  # Clamp
                
                point = segment_start + t * (segment_end - segment_start)
                resampled.append(tuple(point))
            else:
                resampled.append(tuple(segment_start))
        
        # Always include the final point
        if len(resampled) == 0 or not np.allclose(resampled[-1], points_array[-1]):
            resampled.append(tuple(points_array[-1]))
        
        return resampled
    
    
    
    # def calculate_racing_line(self, interval=1.0):
    #     blue_cones = self.get_blue_cones()
    #     yellow_cones = self.get_yellow_cones()
        
    #     print(len(blue_cones), len(yellow_cones))
        
    #     return []
    
    # def calculate_racing_line(self, interval=1.0):
    #     """
    #     Calculate racing line with proper ordering starting from orange cones.
    #     """
    #     # First calculate the raw racing line
    #     raw_waypoints = self._calculate_raw_racing_line(interval)
        
    #     if not raw_waypoints:
    #         return []
        
    #     # Determine starting point based on orange cones
    #     start_point = self._get_starting_point()
        
    #     if start_point is not None:
    #         # Reorder waypoints to start from closest point to starting line
    #         ordered_waypoints = self._reorder_from_start(raw_waypoints, start_point)
    #     else:
    #         # Fallback: if no orange cones, use current order
    #         ordered_waypoints = raw_waypoints
        
    #     # Make sure the path forms a loop (if start and end are same region)
    #     if self._is_closed_track():
    #         ordered_waypoints = self._close_track_loop(ordered_waypoints)
        
    #     return ordered_waypoints
    
    # def _calculate_raw_racing_line(self, interval):
    #     """
    #     Calculate raw racing line without considering start/end.
    #     """
    #     blue_cones = self.get_blue_cones()
    #     yellow_cones = self.get_yellow_cones()
        
    #     if len(blue_cones) < 2 or len(yellow_cones) < 2:
    #         return []
        
    #     blue_pos = np.array([cone.body.position for cone in blue_cones])
    #     yellow_pos = np.array([cone.body.position for cone in yellow_cones])
        
    #     # Use the side with fewer cones as reference
    #     if len(blue_pos) <= len(yellow_pos):
    #         reference = blue_pos
    #         other = yellow_pos
    #     else:
    #         reference = yellow_pos
    #         other = blue_pos
        
    #     # Calculate midpoints (using same index since cones are pre-sorted)
    #     midpoints = []
    #     for i in range(len(reference)):
    #         if i < len(other):
    #             midpoint = ((reference[i][0] + other[i][0]) / 2,
    #                        (reference[i][1] + other[i][1]) / 2)
    #             midpoints.append(midpoint)
    #         else:
    #             # If no corresponding cone, use reference position
    #             midpoints.append(reference[i])
        
    #     midpoints = np.array(midpoints)
        
    #     # Smooth the points
    #     smoothed = self._smooth_points(midpoints)
        
    #     # Resample at regular intervals
    #     waypoints = self._resample_by_distance(smoothed, interval)
        
    #     return waypoints
    
    # def _get_starting_point(self):
    #     """
    #     Calculate the starting point from orange cones.
    #     Returns the center of the starting region.
    #     """
    #     orange_cones = self.get_orange_cones()
        
    #     if not orange_cones:
    #         return None
        
    #     # Separate cones into groups (first 4 = start, next 4 = finish if exists)
    #     orange_positions = [cone.body.position for cone in orange_cones]
        
    #     if len(orange_positions) >= 4:
    #         # Calculate center of first 4 cones (starting region)
    #         start_region = orange_positions[:4]
    #         start_center = np.mean(start_region, axis=0)
    #         return tuple(start_center)
        
    #     return None
    
    # def _get_finish_point(self):
    #     """
    #     Calculate the finish point from orange cones.
    #     Returns the center of the finish region.
    #     """
    #     orange_cones = self.get_orange_cones()
        
    #     if not orange_cones:
    #         return None
        
    #     orange_positions = [cone.body.position for cone in orange_cones]
        
    #     if len(orange_positions) == 8:
    #         # Last 4 cones are finish region
    #         finish_region = orange_positions[4:8]
    #         finish_center = np.mean(finish_region, axis=0)
    #         return tuple(finish_center)
    #     elif len(orange_positions) >= 4:
    #         # Same region for start and finish
    #         start_region = orange_positions[:4]
    #         finish_center = np.mean(start_region, axis=0)
    #         return tuple(finish_center)
        
    #     return None
    
    # def _reorder_from_start(self, waypoints, start_point):
    #     """
    #     Reorder waypoints to start from closest point to starting line.
    #     """
    #     if not waypoints:
    #         return waypoints
        
    #     # Convert to numpy for easier calculations
    #     waypoints_np = np.array(waypoints)
        
    #     # Find closest waypoint to starting point
    #     distances = np.linalg.norm(waypoints_np - start_point, axis=1)
    #     start_idx = np.argmin(distances)
        
    #     # Reorder array to start from closest point
    #     ordered = np.roll(waypoints_np, -start_idx, axis=0)
        
    #     # Determine optimal direction (clockwise vs counter-clockwise)
    #     ordered = self._ensure_consistent_direction(ordered, start_point)
        
    #     return ordered.tolist()
    
    # def _ensure_consistent_direction(self, waypoints, start_point):
    #     """
    #     Ensure the path goes in a consistent direction around the track.
    #     """
    #     if len(waypoints) < 3:
    #         return waypoints
        
    #     # Check the direction by looking at the first few points
    #     # We want the path to generally move away from the start line
        
    #     # Vector from start to first point
    #     start_to_first = waypoints[1] - waypoints[0]
        
    #     # Vector from start to second point
    #     start_to_second = waypoints[2] - waypoints[0]
        
    #     # Calculate cross product to determine rotation direction
    #     cross_product = np.cross(start_to_first, start_to_second)
        
    #     # If cross product is negative, reverse the order
    #     # (assuming we want clockwise direction)
    #     if cross_product < 0:
    #         # Reverse the array (except keep first point as first)
    #         waypoints = np.concatenate([waypoints[:1], waypoints[:0:-1]])
        
    #     return waypoints
    
    # def _is_closed_track(self):
    #     """
    #     Check if track is closed (start and finish at same location).
    #     """
    #     orange_cones = self.get_orange_cones()
    #     return len(orange_cones) == 4  # Only 4 cones means start=finish
    
    # def _close_track_loop(self, waypoints):
    #     """
    #     Close the track loop by ensuring start and end connect.
    #     """
    #     if not waypoints or len(waypoints) < 3:
    #         return waypoints
        
    #     # Add the first point at the end to close the loop
    #     closed_waypoints = waypoints.copy()
    #     closed_waypoints.append(waypoints[0])
        
    #     return closed_waypoints
    
    # def _smooth_points(self, points, smoothing_passes=2):
    #     """
    #     Smooth points using multiple passes of moving average.
    #     """
    #     if len(points) <= 3:
    #         return points
        
    #     smoothed = points.copy()
        
    #     for _ in range(smoothing_passes):
    #         temp = smoothed.copy()
            
    #         for i in range(1, len(points) - 1):
    #             temp[i] = 0.25 * smoothed[i-1] + 0.5 * smoothed[i] + 0.25 * smoothed[i+1]
            
    #         # Keep endpoints unchanged
    #         temp[0] = smoothed[0]
    #         temp[-1] = smoothed[-1]
            
    #         smoothed = temp
        
    #     return smoothed
    
    # def _resample_by_distance(self, points, interval):
    #     """
    #     Resample points at regular distance intervals.
    #     """
    #     if len(points) < 2:
    #         return points.tolist() if isinstance(points, np.ndarray) else points
        
    #     # Calculate cumulative distances
    #     cum_dist = [0]
    #     for i in range(1, len(points)):
    #         dist = np.linalg.norm(points[i] - points[i-1])
    #         cum_dist.append(cum_dist[-1] + dist)
        
    #     total_dist = cum_dist[-1]
    #     if total_dist == 0:
    #         return points.tolist()
        
    #     # Generate evenly spaced points
    #     num_points = int(total_dist / interval) + 1
    #     target_distances = np.linspace(0, total_dist, num_points)
        
    #     resampled = []
    #     j = 0
        
    #     for target_dist in target_distances:
    #         # Find segment containing target distance
    #         while j < len(cum_dist) - 1 and cum_dist[j+1] < target_dist:
    #             j += 1
            
    #         if j >= len(points) - 1:
    #             break
            
    #         # Linear interpolation
    #         t = (target_dist - cum_dist[j]) / (cum_dist[j+1] - cum_dist[j]) if cum_dist[j+1] > cum_dist[j] else 0
    #         t = max(0, min(1, t))
            
    #         point = points[j] + t * (points[j+1] - points[j])
    #         resampled.append(tuple(point))
        
    #     return resampled
    
    # def get_ordered_racing_line(self, interval=1.0):
    #     """
    #     Public method that always returns ordered racing line.
    #     """
    #     return self.calculate_racing_line(interval)
    
    # def get_start_finish_info(self):
    #     """
    #     Get information about start and finish regions.
    #     """
    #     orange_cones = self.get_orange_cones()
        
    #     info = {
    #         'total_orange_cones': len(orange_cones),
    #         'start_center': None,
    #         'finish_center': None,
    #         'is_closed': False
    #     }
        
    #     if orange_cones:
    #         orange_positions = [cone.body.position for cone in orange_cones]
            
    #         if len(orange_positions) >= 4:
    #             start_region = orange_positions[:4]
    #             info['start_center'] = tuple(np.mean(start_region, axis=0))
                
    #             if len(orange_positions) == 8:
    #                 finish_region = orange_positions[4:8]
    #                 info['finish_center'] = tuple(np.mean(finish_region, axis=0))
    #                 info['is_closed'] = False
    #             else:
    #                 info['finish_center'] = info['start_center']
    #                 info['is_closed'] = True
        
    #     return info

                
    # def calculate_racing_line(self, interval=1.0):
    #         """
    #         Calculate racing line from pre-sorted blue and yellow cones.
    #         Handles unequal number of cones by parameterizing along track.
    #         """
    #         blue_cones = self.get_blue_cones()
    #         yellow_cones = self.get_yellow_cones()
            
    #         if len(blue_cones) < 2 or len(yellow_cones) < 2:
    #             print("Warning: Not enough cones to calculate racing line")
    #             return []
            
    #         # Extract positions (already sorted from CSV)
    #         blue_pos = np.array([cone.body.position for cone in blue_cones])
    #         yellow_pos = np.array([cone.body.position for cone in yellow_cones])
            
    #         # Parameterize both sides by arc length
    #         blue_params = self._calculate_arc_length_parameters(blue_pos)
    #         yellow_params = self._calculate_arc_length_parameters(yellow_pos)
            
    #         # Create common parameter space (0 to 1)
    #         common_params = np.linspace(0, 1, max(len(blue_pos), len(yellow_pos)) * 2)
            
    #         # Interpolate both sides to common parameters
    #         blue_interp_x = np.interp(common_params, blue_params, blue_pos[:, 0])
    #         blue_interp_y = np.interp(common_params, blue_params, blue_pos[:, 1])
    #         blue_interp = np.column_stack((blue_interp_x, blue_interp_y))
            
    #         yellow_interp_x = np.interp(common_params, yellow_params, yellow_pos[:, 0])
    #         yellow_interp_y = np.interp(common_params, yellow_params, yellow_pos[:, 1])
    #         yellow_interp = np.column_stack((yellow_interp_x, yellow_interp_y))
            
    #         # Calculate midpoints at common parameters
    #         midpoints = (blue_interp + yellow_interp) / 2
            
    #         # Smooth the racing line with moving average
    #         smoothed = self._smooth_midpoints(midpoints, window_size=3)
            
    #         # Resample at regular intervals
    #         waypoints = self._resample_by_distance(smoothed, interval)
            
    #         return waypoints
        
    # def _calculate_arc_length_parameters(self, points):
    #     """
    #     Calculate normalized arc length parameters (0 to 1) for points.
    #     """
    #     # Calculate cumulative distances
    #     distances = np.zeros(len(points))
    #     for i in range(1, len(points)):
    #         dx = points[i][0] - points[i-1][0]
    #         dy = points[i][1] - points[i-1][1]
    #         distances[i] = distances[i-1] + np.sqrt(dx*dx + dy*dy)
        
    #     # Normalize to [0, 1]
    #     if distances[-1] > 0:
    #         return distances / distances[-1]
    #     return np.linspace(0, 1, len(points))
    
    # def _smooth_midpoints(self, points, window_size=3):
    #     """
    #     Smooth points using a moving average filter.
    #     """
    #     if len(points) <= window_size:
    #         return points
        
    #     smoothed = np.zeros_like(points)
    #     half_window = window_size // 2
        
    #     for i in range(len(points)):
    #         start = max(0, i - half_window)
    #         end = min(len(points), i + half_window + 1)
    #         smoothed[i] = np.mean(points[start:end], axis=0)
        
    #     return smoothed
    
    # def _resample_by_distance(self, points, interval):
    #     """
    #     Resample points at regular distance intervals.
    #     """
    #     if len(points) < 2:
    #         return points.tolist()
        
    #     # Calculate cumulative distances
    #     cum_distances = [0]
    #     for i in range(1, len(points)):
    #         dx = points[i][0] - points[i-1][0]
    #         dy = points[i][1] - points[i-1][1]
    #         cum_distances.append(cum_distances[-1] + np.sqrt(dx*dx + dy*dy))
        
    #     total_distance = cum_distances[-1]
    #     if total_distance == 0:
    #         return points.tolist()
        
    #     # Generate new points at regular intervals
    #     waypoints = [tuple(points[0])]
    #     current_dist = 0
        
    #     while current_dist < total_distance:
    #         current_dist += interval
            
    #         # Find segment containing current distance
    #         idx = bisect.bisect_left(cum_distances, current_dist) - 1
            
    #         if idx >= len(points) - 1:
    #             break
            
    #         # Linear interpolation within segment
    #         segment_start = points[idx]
    #         segment_end = points[idx + 1]
    #         segment_dist = cum_distances[idx + 1] - cum_distances[idx]
            
    #         if segment_dist > 0:
    #             t = (current_dist - cum_distances[idx]) / segment_dist
    #             t = max(0, min(1, t))  # Clamp to [0, 1]
                
    #             x = segment_start[0] + t * (segment_end[0] - segment_start[0])
    #             y = segment_start[1] + t * (segment_end[1] - segment_start[1])
    #             waypoints.append((x, y))
        
    #     # Always include the final point
    #     if waypoints[-1] != tuple(points[-1]):
    #         waypoints.append(tuple(points[-1]))
        
    #     return waypoints
    
    # def get_racing_line_with_lookahead(self, current_position, lookahead_distance=3.0):
    #     """
    #     Get a target waypoint some distance ahead on the racing line.
    #     Useful for car control.
    #     """
    #     waypoints = self.get_racing_line()
        
    #     if not waypoints:
    #         return current_position
        
    #     # Find closest waypoint to current position
    #     distances = [np.hypot(wp[0] - current_position[0], wp[1] - current_position[1]) 
    #                 for wp in waypoints]
    #     closest_idx = np.argmin(distances)
        
    #     # Calculate cumulative distances from closest point
    #     cum_distance = 0
    #     target_idx = closest_idx
        
    #     while cum_distance < lookahead_distance and target_idx < len(waypoints) - 1:
    #         dx = waypoints[target_idx + 1][0] - waypoints[target_idx][0]
    #         dy = waypoints[target_idx + 1][1] - waypoints[target_idx][1]
    #         cum_distance += np.sqrt(dx*dx + dy*dy)
    #         target_idx += 1
        
    #     # Clamp to valid index
    #     target_idx = min(target_idx, len(waypoints) - 1)
        
    #     return waypoints[target_idx]
    
    # def calculate_curvature_at_point(self, waypoints, point_idx):
    #     """
    #     Calculate curvature at a specific waypoint.
    #     Useful for speed control.
    #     """
    #     if len(waypoints) < 3 or point_idx < 1 or point_idx >= len(waypoints) - 1:
    #         return 0
        
    #     p0 = waypoints[point_idx - 1]
    #     p1 = waypoints[point_idx]
    #     p2 = waypoints[point_idx + 1]
        
    #     # Calculate vectors
    #     v1 = np.array([p1[0] - p0[0], p1[1] - p0[1]])
    #     v2 = np.array([p2[0] - p1[0], p2[1] - p1[1]])
        
    #     # Calculate angle between vectors
    #     dot = np.dot(v1, v2)
    #     norm_v1 = np.linalg.norm(v1)
    #     norm_v2 = np.linalg.norm(v2)
        
    #     if norm_v1 == 0 or norm_v2 == 0:
    #         return 0
        
    #     cos_angle = dot / (norm_v1 * norm_v2)
    #     cos_angle = max(-1, min(1, cos_angle))  # Clamp due to floating point errors
    #     angle = np.arccos(cos_angle)
        
    #     # Curvature is related to angle and segment lengths
    #     curvature = angle / (norm_v1 + norm_v2)
        
    #     return curvature
    
    # def get_optimal_speed_profile(self, max_speed=8.0, min_speed=2.0):
    #     """
    #     Calculate optimal speed at each waypoint based on curvature.
    #     """
    #     waypoints = self.get_racing_line()
        
    #     if len(waypoints) < 3:
    #         return [max_speed] * len(waypoints)
        
    #     speeds = []
    #     for i in range(len(waypoints)):
    #         curvature = abs(self.calculate_curvature_at_point(waypoints, i))
            
    #         # Map curvature to speed (higher curvature = lower speed)
    #         # You can adjust this mapping based on your car's capabilities
    #         if curvature < 0.01:
    #             speed = max_speed
    #         elif curvature > 0.1:
    #             speed = min_speed
    #         else:
    #             # Linear interpolation
    #             speed = max_speed - (curvature - 0.01) * (max_speed - min_speed) / 0.09
            
    #         speeds.append(speed)
        
    #     # Smooth speed transitions
    #     window = 3
    #     smoothed_speeds = []
    #     for i in range(len(speeds)):
    #         start = max(0, i - window // 2)
    #         end = min(len(speeds), i + window // 2 + 1)
    #         smoothed_speeds.append(np.mean(speeds[start:end]))
        
    #     return smoothed_speeds

    
    # # def calculate_simple_racing_line(self, interval=1.0):
    # #     """
    # #     Simplified racing line calculation for typical track layouts.
    # #     """
    # #     blue_cones = self.get_blue_cones()
    # #     yellow_cones = self.get_yellow_cones()
        
    # #     # Get positions
    # #     blue_pos = [cone.body.position for cone in blue_cones]
    # #     yellow_pos = [cone.body.position for cone in yellow_cones]
        
    # #     # Find start/end regions from orange cones
    # #     orange_cones = self.get_orange_cones()
    # #     if len(orange_cones) >= 4:
    # #         # Calculate center of starting/finish region
    # #         orange_pos = [cone.body.position for cone in orange_cones]
    # #         start_center = np.mean(orange_pos[:4], axis=0) if len(orange_pos) >= 4 else None
            
    # #     # Determine track direction by sorting cones
    # #     # For typical track: sort by x-coordinate (if track is mostly horizontal)
    # #     blue_sorted = sorted(blue_pos, key=lambda p: p[0])
    # #     yellow_sorted = sorted(yellow_pos, key=lambda p: p[0])
        
    # #     # Ensure both sides have same number of points
    # #     min_length = min(len(blue_sorted), len(yellow_sorted))
    # #     blue_sorted = blue_sorted[:min_length]
    # #     yellow_sorted = yellow_sorted[:min_length]
        
    # #     # Calculate midpoints
    # #     midpoints = []
    # #     for b, y in zip(blue_sorted, yellow_sorted):
    # #         midpoint = ((b[0] + y[0]) / 2, (b[1] + y[1]) / 2)
    # #         midpoints.append(midpoint)
        
    # #     # Simple smoothing by averaging with neighbors
    # #     smoothed = []
    # #     for i in range(len(midpoints)):
    # #         if i == 0 or i == len(midpoints) - 1:
    # #             smoothed.append(midpoints[i])
    # #         else:
    # #             x = (midpoints[i-1][0] + midpoints[i][0] + midpoints[i+1][0]) / 3
    # #             y = (midpoints[i-1][1] + midpoints[i][1] + midpoints[i+1][1]) / 3
    # #             smoothed.append((x, y))
        
    # #     return smoothed
    
    
    
if __name__ == "__main__":
    
    
    world = Box2D.b2World((0,0))
        
    t = racingTrack(world=world)  # Example instantiation

    t.load_from_csv("tracks/random_track.csv")  # Example method call
    # print(t.get_all_cones())  # Example method call
        
    print(t.cones[0].get_color())  # Example method call


        
    
    