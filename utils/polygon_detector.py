"""
Irregular polygon detection for cone regions.
Uses ray casting algorithm for point-in-polygon detection.
"""

import numpy as np
from typing import List, Tuple


class IrregularPolygon:
    """
    Represents an irregular polygon created from cone positions.
    Supports point-in-polygon detection and polygon operations.
    """
    
    def __init__(self, vertices: List[Tuple[float, float]]):
        """
        Initialize polygon from vertices.
        
        Args:
            vertices: List of (x, y) tuples representing polygon vertices
                     in order (clockwise or counter-clockwise)
        """
        if len(vertices) < 3:
            raise ValueError("Polygon must have at least 3 vertices")
        
        # Remove duplicate vertices (same position)
        unique_vertices = []
        for v in vertices:
            # Check if this vertex is not already in the list (within small tolerance)
            is_duplicate = False
            for uv in unique_vertices:
                dist = np.sqrt((v[0] - uv[0])**2 + (v[1] - uv[1])**2)
                if dist < 0.01:  # Tolerance: 1cm
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_vertices.append(v)
        
        if len(unique_vertices) < 3:
            raise ValueError(f"Polygon must have at least 3 unique vertices (got {len(unique_vertices)})")
        
        self.vertices = np.array(unique_vertices, dtype=np.float32)
        self.num_vertices = len(self.vertices)
        self._compute_bounds()
    
    def _compute_bounds(self):
        """Compute bounding box for quick rejection tests"""
        self.min_x = np.min(self.vertices[:, 0])
        self.max_x = np.max(self.vertices[:, 0])
        self.min_y = np.min(self.vertices[:, 1])
        self.max_y = np.max(self.vertices[:, 1])
    
    def is_point_inside(self, point: Tuple[float, float]) -> bool:
        """
        Ray casting algorithm for point-in-polygon detection.
        Cast a ray from the point to infinity and count intersections.
        Odd number of intersections = inside, even = outside.
        
        Args:
            point: (x, y) tuple to test
            
        Returns:
            True if point is inside polygon, False otherwise
        """
        x, y = point
        
        # Quick bounding box check
        if not (self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y):
            # print("HEllo")
            return False
        
        # Ray casting algorithm - cast a ray to the right (positive X direction)
        inside = False
        
        for i in range(self.num_vertices):
            x1, y1 = self.vertices[i]
            x2, y2 = self.vertices[(i + 1) % self.num_vertices]
            
            
            # Check if edge crosses the horizontal line at y
            # Must ensure y1 != y2 (horizontal edges don't cross vertical rays)
            if ((y1 > y) != (y2 > y)):
                # Calculate x coordinate of intersection
                # Using the line equation: x_intersection = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                x_intersection = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                # print(f"Edge from ({x1}, {y1}) to ({x2}, {y2}) crosses at x={x_intersection}")
                # If point is to the left of intersection, count it
                if x < x_intersection:
                    inside = not inside

        return inside
    
    def are_points_inside(self, points: List[Tuple[float, float]]) -> List[bool]:
        """
        Check multiple points at once.
        
        Args:
            points: List of (x, y) tuples
            
        Returns:
            List of boolean values for each point
        """
        return [self.is_point_inside(point) for point in points]
    
    def are_points_inside_vectorized(self, points: np.ndarray) -> np.ndarray:
        """
        Vectorized point-in-polygon test using numpy.
        
        Args:
            points: (N, 2) numpy array of (x, y) points
            
        Returns:
            (N,) boolean array
        """
        if len(self.vertices) < 3:
            return np.zeros(len(points), dtype=bool)
        
        # Convert vertices to numpy
        verts = np.array(self.vertices)
        
        # Ray casting algorithm vectorized
        x, y = points[:, 0], points[:, 1]
        n = len(verts)
        
        # Initialize result
        inside = np.zeros(len(points), dtype=bool)
        
        # Vectorized ray casting
        for i in range(n):
            j = (i + 1) % n
            xi, yi = verts[i]
            xj, yj = verts[j]
            
            # Check if point is between y-coordinates
            mask = ((yi > y) != (yj > y))
            
            if np.any(mask):
                # Compute x intersection
                x_intersect = (xj - xi) * (y[mask] - yi) / (yj - yi) + xi
                
                # Flip inside flag where x_intersect > x
                inside[mask] ^= (x_intersect > x[mask])
        
        return inside
    
    def point_distance_to_edge(self, point: Tuple[float, float]) -> float:
        """
        Calculate minimum distance from point to polygon edge.
        Useful for checking how close a point is to the boundary.
        
        Args:
            point: (x, y) tuple
            
        Returns:
            Minimum distance to any edge (negative if inside)
        """
        x, y = point
        min_dist = float('inf')
        
        for i in range(self.num_vertices):
            x1, y1 = self.vertices[i]
            x2, y2 = self.vertices[(i + 1) % self.num_vertices]
            
            # Distance from point to line segment
            dist = self._point_to_segment_distance(x, y, x1, y1, x2, y2)
            min_dist = min(min_dist, dist)
        
        # Return negative distance if inside (convention)
        if self.is_point_inside(point):
            return -min_dist
        return min_dist
    
    @staticmethod
    def _point_to_segment_distance(px: float, py: float, 
                                   x1: float, y1: float, 
                                   x2: float, y2: float) -> float:
        """Calculate perpendicular distance from point to line segment"""
        dx = x2 - x1
        dy = y2 - y1
        
        if dx == 0 and dy == 0:
            return np.sqrt((px - x1) ** 2 + (py - y1) ** 2)
        
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy
        
        return np.sqrt((px - closest_x) ** 2 + (py - closest_y) ** 2)
    
    def get_centroid(self) -> Tuple[float, float]:
        """Calculate the centroid (center) of the polygon"""
        return (np.mean(self.vertices[:, 0]), np.mean(self.vertices[:, 1]))
    
    def get_area(self) -> float:
        """Calculate polygon area using shoelace formula"""
        x = self.vertices[:, 0]
        y = self.vertices[:, 1]
        
        # Shoelace formula
        area = 0.5 * abs(sum(x[i] * y[(i + 1) % len(x)] - 
                            x[(i + 1) % len(x)] * y[i] for i in range(len(x))))
        return area


class ConePolygonDetector:
    """
    Detects cones inside/outside a polygon defined by cone positions.
    """
    
    def __init__(self, cones_for_boundary: List):
        """
        Initialize detector with cones that define the boundary.
        
        Args:
            cones_for_boundary: List of Cone objects to form the polygon boundary
        """
        if len(cones_for_boundary) < 3:
            raise ValueError("Need at least 3 cones to define polygon")
        
        # Extract positions from cones
        vertices = [(cone.body.position[0], cone.body.position[1]) 
                   for cone in cones_for_boundary]
        
        # Sort vertices by angle from centroid to create proper polygon
        vertices = self._sort_vertices_by_angle(vertices)
        
        self.polygon = IrregularPolygon(vertices)
        self.boundary_cones = cones_for_boundary
    
    @staticmethod
    def _sort_vertices_by_angle(vertices: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        Sort vertices by angle from centroid to ensure proper polygon ordering.
        This prevents self-intersecting polygons.
        
        Uses atan2 for proper angle calculation in all quadrants.
        """
        vertices = np.array(vertices)
        centroid = np.mean(vertices, axis=0)
        
        # Calculate angles from centroid to each vertex
        # atan2(y, x) gives angle in radians from -π to π
        angles = np.arctan2(vertices[:, 1] - centroid[1], 
                           vertices[:, 0] - centroid[0])
        
        # Sort indices by angle (counter-clockwise from +x axis)
        sorted_indices = np.argsort(angles)
        
        # Return sorted vertices as list of tuples
        sorted_vertices = [tuple(vertices[i]) for i in sorted_indices]
        
        return sorted_vertices
    
    def is_cone_inside(self, cone) -> bool:
        """
        Check if a cone is inside the polygon.
        
        Args:
            cone: Cone object
            
        Returns:
            True if cone is inside polygon, False otherwise
        """
        pos = (cone.body.position[0], cone.body.position[1])
        return self.polygon.is_point_inside(pos)
    
    def get_cones_inside(self, cones: List) -> List:
        """
        Filter cones to only those inside the polygon.
        
        Args:
            cones: List of Cone objects
            
        Returns:
            List of cones that are inside the polygon
        """
        return [cone for cone in cones if self.is_cone_inside(cone)]
    
    def get_cones_outside(self, cones: List) -> List:
        """
        Filter cones to only those outside the polygon.
        
        Args:
            cones: List of Cone objects
            
        Returns:
            List of cones that are outside the polygon
        """
        return [cone for cone in cones if not self.is_cone_inside(cone)]
