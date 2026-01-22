"""
Collision detection for car-cone interactions.
"""

from Box2D import b2ContactListener
import numpy as np

class CollisionDetector(b2ContactListener):
    """
    Detects collisions between car and cones.
    Used to track collision events and apply penalties.
    """
    
    def __init__(self, env):
        """
        Initialize collision detector.
        
        Args:
            env: Reference to the environment for tracking collisions
        """
        b2ContactListener.__init__(self)
        self.env = env
        self.collision_count = 0
    
    def BeginContact(self, contact):
        """Called when two fixtures begin to touch"""
        self._handle_contact(contact, True)
    
    def EndContact(self, contact):
        """Called when two fixtures cease to touch"""
        self._handle_contact(contact, False)
    
    def _handle_contact(self, contact, begin):
        """
        Handle collision event.
        Check if collision is between car and cone.
        """
        u1 = contact.fixtureA.body.userData
        u2 = contact.fixtureB.body.userData
        
        car = None
        cone = None
        
        # Identify car and cone from contact
        # Check if either body has cone_type (is a cone)
        if hasattr(u1, 'cone_type'):
            cone = u1
            # Other body could be car or wheel
            if u2 is self.env.car or u2 is self.env.car.hull:
                car = self.env.car
            else:
                # Check if it's a wheel (wheels don't have userData or are part of car)
                for wheel in self.env.car.wheels:
                    if u2 is wheel:
                        car = self.env.car
                        break
        elif hasattr(u2, 'cone_type'):
            cone = u2
            # Other body could be car or wheel
            if u1 is self.env.car or u1 is self.env.car.hull:
                car = self.env.car
            else:
                # Check if it's a wheel
                for wheel in self.env.car.wheels:
                    if u1 is wheel:
                        car = self.env.car
                        break
        
        # Check if it's a car-cone collision
        if car is None or cone is None:
            return
        
        if begin:
            # Collision started
            self.collision_count += 1
            self.env.collision_detected = True
            print(f"Collision with {cone.cone_type.value} cone! Total collisions: {self.collision_count}")
        else:
            # Collision ended
            print(f"Left {cone.cone_type.value} cone")


class RaycastCollisionDetector:
    """
    Alternative: Use raycast to detect nearby cones without physical collision.
    Useful if you want to detect proximity without getting stuck.
    """
    
    def __init__(self, world, car, detection_radius=2.0):
        """
        Initialize raycast detector.
        
        Args:
            world: Box2D world
            car: Car object with hull
            detection_radius: Distance to detect cones around car
        """
        self.world = world
        self.car = car
        self.detection_radius = detection_radius
    
    def get_nearby_cones(self, num_rays=16):
        """
        Cast rays around the car to detect nearby cones.
        
        Args:
            num_rays: Number of rays to cast in circle around car
            
        Returns:
            List of detected cones
        """
        detected_cones = []
        car_pos = self.car.hull.position
        
        # Cast rays in circle around car
        for i in range(num_rays):
            angle = (2 * 3.14159 * i) / num_rays
            
            # Ray direction
            dx = self.detection_radius * np.cos(angle)
            dy = self.detection_radius * np.sin(angle)
            
            # Raycast
            point1 = car_pos
            point2 = (car_pos[0] + dx, car_pos[1] + dy)
            
            def ray_callback(fixture, point, normal, fraction):
                body = fixture.body
                if hasattr(body.userData, 'cone_type'):  # Is a cone
                    detected_cones.append(body.userData)
                return 1.0  # Continue raycast
            
            self.world.RayCast(ray_callback, point1, point2)
        
        return detected_cones
    
    def is_collision_nearby(self):
        """Check if any cones are nearby"""
        return len(self.get_nearby_cones()) > 0
