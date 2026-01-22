from enum import Enum
from Box2D import b2CircleShape, b2FixtureDef

# Cone type enum
class ConeType(Enum):
    BLUE = 'blue'
    YELLOW = 'yellow'
    BIG_ORANGE = 'big_orange'


CONE_PROPERTIES = {
    ConeType.BLUE: {
        "radius": 0.10,
        "color": (0, 102, 204),
    },
    ConeType.YELLOW: {
        "radius": 0.10,
        "color": (255, 204, 0),
    },
    ConeType.BIG_ORANGE: {
        "radius": 0.25,
        "color": (255, 102, 0),
    },
}
class Cone:
    """
    Static cone object in the simulation world.
    Owns its Box2D body.
    """

    def __init__(self, world, cone_type: ConeType, position: tuple[float, float]):
        self.world = world
        self.cone_type = cone_type

        props = CONE_PROPERTIES[cone_type]
        self.radius = props["radius"]
        self.color = props["color"]

        self.body = self._create_body(position)

    def _create_body(self, position):
        body = self.world.CreateStaticBody(
            position=position,
            fixtures=b2FixtureDef(
                shape=b2CircleShape(radius=self.radius),
                friction=0.1,  # Low friction - car slides off easily
                restitution=0.8,  # High restitution - bounces car away
            ),
        )
        body.userData = self
        return body



    def get_color(self):
        return self.color

    # -------------------------------
    # Lifecycle
    # -------------------------------

    def destroy(self):
        if self.body is not None:
            self.world.DestroyBody(self.body)
            self.body = None
