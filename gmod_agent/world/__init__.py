"""Map knowledge from the BSP files the client already has: geometry, a walkable grid, a path
planner with actions, line of sight, hazards, and which map we're on.

    gamefs   finds and reads game files in place (GMA addons, VPKs, loose files) and the map catalog
    bsp      MapGeometry: collision triangles, volumes, entities, point contents, ray casts
    navgrid  the exact walkable grid (floors, walk edges, drops, jumps, gap jumps, ladders, doors)
    navmesh  areas, portals, A* and the funnel; runtime blocks, exposure and door states
    navvis   bit voxels for batched line of sight
    mapnav   MapNav, the facade the navigator uses (see its docs for the API and conventions)
    mapid    identify(): the map from eye positions
    render   top-down debug pictures; cli: `gmod-agent map`
    synth    tiny synthetic maps written as real BSP files, for tests

Only what a player can see: switched-off traps are ordinary floor, and doors behind traitor
buttons or hidden logic are locked.
"""

from .mapid import identify
from .mapnav import MapNav, eye_to_feet, pixel_ray

__all__ = ["MapNav", "eye_to_feet", "identify", "pixel_ray"]
