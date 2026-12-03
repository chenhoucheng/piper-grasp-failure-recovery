"""Three-way placement decision from camera-derived tabletop cuboid fits only."""
import numpy as np
from simulation.open_tabletop.recovery_perception import footprint,TABLE_Z


def evaluate_placement(bodies,goal_bounds):
    info=dict(valid_observations=len(bodies),required_recent_observations=5,
              inner_margin_m=.002,outer_confirmation_margin_m=.002)
    if len(bodies)<5:return 'UNKNOWN',info
    recent=bodies[-5:];centers=np.asarray([b['center_m'] for b in recent])
    stable=float(np.ptp(centers,axis=0).max())
    on_table=all(abs(b['bottom_z_m']-TABLE_Z)<=.004 for b in recent)
    same_face=len({b['height_m'] for b in recent})==1
    info.update(center_span_m=stable,resting_from_rgbd=on_table,same_face=same_face)
    if stable>=.003 or not on_table or not same_face:return 'UNKNOWN',info
    bounds=np.asarray(goal_bounds)
    polygons=[footprint(b) for b in recent]
    inside=all((p>bounds[0]+.002).all() and (p<bounds[1]-.002).all() for p in polygons)
    outside=all((p<bounds[0]-.002).any() or (p>bounds[1]+.002).any() for p in polygons)
    info.update(all_recent_footprints_inside=inside,all_recent_footprints_clearly_outside=outside,
                centers_m=centers.tolist())
    return ('SUCCESS' if inside else 'MISPLACED' if outside else 'UNKNOWN'),info
