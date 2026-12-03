"""Select a post-release view from admitted measured q and visual task memory."""
from simulation.open_tabletop.roll_observation_planner_v4 import propose

def select_view(bridge,actor,legacy_goal,goal_bounds):
    anchor=bridge.observe('post_retreat_observation_anchor')
    def plan():
        sample=bridge.joint_feedback();now=bridge.controller_time_ns()
        answer=propose(actor.cal,legacy_goal,sample['q_deg'],goal_bounds)
        answer.update(current_joint_sample_id=sample['sample_id'],planning_joint_source_ns=sample['time_ns'],planning_query_controller_ns=now,
            goal_source_frame_id=next(e['frame_id'] for e in reversed(actor.events) if e['event']=='DESTINATION_FOUND_FROM_WRIST_RGBD'))
        return answer
    choice=bridge.compute(plan)
    actor.log('POST_RELEASE_VIEW_FROM_CAMERA_GOAL_AND_CURRENT_Q',anchor,choice=choice,
        purpose='observe placement only;not a grasp authorization or failure confirmation')
    return choice['chosen']['q_goal_deg']
