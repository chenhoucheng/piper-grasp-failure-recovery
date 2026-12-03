"""Build an open flat table with the original calibrated Piper wrist model."""
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
if sys.platform=='win32':sys.path.insert(0,str(ROOT/'.work_week1/mujoco340_local'))
import mujoco
import numpy as np
from PIL import Image
from simulation.sensor_only.active_observation import inverse_camera_pose,look_at
from simulation.sensor_only.perception import camera_pose

OUT=ROOT/'simulation/training_results'/os.environ.get('OPEN_TABLETOP_REPORT','gemini2_open_tabletop_v1_20261114')
RAW=Path(os.environ.get('OPEN_TABLETOP_RAW',ROOT/'simulation_hub/generated_scene')).expanduser()

def build():
    OUT.mkdir(parents=True,exist_ok=True);RAW.mkdir(parents=True,exist_ok=True)
    model_dir=os.environ.get('PIPER_SCENE_SOURCE_DIR')
    if not model_dir:raise ValueError('Set PIPER_SCENE_SOURCE_DIR to the licensed model source directory')
    source=Path(model_dir).expanduser()
    robot=ET.fromstring((source/'robot_sdk0_rgb.xml').read_bytes())
    # Original Piper fingers, no hypothetical extension or carrier/support plate.
    assert not any('tip_link' in g.get('name','') for g in robot.findall('.//geom'))
    assets={p.relative_to(source).as_posix():p.read_bytes() for p in (source/'assets').rglob('*') if p.is_file()}
    assets['robot_sdk0_rgb.xml']=ET.tostring(robot,encoding='utf8')
    scene='''<mujoco model="piper_open_tabletop_v1">
    <include file="robot_sdk0_rgb.xml"/>
    <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
    <visual><global offwidth="1280" offheight="720"/><headlight ambient=".55 .55 .55" diffuse=".5 .5 .5"/></visual>
    <statistic center=".28 0 .15" extent=".65"/>
    <worldbody>
      <light pos=".3 -.4 1" dir="0 0 -1"/>
      <geom name="open_table" type="box" pos=".32 0 -.026" size=".50 .48 .025" rgba=".30 .39 .46 1" friction=".8 .01 .001"/>
      <geom name="goal_mark" type="box" pos=".28 .13 -.0008" size=".065 .055 .0001" rgba=".1 .65 .45 1" contype="0" conaffinity="0"/>
      <body name="block" pos=".30 .275 .018"><freejoint name="block_free"/>
        <geom name="block_geom" type="box" size=".024 .016 .018" mass=".025" rgba=".98 .82 .08 1" friction="1.2 .01 .001" condim="4" solref=".008 1"/>
      </body>
      <camera name="overview" pos=".82 -.82 .68" xyaxes=".707 .707 0 -.38 .38 .84" fovy="45"/>
    </worldbody></mujoco>'''
    if os.environ.get('OPEN_TABLETOP_CONTACT_V2')=='1':
        scene=scene.replace('</mujoco>','''<contact><pair geom1="block_geom" geom2="open_table" condim="4"
          friction="1.2 1.2 .01 .001 .001" solref=".004 1" solimp=".9 .95 .001 .5 2"/></contact></mujoco>''')
    model=mujoco.MjModel.from_xml_string(scene,assets=assets)
    model.vis.quality.offsamples=0
    # Reuse the existing measured hand-eye extrinsics and pinhole profile unchanged.
    calibration=Path(os.environ.get('PIPER_SCENE_CALIBRATION',ROOT/'simulation_hub/configs/calibration.json')).expanduser()
    cal=json.loads(calibration.read_text(encoding='utf8'))
    # Fixed workcell survey pose, not an object-pose-dependent initialization.
    answer=dict(q_goal_deg=[58.44912938126098,98.70793569629433,-73.72949637573315,-34.852940857078785,54.941131086982644,73.08183201357674])
    data=mujoco.MjData(model);data.qpos[:6]=np.radians(answer['q_goal_deg']);data.qpos[6:8]=[.035,-.035]
    data.qpos[8:15]=[.30,.275,.018,1,0,0,0];data.ctrl[:6]=data.qpos[:6];data.ctrl[6]=.035
    mujoco.mj_forward(model,data)
    flange=camera_pose(answer['q_goal_deg'],cal)@np.linalg.inv(cal['T_sdk_flange_from_rgb_optical'])
    cam=model.camera('gemini2_rgb_calibrated').id
    camera_rotation=data.cam_xmat[cam].reshape(3,3)@np.diag([1,-1,-1])
    optical=camera_pose(answer['q_goal_deg'],cal)
    match=dict(position_error_m=float(np.linalg.norm(data.cam_xpos[cam]-optical[:3,3])),
               rotation_max_error=float(np.max(abs(camera_rotation-optical[:3,:3]))))
    geoms=[]
    for i in range(model.ngeom):
        body=model.body(int(model.geom_bodyid[i])).name
        if body in ('link7','link8') and model.geom_contype[i]:
            geoms.append(dict(id=i,body=body,type=int(model.geom_type[i]),size=model.geom_size[i].tolist(),
                flange_point=((data.geom_xpos[i]-flange[:3,3])@flange[:3,:3]).tolist()))
    mujoco.mj_saveModel(model,str(RAW/'scene.mjb'))
    np.savez(RAW/'initial.npz',qpos=data.qpos,ctrl=data.ctrl)
    (RAW/'scene.xml').write_text(scene,encoding='utf8')
    (RAW/'robot.xml').write_bytes(assets['robot_sdk0_rgb.xml'])
    (OUT/'calibration.json').write_text(json.dumps(cal,indent=2),encoding='utf8')
    info=dict(root=str(RAW),initial_q_deg=answer['q_goal_deg'],camera_match=match,
              original_finger_collisions=geoms,block_size_m=[.048,.032,.036],goal_xy_m=[.28,.13],
              handeye_unchanged=True,finger_extension_mm=0,box_walls=0,carrier=0,source_robot=str(source/'robot_sdk0_rgb.xml'),
              explicit_block_table_pair=os.environ.get('OPEN_TABLETOP_CONTACT_V2')=='1',
              model_sha256=__import__('hashlib').sha256((RAW/'scene.mjb').read_bytes()).hexdigest())
    (OUT/'scene_preflight.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    with mujoco.Renderer(model,height=720,width=1280) as renderer:
        for camera in ['gemini2_rgb_calibrated','overview']:
            renderer.update_scene(data,camera=camera)
            Image.fromarray(renderer.render()).save(OUT/(camera+'_initial.jpg'))
    print(json.dumps(info),flush=True)

if __name__=='__main__':build()
