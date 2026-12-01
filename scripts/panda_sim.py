"""Panda rigid-body pushing scene: MuJoCo physics, Rust task control, native viewer.

Run scripts/simulate.sh. Headless: scripts/simulate.sh --headless --seconds 16
Space pauses, R resets, and N requests one control interval in the native viewer.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import struct
import threading
import time
import xml.etree.ElementTree as ET
import zlib

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / 'vendor/mujoco_menagerie/franka_emika_panda'
HOME = np.array([0., -.4, 0., -2., 0., 1.6, .7854])


def png_bytes(pixels):
    height, width, _ = pixels.shape
    def chunk(kind, data):
        return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff)
    raw = b''.join(b'\x00' + row.tobytes() for row in pixels)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, level=1)) + chunk(b'IEND', b''))


def snapshot(sim, path):
    """Render the actual physics state, without involving the native viewer."""
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.35, 0., .20]
    camera.distance, camera.azimuth, camera.elevation = 1.8, 135, -25
    with mujoco.Renderer(sim.model, 800, 1200) as renderer:
        renderer.update_scene(sim.data, camera=camera)
        pixels = renderer.render()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(pixels))


def make_model(block_xy=(.50, 0.), goal_xy=(.65, .10), tool_contact=True):
    """Extend an untouched, licensed Menagerie model in memory."""
    if not (ARM / 'panda.xml').exists():
        raise FileNotFoundError('Panda model missing. Run sh scripts/setup_sim.sh first.')
    root = ET.parse(ARM / 'panda.xml').getroot()
    root.find('compiler').set('meshdir', str(ARM / 'assets'))
    root.find('option').set('timestep', '0.002')
    for key in root.findall('keyframe'):
        root.remove(key)  # Upstream keys predate the added free body.
    hand = root.find(".//body[@name='hand']")
    ET.SubElement(hand, 'site', name='push_tip', pos='0 0 0.14', size='.004', rgba='0 0 0 0')
    for name, kind, pos, size in [
            ('push_tool', 'sphere', '0 0 .14', '.018'),
            ('push_shaft', 'cylinder', '0 0 .08', '.009 .06')]:
        ET.SubElement(hand, 'geom', name=name, type=kind, pos=pos, size=size,
                      rgba='.25 .3 .35 1', mass='.025', friction='.5 .005 .0001',
                      contype='1' if tool_contact else '0', conaffinity='1' if tool_contact else '0')
    world = root.find('worldbody')
    ET.SubElement(world, 'light', pos='0 -1 2.5', dir='.2 .3 -1', diffuse='.8 .8 .8', castshadow='true')
    ET.SubElement(world, 'light', pos='1 1 2', dir='-.3 -.3 -1', diffuse='.35 .35 .35')
    ET.SubElement(world, 'geom', name='table', type='box', pos='.45 0 -.035',
                  size='.8 .6 .035', rgba='.68 .64 .56 1', friction='.45 .005 .0001')
    ET.SubElement(world, 'geom', name='ground', type='plane', pos='0 0 -.75',
                  size='3 3 .1', rgba='.24 .26 .28 1')
    ET.SubElement(world, 'geom', name='goal_marker', type='cylinder',
                  pos=f'{goal_xy[0]} {goal_xy[1]} .0005', size='.045 .0005',
                  rgba='.25 .6 .35 .45', contype='0', conaffinity='0')
    body = ET.SubElement(world, 'body', name='block', pos=f'{block_xy[0]} {block_xy[1]} .026')
    ET.SubElement(body, 'freejoint', name='block_free')
    ET.SubElement(body, 'geom', name='block_geom', type='box', size='.025 .025 .025',
                  mass='.10', rgba='.65 .25 .16 1', friction='.35 .005 .0001')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='800')
    ET.SubElement(visual, 'quality', shadowsize='2048')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    data.qpos[:7] = HOME
    data.ctrl[:7] = HOME
    data.ctrl[7] = 0  # Close fingers; push with the attached tool.
    mujoco.mj_forward(model, data)
    return model, data


class RustController:
    def __init__(self):
        self.process = subprocess.Popen([str(ROOT / 'target/debug/panda-controller')],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def target(self, data, tip, block, goal):
        values = [data.time, *tip, *block[:2], *goal]
        self.process.stdin.write(' '.join(map(str, values)) + '\n')
        self.process.stdin.flush()
        reply = self.process.stdout.readline().split()
        if len(reply) != 4:
            raise RuntimeError('Rust controller exited or returned an invalid command')
        return np.array(list(map(float, reply[:3]))), reply[3]

    def reset(self):
        self.process.stdin.write('reset\n')
        self.process.stdin.flush()
        if self.process.stdout.readline().strip() != 'reset':
            raise RuntimeError('Rust reset failed')

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)
        finally:
            self.process.stdout.close()


class Simulation:
    def __init__(self, goal=(.65, .10), block=(.50, 0.), tool_contact=True):
        self.goal = np.array(goal)
        self.model, self.data = make_model(block, goal, tool_contact)
        self.initial_qpos = self.data.qpos.copy()
        self.controller = RustController()
        self.tip_id = self.model.site('push_tip').id
        self.block_id = self.model.body('block').id
        self.block_geom = self.model.geom('block_geom').id
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)
        # Downward tool orientation with fixed yaw, initialized from Panda HOME.
        self.orientation = self.data.site_xmat[self.tip_id].reshape(3, 3).copy()
        self.command = HOME.copy()
        self.rows = []
        self.contacts = 0
        self.max_force = 0.
        self.phase = 'ready'

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial_qpos
        self.data.ctrl[:7] = HOME
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self.command = HOME.copy()
        self.rows.clear()
        self.contacts = 0
        self.max_force = 0.
        self.phase = 'ready'

    def control_step(self):
        m, d = self.model, self.data
        tip = d.site_xpos[self.tip_id].copy()
        block = d.xpos[self.block_id].copy()
        target, self.phase = self.controller.target(d, tip, block, self.goal)
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.tip_id)
        rotation = d.site_xmat[self.tip_id].reshape(3, 3)
        orientation_error = sum(np.cross(rotation[:, i], self.orientation[:, i]) for i in range(3)) * .5
        jac = np.vstack((self.jacp[:, :7], self.jacr[:, :7]))
        velocity = np.r_[np.clip(4 * (target - tip), -.12, .12), 3 * orientation_error]
        joint_velocity = jac.T @ np.linalg.solve(jac @ jac.T + .002 * np.eye(6), velocity)
        joint_velocity = np.clip(joint_velocity, -.7, .7)
        # Integrate a reference trajectory; resetting the reference to measured
        # joints each frame would repeatedly discard the actuator tracking error.
        self.command = np.clip(self.command + joint_velocity * .02,
                               d.qpos[:7] - .12, d.qpos[:7] + .12)
        self.command = np.clip(self.command,
                               m.jnt_range[:7, 0] + .01, m.jnt_range[:7, 1] - .01)
        d.ctrl[:7] = self.command
        d.ctrl[7] = 0
        # Bias-force compensation is applied only to the robot, never to the block.
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        for _ in range(10):
            mujoco.mj_step(m, d)
            for contact_index in range(d.ncon):
                contact = d.contact[contact_index]
                if self.block_geom not in [contact.geom1, contact.geom2]:
                    continue
                other = contact.geom2 if contact.geom1 == self.block_geom else contact.geom1
                if m.geom_bodyid[other] in [0, self.block_id]:
                    continue
                self.contacts += 1
                force = np.zeros(6)
                mujoco.mj_contactForce(m, d, contact_index, force)
                self.max_force = max(self.max_force, float(np.linalg.norm(force[:3])))
        if not np.all(np.isfinite(d.qpos)):
            raise RuntimeError('Simulation became nonfinite')
        self.rows.append([float(d.time), self.phase, *d.site_xpos[self.tip_id],
                          *d.xpos[self.block_id], *target, *d.qpos[:7], *d.ctrl[:7]])

    def report(self):
        joint = self.model.joint('block_free').qposadr[0]
        start = self.initial_qpos[joint:joint+2]
        block = self.data.xpos[self.block_id]
        error = float(np.linalg.norm(block[:2] - self.goal))
        dof = self.model.joint('block_free').dofadr[0]
        speed = float(np.linalg.norm(self.data.qvel[dof:dof+3]))
        return {'sim_seconds': float(self.data.time), 'phase': self.phase,
                'block_start': start.tolist(), 'block_final': block.tolist(),
                'goal': self.goal.tolist(), 'goal_error_m': error,
                'block_displacement_m': float(np.linalg.norm(block[:2] - start)),
                'robot_block_contact_samples': self.contacts,
                'max_contact_force_n': self.max_force, 'block_speed_m_s': speed,
                'success': error < .035 and speed < .02,
                'controller': 'hand-written Rust baseline; no learned dynamics',
                'mujoco_version': mujoco.__version__}

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'result.json').write_text(json.dumps(self.report(), indent=2))
        with (folder / 'trajectory.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['time', 'phase', 'tip_x', 'tip_y', 'tip_z', 'block_x', 'block_y', 'block_z',
                             'target_x', 'target_y', 'target_z',
                             *[f'q{i}' for i in range(1, 8)], *[f'ctrl{i}' for i in range(1, 8)]])
            writer.writerows(self.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float, default=16., help='Headless duration in simulated seconds')
    parser.add_argument('--goal', type=float, nargs=2, default=(.65, .10))
    parser.add_argument('--block', type=float, nargs=2, default=(.50, 0.))
    parser.add_argument('--no-tool-contact', action='store_true', help='Contact ablation; diagnostic only')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/panda')
    parser.add_argument('--snapshot', type=Path, help='Save a PNG of the final physical scene')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be finite and positive')
    if not np.all(np.isfinite([*args.goal, *args.block])):
        parser.error('Goal and block coordinates must be finite')
    sim = Simulation(args.goal, args.block, not args.no_tool_contact)
    try:
        if args.headless:
            for _ in range(round(args.seconds / .02)):
                sim.control_step()
        else:
            import mujoco.viewer
            paused, reset, single = False, False, False
            key_lock = threading.Lock()

            def keypress(key):
                nonlocal paused, reset, single
                with key_lock:
                    if key == 32: paused = not paused
                    elif key in [82, 114]: reset = True
                    elif key in [78, 110]: single = True

            print('Space: pause/resume | R: reset | N: single control step | close window: quit', flush=True)
            with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keypress) as viewer:
                viewer.cam.lookat[:] = [.35, 0., .20]
                viewer.cam.distance = 1.8
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -25
                while viewer.is_running():
                    began = time.monotonic()
                    with key_lock:
                        if reset: sim.reset(); reset = False
                        if not paused or single: sim.control_step(); single = False
                    viewer.sync()
                    time.sleep(max(0., .02 - (time.monotonic() - began)))
        sim.save(args.output)
        if args.snapshot:
            snapshot(sim, args.snapshot)
        print(json.dumps(sim.report(), indent=2))
    finally:
        sim.controller.close()


if __name__ == '__main__':
    main()
