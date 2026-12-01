"""Physical integration tests; no display or cloud compute required."""
import unittest
import numpy as np
from panda_sim import Simulation


class PhysicsTests(unittest.TestCase):
    def run_scene(self, **kwargs):
        sim = Simulation(**kwargs)
        try:
            for _ in range(800):
                sim.control_step()
            result = sim.report()
            self.assertTrue(np.all(np.isfinite(sim.data.qpos)))
            return result
        finally:
            sim.controller.close()

    def test_actuated_robot_moves_block_into_goal(self):
        result = self.run_scene()
        self.assertTrue(result['success'], result)
        self.assertGreater(result['block_displacement_m'], .10)
        self.assertGreater(result['robot_block_contact_samples'], 0)
        self.assertGreater(result['max_contact_force_n'], 0)

    def test_removing_tool_contacts_removes_block_motion(self):
        result = self.run_scene(tool_contact=False)
        self.assertFalse(result['success'])
        self.assertLess(result['block_displacement_m'], .001)
        self.assertEqual(result['robot_block_contact_samples'], 0)

    def test_alternative_goal(self):
        result = self.run_scene(goal=(.63, -.09))
        self.assertTrue(result['success'], result)

    def test_reset_restores_pose_and_controller(self):
        sim = Simulation()
        try:
            for _ in range(100):
                sim.control_step()
            sim.reset()
            np.testing.assert_allclose(sim.data.qpos, sim.initial_qpos)
            self.assertEqual(sim.data.time, 0.)
            self.assertEqual(sim.contacts, 0)
            self.assertEqual(sim.rows, [])
            sim.control_step()
            self.assertEqual(sim.phase, 'approach')
        finally:
            sim.controller.close()


if __name__ == '__main__':
    unittest.main()
