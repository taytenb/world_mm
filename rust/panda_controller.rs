//! Physical-scene baseline. It consumes observed poses, not symbolic task bits.
//! This controller is deliberately hand-written; no learned dynamics are claimed.
use std::io::{self, BufRead, Write};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Lift,
    Approach,
    Lower,
    Push,
    Retreat,
    Done,
}

struct Controller {
    phase: Phase,
    behind: [f64; 2],
    direction: [f64; 2],
    phase_started: f64,
}
impl Controller {
    fn new() -> Self {
        Self {
            phase: Phase::Lift,
            behind: [0.; 2],
            direction: [1., 0.],
            phase_started: 0.,
        }
    }
    fn update(
        &mut self,
        time: f64,
        tip: [f64; 3],
        block: [f64; 2],
        goal: [f64; 2],
    ) -> ([f64; 3], &'static str) {
        let distance = (goal[0] - block[0]).hypot(goal[1] - block[1]);
        if distance < 0.025 && self.phase != Phase::Done {
            self.phase = Phase::Retreat;
        }
        let mut target = [tip[0], tip[1], 0.20];
        match self.phase {
            Phase::Lift => {
                if tip[2] > 0.18 {
                    self.direction = [
                        (goal[0] - block[0]) / distance.max(1e-6),
                        (goal[1] - block[1]) / distance.max(1e-6),
                    ];
                    self.behind = [
                        block[0] - 0.09 * self.direction[0],
                        block[1] - 0.09 * self.direction[1],
                    ];
                    self.phase = Phase::Approach;
                    self.phase_started = time;
                }
            }
            Phase::Approach => {
                target = [self.behind[0], self.behind[1], 0.20];
                if (tip[0] - target[0]).hypot(tip[1] - target[1]) < 0.008 {
                    self.phase = Phase::Lower;
                    self.phase_started = time;
                }
            }
            Phase::Lower => {
                target = [self.behind[0], self.behind[1], 0.029];
                if (tip[2] - 0.029).abs() < 0.005 {
                    self.phase = Phase::Push;
                    self.phase_started = time;
                }
            }
            Phase::Push => {
                // Slow straight push, followed by observation-driven success/timeout.
                let travel = ((time - self.phase_started) * 0.055).min(0.40);
                target = [
                    self.behind[0] + travel * self.direction[0],
                    self.behind[1] + travel * self.direction[1],
                    0.029,
                ];
                if time - self.phase_started > 8.0 {
                    self.phase = Phase::Retreat;
                }
            }
            Phase::Retreat => {
                if tip[2] > 0.18 {
                    self.phase = Phase::Done;
                }
            }
            Phase::Done => {}
        }
        let name = match self.phase {
            Phase::Lift => "lift",
            Phase::Approach => "approach",
            Phase::Lower => "lower",
            Phase::Push => "push",
            Phase::Retreat => "retreat",
            Phase::Done => "done",
        };
        (target, name)
    }
}

fn main() {
    let mut controller = Controller::new();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim() == "reset" {
            controller = Controller::new();
            println!("reset");
            io::stdout().flush().unwrap();
            continue;
        }
        let values: Vec<f64> = line
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        if values.len() != 8 || values.iter().any(|v| !v.is_finite()) {
            eprintln!("expected: time tip_x tip_y tip_z block_x block_y goal_x goal_y");
            break;
        }
        let (target, phase) = controller.update(
            values[0],
            [values[1], values[2], values[3]],
            [values[4], values[5]],
            [values[6], values[7]],
        );
        println!(
            "{:.6} {:.6} {:.6} {}",
            target[0], target[1], target[2], phase
        );
        io::stdout().flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn approach_is_behind_block_and_success_retracts() {
        let mut c = Controller::new();
        c.update(0., [0.4, 0., 0.2], [0.5, 0.], [0.65, 0.]);
        let (t, p) = c.update(0.02, [0.4, 0., 0.2], [0.5, 0.], [0.65, 0.]);
        assert_eq!(p, "approach");
        assert!(t[0] < 0.5 && t[2] > 0.1);
        let (_, p) = c.update(1., [0.6, 0., 0.029], [0.65, 0.], [0.65, 0.]);
        assert_eq!(p, "retreat");
    }
}
