use std::io::{self, BufRead, Write};
use world_mm::active::{Agent, Strategy};
use world_mm::transfer::{explore, step, Consensus, ORDERS};
use world_mm::{Goal, Transition};

fn main() {
    let stdin = io::stdin();
    let mut state = 0;
    let mut agent = Agent::new(
        Consensus::fit(&explore(&ORDERS[0], 0, 6)),
        Strategy::Disagreement,
        6,
        1000,
        Goal { required_true: 7 },
    );
    let mut tip = [-0.8f64, 0.6];
    let mut origin = tip;
    let mut action: Option<usize> = None;
    let mut progress = 0;
    let mut attempts = 0;
    let mut probes = 0;
    let mut is_probe = false;
    let mut running = false;
    let mut status = "ready";
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let parts: Vec<_> = line.split_whitespace().collect();
        match parts.first().copied() {
            Some("reset") => {
                let initial = parts
                    .get(1)
                    .and_then(|s| s.parse::<u8>().ok())
                    .unwrap_or(0)
                    .min(7);
                let budget = parts
                    .get(2)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(48)
                    .min(48);
                state = initial;
                let strategy = match parts.get(3).copied() {
                    Some("fixed") => Strategy::Fixed,
                    Some("random") => Strategy::Random,
                    _ => Strategy::Disagreement,
                };
                let task_budget = parts
                    .get(4)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(6)
                    .min(12);
                agent = Agent::new(
                    Consensus::fit(&explore(&ORDERS[0], 0, budget)),
                    strategy,
                    task_budget,
                    1000,
                    Goal { required_true: 7 },
                );
                tip = [-0.8, 0.6];
                origin = tip;
                action = None;
                progress = 0;
                attempts = 0;
                probes = 0;
                is_probe = false;
                running = false;
                status = "ready";
            }
            Some("run") => {
                running = true;
                status = "running";
            }
            Some("pause") => {
                running = false;
                status = "paused";
            }
            Some("tick") if running => {
                if state == 7 {
                    running = false;
                    status = "goal reached";
                } else if action.is_none() {
                    if attempts >= agent.budget {
                        running = false;
                        status = "action budget exhausted";
                    } else if let Some(decision) = agent.choose(state) {
                        action = Some(decision.action);
                        is_probe = decision.probe;
                        status = if is_probe {
                            "probing uncertainty"
                        } else {
                            "executing learned plan"
                        };
                        origin = tip;
                        progress = 0;
                    } else {
                        running = false;
                        status = "no plan or informative probe";
                    }
                } else {
                    progress += 1;
                    let target = [[-0.55, -0.45], [-0.3, 0.0], [0.3, 0.45]][action.unwrap()];
                    let t = (progress as f64 / 40.0).min(1.0);
                    let smooth = t * t * (3.0 - 2.0 * t);
                    for i in 0..2 {
                        tip[i] = origin[i] + (target[i] - origin[i]) * smooth;
                    }
                    if progress >= 40 {
                        let before = state;
                        state = step(before, action.unwrap(), &ORDERS[0]);
                        agent.observe(Transition {
                            before,
                            action: action.unwrap(),
                            after: state,
                        });
                        probes += usize::from(is_probe);
                        attempts += 1;
                        action = None;
                    }
                }
            }
            _ => {}
        }
        println!("{{\"state\":{state},\"tip\":[{},{}],\"action\":{},\"attempts\":{attempts},\"probes\":{probes},\"budget\":{},\"candidates\":{},\"running\":{running},\"status\":\"{status}\"}}",tip[0],tip[1],action.map(|a| a.to_string()).unwrap_or("null".into()),agent.budget,agent.model.candidate_count());
        io::stdout().flush().unwrap();
    }
}
