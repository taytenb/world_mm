use std::{fs, path::PathBuf};
use world_mm::transfer::{explore, step, training_states, Consensus, Memory, ORDERS};
use world_mm::{search, Goal, LearnedModel, WorldModel};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("outputs/transfer");
    fs::create_dir_all(&out)?;
    let mut traces = String::from("budget,world,seed,index,before,action,after\n");
    let mut tasks = String::from("budget,world,seed,model,initial,goal,plan,final_state,success,remembered_edges,inferred_edges\n");
    let mut predictions = String::from("budget,world,seed,model,state,action,predicted,actual\n");
    let mut playback = String::from("budget,world,seed,model,initial,goal,index,action,imagined_before,imagined_after,actual_before,actual_after,source\n");
    let mut report = String::from("# Iteration 2: limited experience\n\nSix dependency orders and 32 exploration seeds. Identical data for all models.\nTest initial states are four combinations never visited during training.\nModels remain frozen during evaluation.\n\n| Interactions | Model | Successes | Tasks | Correct predictions | Predictions made | Test edges |\n|---:|---|---:|---:|---:|---:|---:|\n");
    for budget in [6, 12, 24, 48] {
        let mut totals = [[0usize; 5]; 3];
        for (world, order) in ORDERS.iter().enumerate() {
            for seed in 0..32 {
                let data = explore(order, seed, budget);
                for (i, t) in data.iter().enumerate() {
                    traces.push_str(&format!(
                        "{budget},{world},{seed},{i},{},{},{}\n",
                        t.before, t.action, t.after
                    ));
                }
                let memory = Memory(data.clone());
                let simplest = LearnedModel::fit(&data)?;
                let consensus = Consensus::fit(&data);
                let models: [(&str, &dyn WorldModel); 3] = [
                    ("memory", &memory),
                    ("simplest_rule", &simplest),
                    ("consensus", &consensus),
                ];
                let seen = training_states(order);
                for (m, (name, model)) in models.iter().enumerate() {
                    let count = &mut totals[m];
                    for initial in (0..8).filter(|s| !seen.contains(s)) {
                        for action in 0..3 {
                            let p = model.predict(initial, action);
                            let actual = step(initial, action, order);
                            count[4] += 1;
                            if let Some(p) = p {
                                count[3] += 1;
                                count[2] += usize::from(p == actual);
                            }
                            predictions.push_str(&format!(
                                "{budget},{world},{seed},{name},{initial},{action},{},{actual}\n",
                                p.map(|s| s.to_string()).unwrap_or_else(|| "unknown".into())
                            ));
                        }
                        for mask in 1..8 {
                            let goal = Goal {
                                required_true: mask,
                            };
                            if goal.satisfied(initial) {
                                continue;
                            }
                            count[1] += 1;
                            let plan = search(*model, initial, goal, 3);
                            let actions = plan.clone().unwrap_or_default();
                            let mut imagined = initial;
                            let mut actual = initial;
                            let (mut remembered, mut inferred) = (0, 0);
                            for (index, &a) in actions.iter().enumerate() {
                                let is_remembered =
                                    data.iter().any(|t| t.before == imagined && t.action == a);
                                if is_remembered {
                                    remembered += 1;
                                } else {
                                    inferred += 1;
                                }
                                let imagined_after = model.predict(imagined, a).unwrap();
                                let actual_after = step(actual, a, order);
                                let source = if is_remembered {
                                    "remembered"
                                } else {
                                    "inferred"
                                };
                                playback.push_str(&format!("{budget},{world},{seed},{name},{initial},{mask},{index},{a},{imagined},{imagined_after},{actual},{actual_after},{source}\n"));
                                imagined = imagined_after;
                                actual = actual_after;
                            }
                            let final_state =
                                actions.iter().fold(initial, |s, &a| step(s, a, order));
                            let passed = plan.is_some() && goal.satisfied(final_state);
                            count[0] += usize::from(passed);
                            let sequence = actions
                                .iter()
                                .map(usize::to_string)
                                .collect::<Vec<_>>()
                                .join(" ");
                            tasks.push_str(&format!("{budget},{world},{seed},{name},{initial},{mask},{sequence},{final_state},{passed},{remembered},{inferred}\n"));
                        }
                    }
                }
            }
        }
        for (name, c) in ["memory", "simplest_rule", "consensus"].iter().zip(totals) {
            report.push_str(&format!(
                "| {budget} | {name} | {} | {} | {} | {} | {} |\n",
                c[0], c[1], c[2], c[3], c[4]
            ));
        }
    }
    report.push_str("\nMemory abstains on unseen state/action pairs. Simplest-rule inference chooses one compatible explanation and can be wrong. Consensus predicts only when all compatible conditional-bit-setting rules agree. This is model-class agreement, not calibrated real-world uncertainty.\n\nTraining starts at 000; resets occur after completion or every six interactions, without counting reset cost. Random exploration can incidentally complete a chain. Held-out initial states represent externally rearranged combinations unreachable from 000 in that training world. Goals are supplied predicates; there is no visual understanding, new object transfer, online learning or goal-directed exploration. Budgets are nested prefixes of fixed seeded traces; success totals are not independent robot trials.\n");
    fs::write(out.join("training.csv"), traces)?;
    fs::write(out.join("evaluation.csv"), tasks)?;
    fs::write(out.join("predictions.csv"), predictions)?;
    fs::write(out.join("playback.csv"), playback)?;
    fs::write(out.join("report.md"), &report)?;
    print!("{report}\nArtifacts: {}\n", out.display());
    Ok(())
}
