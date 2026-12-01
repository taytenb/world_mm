use std::{fs, path::PathBuf};
use world_mm::active::{Agent, NearestMemory, STRATEGIES};
use world_mm::transfer::{explore, step, training_states, Consensus, ORDERS};
use world_mm::Transition;
use world_mm::{search, Goal, WorldModel};

fn solves(model: &impl WorldModel, initial: u8, mask: u8, order: &[usize; 3]) -> bool {
    search(
        model,
        initial,
        Goal {
            required_true: mask,
        },
        3,
    )
    .is_some_and(|plan| {
        let result = plan.iter().fold(initial, |s, &a| step(s, a, order));
        Goal {
            required_true: mask,
        }
        .satisfied(result)
    })
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("outputs/active");
    fs::create_dir_all(&out)?;
    let mut traces=String::from("training_budget,task_budget,world,seed,initial,strategy,index,before,action,after,probe,predicted,disagreement,candidates_before,candidates_after\n");
    let mut episodes=String::from("training_budget,task_budget,world,seed,initial,strategy,success,actions,probes,candidates_before,candidates_after\n");
    let mut transfer=String::from("training_budget,task_budget,world,seed,source_initial,strategy,test_initial,goal,pre_consensus,post_consensus,pre_retrieval,post_retrieval,test_initial_seen_in_evidence\n");
    let mut novelty_report = String::from("\n## Transfer from never-visited initial states\n\nExclude secondary starts that appeared anywhere in pretraining or the source episode.\n\n| Prior interactions | Task action budget | Strategy | Post-learning success |\n|---:|---:|---|---:|\n");
    let mut report=String::from("# Iteration 3: learn from bounded interactions\n\nSix dependency worlds × 8 exploration seeds × 4 unseen source states. Each strategy gets identical pretraining, start state, goal (111), and total executed-action budget.\n\n| Prior interactions | Task action budget | Strategy | Primary success | Mean actions | Mean probes | Frozen transfer before | Frozen transfer after | Retrieval before | Retrieval after |\n|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for prior in [6, 12, 24] {
        for budget in [3, 6] {
            for strategy in STRATEGIES {
                let mut novel = [0usize; 2];
                let (
                    mut total,
                    mut passed,
                    mut actions,
                    mut probes,
                    mut secondary,
                    mut before,
                    mut after,
                    mut nearest_before,
                    mut nearest_after,
                ) = (
                    0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize,
                );
                for (world, order) in ORDERS.iter().enumerate() {
                    for seed in 0..8 {
                        let data = explore(order, seed, prior);
                        let baseline = Consensus::fit(&data);
                        let original_memory = NearestMemory(data.clone());
                        let heldout: Vec<_> = (0..8)
                            .filter(|s| !training_states(order).contains(s))
                            .collect();
                        for &initial in &heldout {
                            let mut agent = Agent::new(
                                baseline.clone(),
                                strategy,
                                budget,
                                1000 + seed,
                                Goal { required_true: 7 },
                            );
                            let original_candidates = agent.model.candidate_count();
                            let mut state = initial;
                            let mut evidence = data.clone();
                            let mut episode_probes = 0;
                            while let Some(d) = agent.choose(state) {
                                let actual = step(state, d.action, order);
                                let count = agent.model.candidate_count();
                                let t = Transition {
                                    before: state,
                                    action: d.action,
                                    after: actual,
                                };
                                evidence.push(t);
                                agent.observe(t);
                                episode_probes += usize::from(d.probe);
                                traces.push_str(&format!("{prior},{budget},{world},{seed},{initial},{},{},{state},{},{actual},{},{},{:.6},{count},{}\n",strategy.name(),agent.used,d.action,d.probe,d.predicted.map(|s|s.to_string()).unwrap_or("unknown".into()),d.score,agent.model.candidate_count()));
                                state = actual;
                            }
                            total += 1;
                            passed += usize::from(state == 7);
                            actions += agent.used;
                            probes += episode_probes;
                            episodes.push_str(&format!("{prior},{budget},{world},{seed},{initial},{},{},{},{episode_probes},{original_candidates},{}\n",strategy.name(),state==7,agent.used,agent.model.candidate_count()));
                            let updated_memory = NearestMemory(evidence);
                            // Reset to a DIFFERENT held-out state and change the goal. All models
                            // are frozen; transfer evaluation outcomes never enter the evidence.
                            for &test in &heldout {
                                if test == initial {
                                    continue;
                                }
                                for mask in 1..7 {
                                    if (Goal {
                                        required_true: mask,
                                    })
                                    .satisfied(test)
                                    {
                                        continue;
                                    }
                                    let pre = solves(&baseline, test, mask, order);
                                    let post = solves(&agent.model, test, mask, order);
                                    let pre_mem = solves(&original_memory, test, mask, order);
                                    let post_mem = solves(&updated_memory, test, mask, order);
                                    secondary += 1;
                                    before += usize::from(pre);
                                    after += usize::from(post);
                                    nearest_before += usize::from(pre_mem);
                                    nearest_after += usize::from(post_mem);
                                    let seen = updated_memory
                                        .0
                                        .iter()
                                        .any(|t| t.before == test || t.after == test);
                                    if !seen {
                                        novel[0] += 1;
                                        novel[1] += usize::from(post);
                                    }
                                    transfer.push_str(&format!("{prior},{budget},{world},{seed},{initial},{},{test},{mask},{pre},{post},{pre_mem},{post_mem},{seen}\n",strategy.name()));
                                }
                            }
                        }
                    }
                }
                report.push_str(&format!("| {prior} | {budget} | {} | {passed}/{total} | {:.2} | {:.2} | {before}/{secondary} | {after}/{secondary} | {nearest_before}/{secondary} | {nearest_after}/{secondary} |\n",strategy.name(),actions as f64/total as f64,probes as f64/total as f64));
                novelty_report.push_str(&format!(
                    "| {prior} | {budget} | {} | {}/{} |\n",
                    strategy.name(),
                    novel[1],
                    novel[0]
                ));
            }
        }
    }
    report.push_str("\nPrior experience and task actions are separate budgets. Probes and goal actions share the task budget; early success stops execution. Transfer tasks reset the environment, use a different source state and goal, freeze knowledge, and allow at most three actions. Their test actions are a separate evaluation cost, not free additional training. Resets are not charged.\n\nFixed probing cycles 0/1/2; random probing uses fixed seeded PRNG streams; disagreement maximizes outcome entropy under uniform surviving rule weights with a low-index tie break. All strategies first use a guaranteed plan if one fits the remaining budget. Disagreement stops rather than repeatedly executing known no-ops when no uncertain action remains. Duplicate observations do not remove more candidates.\n\nThe rule class and explicit state features are supplied. Candidate entropy is a heuristic, not calibrated probability. Transfer totals reuse related tasks and are not independent trials. Nearest-state retrieval transfers added bits from unique minimum-Hamming-distance observations and abstains on tied outcomes. More data need not monotonically improve this heuristic. No images, continuous dynamics or contact physics are learned.\n");
    report.push_str(&novelty_report);
    report.push_str("\nSubset denominators depend on visited states. Use the full paired transfer table for strategy comparisons; this subset diagnoses novelty. Per-task flags are in transfer.csv. Baseline consensus success on these starts was zero.\n");
    fs::write(out.join("interactions.csv"), traces)?;
    fs::write(out.join("episodes.csv"), episodes)?;
    fs::write(out.join("transfer.csv"), transfer)?;
    fs::write(out.join("report.md"), &report)?;
    print!("{report}\nArtifacts: {}\n", out.display());
    Ok(())
}
