use std::{fs, path::PathBuf};
use world_mm::{collect_interactions, execute, search, Goal, LearnedModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = collect_interactions();
    let model = LearnedModel::fit(&data)?;
    let output = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("outputs/composition");
    fs::create_dir_all(&output)?;
    let mut transitions = String::from("before,action,after\n");
    for t in &data {
        transitions.push_str(&format!("{},{},{}\n", t.before, t.action, t.after));
    }
    fs::write(output.join("training.csv"), transitions)?;
    let mut evaluations = String::from("initial,goal_mask,plan,final_state,success\n");
    let (mut total, mut success, mut multi_step, mut one_action_success) = (0, 0, 0, 0);
    for initial in 0..8 {
        for mask in 1..8 {
            let goal = Goal {
                required_true: mask,
            };
            if goal.satisfied(initial) {
                continue;
            }
            total += 1;
            let plan = search(&model, initial, goal, 3);
            let actions = plan.clone().unwrap_or_default();
            let final_state = execute(initial, &actions);
            let passed = plan.is_some() && goal.satisfied(final_state);
            success += usize::from(passed);
            multi_step += usize::from(actions.len() > 1);
            // Diagnostic: can ANY single action solve it? This is not a learned policy.
            one_action_success +=
                usize::from((0..3).any(|a| goal.satisfied(execute(initial, &[a]))));
            let sequence = actions
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            evaluations.push_str(&format!(
                "{initial},{mask},{sequence},{final_state},{passed}\n"
            ));
        }
    }
    fs::write(output.join("evaluation.csv"), evaluations)?;
    let solution = search(&model, 0, Goal { required_true: 4 }, 3).unwrap();
    let report = format!(
        "# Iteration 1: learned action composition\n\n\
        Training: {} separate one-action transitions; no complete task demonstrations.\n\n\
        Planner success: {success}/{total} nontrivial initial-state/goal pairs.\n\
        Solutions requiring multiple actions: {multi_step}.\n\
        Tasks solvable by any single action: {one_action_success}/{total} (diagnostic only).\n\n\
        Example: initial 000, goal object acquired -> actions {solution:?} -> state 111.\n\n\
        Learned rules: {:#?}\n\n\
        Scope: fully observed, deterministic, three Boolean variables, three actions.\n\
        All one-step state/action pairs were observed. Only task sequences are new.\n\
        Conditional effects that set bits are a supplied inductive bias.\n\
        This does not establish unseen-state generalization, neural learning,\n\
        visual understanding, online exploration, or a model of human cognition.\n",
        data.len(),
        model.rules
    );
    fs::write(output.join("report.md"), &report)?;
    print!("{report}\nArtifacts: {}\n", output.display());
    Ok(())
}
