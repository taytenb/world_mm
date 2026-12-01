//! A deliberately small, fully observed benchmark for learning and composition.
//! No external crates. The model learns action effects and conditions from data.
use std::collections::{HashSet, VecDeque};
pub mod active;
pub mod transfer;

pub const VARIABLES: usize = 3;
pub const ACTIONS: usize = 3;
pub type State = u8;

#[derive(Clone, Copy, Debug)]
pub struct Transition {
    pub before: State,
    pub action: usize,
    pub after: State,
}

/// Simulator-only rules. Neither fit nor search can call this function.
/// Bits: latch released, panel open, object acquired.
pub fn environment(state: State, action: usize) -> State {
    assert!(state < 8 && action < ACTIONS);
    match action {
        0 => state | 1,
        1 if state & 1 != 0 => state | 2,
        2 if state & 2 != 0 => state | 4,
        _ => state,
    }
}

pub fn collect_interactions() -> Vec<Transition> {
    // Each example is a separate reset and ONE action, not a solution trajectory.
    // We intentionally cover all states; this tests new compositions, not new states.
    (0..8)
        .flat_map(|state| {
            (0..ACTIONS).map(move |action| Transition {
                before: state,
                action,
                after: environment(state, action),
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub required_true: State,
    pub required_false: State,
    pub set_bits: State,
}

impl Rule {
    pub fn predict(&self, state: State) -> State {
        if state & self.required_true == self.required_true && state & self.required_false == 0 {
            state | self.set_bits
        } else {
            state
        }
    }
}

pub trait WorldModel {
    fn predict(&self, state: State, action: usize) -> Option<State>;
}

#[derive(Debug)]
pub struct LearnedModel {
    pub rules: Vec<Option<Rule>>,
}

impl LearnedModel {
    pub fn fit(data: &[Transition]) -> Result<Self, String> {
        if data
            .iter()
            .any(|t| t.before >= 8 || t.after >= 8 || t.action >= ACTIONS)
        {
            return Err("transition outside benchmark state/action space".into());
        }
        let mut rules = vec![None; ACTIONS];
        for (action, slot) in rules.iter_mut().enumerate() {
            let examples: Vec<_> = data.iter().filter(|t| t.action == action).collect();
            if examples.is_empty() {
                continue;
            }
            if examples.iter().any(|t| t.before & !t.after != 0) {
                return Err("this model class cannot learn effects that clear bits".into());
            }
            let effects = examples
                .iter()
                .fold(0, |bits, t| bits | (t.after & !t.before));
            // No observed change is not evidence that an action never changes anything.
            if effects == 0 {
                continue;
            }
            let mut candidates = Vec::new();
            for yes in 0u8..8 {
                for no in 0u8..8 {
                    if yes & no != 0 {
                        continue;
                    }
                    let rule = Rule {
                        required_true: yes,
                        required_false: no,
                        set_bits: effects,
                    };
                    if examples.iter().all(|t| rule.predict(t.before) == t.after) {
                        candidates.push(rule);
                    }
                }
            }
            // Prefer the simplest condition consistent with all observations.
            candidates.sort_by_key(|r| {
                (
                    (r.required_true | r.required_false).count_ones(),
                    r.required_true,
                    r.required_false,
                )
            });
            *slot = Some(*candidates.first().ok_or_else(|| {
                format!("action {action} cannot be represented by a single conditional effect")
            })?);
        }
        Ok(Self { rules })
    }
}

impl WorldModel for LearnedModel {
    fn predict(&self, state: State, action: usize) -> Option<State> {
        self.rules
            .get(action)
            .and_then(|r| r.map(|r| r.predict(state)))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Goal {
    pub required_true: State,
}
impl Goal {
    pub fn satisfied(&self, state: State) -> bool {
        state & self.required_true == self.required_true
    }
}

/// Breadth-first search uses ONLY the supplied predictor, never the simulator.
/// The first returned solution has minimum action count under the model.
pub fn search(
    model: &(impl WorldModel + ?Sized),
    initial: State,
    goal: Goal,
    budget: usize,
) -> Option<Vec<usize>> {
    let mut frontier = VecDeque::from([(initial, Vec::new())]);
    let mut visited = HashSet::from([initial]);
    while let Some((state, path)) = frontier.pop_front() {
        if goal.satisfied(state) {
            return Some(path);
        }
        if path.len() >= budget {
            continue;
        }
        for action in 0..ACTIONS {
            if let Some(next) = model.predict(state, action) {
                if visited.insert(next) {
                    let mut next_path = path.clone();
                    next_path.push(action);
                    frontier.push_back((next, next_path));
                }
            }
        }
    }
    None
}

pub fn execute(initial: State, actions: &[usize]) -> State {
    actions.iter().fold(initial, |s, &a| environment(s, a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_predictions_and_minimal_conditions() {
        let data = collect_interactions();
        let model = LearnedModel::fit(&data).unwrap();
        for t in &data {
            assert_eq!(model.predict(t.before, t.action), Some(t.after));
        }
        assert_eq!(model.rules[1].unwrap().required_true, 1);
        assert_eq!(model.rules[2].unwrap().required_true, 2);
    }

    #[test]
    fn composes_without_a_full_demonstration() {
        let model = LearnedModel::fit(&collect_interactions()).unwrap();
        let goal = Goal { required_true: 4 };
        assert_eq!(search(&model, 0, goal, 2), None);
        let solution = search(&model, 0, goal, 3).unwrap();
        assert_eq!(solution, vec![0, 1, 2]);
        assert!(goal.satisfied(execute(0, &solution)));
    }

    #[test]
    fn planner_does_not_use_hidden_environment_rules() {
        struct NoChanges;
        impl WorldModel for NoChanges {
            fn predict(&self, state: State, _: usize) -> Option<State> {
                Some(state)
            }
        }
        assert_eq!(search(&NoChanges, 0, Goal { required_true: 4 }, 3), None);
    }

    #[test]
    fn missing_experience_is_unknown_and_contradictions_fail() {
        let model = LearnedModel::fit(&[]).unwrap();
        assert_eq!(model.predict(0, 0), None);
        let bad = [
            Transition {
                before: 0,
                action: 0,
                after: 1,
            },
            Transition {
                before: 0,
                action: 0,
                after: 0,
            },
        ];
        assert!(LearnedModel::fit(&bad).is_err());
        assert!(LearnedModel::fit(&[Transition {
            before: 1,
            action: 0,
            after: 0
        }])
        .is_err());
    }
}
