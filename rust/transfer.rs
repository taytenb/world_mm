use crate::{Rule, State, Transition, WorldModel};
pub const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

pub fn step(state: State, action: usize, order: &[usize; 3]) -> State {
    let index = order.iter().position(|&a| a == action).unwrap();
    if index == 0 || state & (1 << order[index - 1]) != 0 {
        state | (1 << action)
    } else {
        state
    }
}
pub fn training_states(order: &[usize; 3]) -> Vec<State> {
    let mut states = vec![0];
    for &a in order {
        states.push(states.last().unwrap() | (1 << a));
    }
    states
}
pub fn explore(order: &[usize; 3], seed: u64, budget: usize) -> Vec<Transition> {
    let mut random = seed + 1;
    let mut state = 0;
    let mut data = Vec::new();
    for index in 0..budget {
        if state == 7 || index % 6 == 0 {
            state = 0;
        }
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let action = (random % 3) as usize;
        let after = step(state, action, order);
        data.push(Transition {
            before: state,
            action,
            after,
        });
        state = after;
    }
    data
}
pub struct Memory(pub Vec<Transition>);
impl WorldModel for Memory {
    fn predict(&self, state: State, action: usize) -> Option<State> {
        self.0
            .iter()
            .find(|t| t.before == state && t.action == action)
            .map(|t| t.after)
    }
}
/// Enumerate the whole conditional-bit-setting hypothesis class, not just the
/// simplest rule. Disagreement means unknown, rather than a guessed no-op.
#[derive(Clone)]
pub struct Consensus {
    pub candidates: Vec<Vec<Rule>>,
}
impl Consensus {
    pub fn observe(&mut self, transition: Transition) {
        self.candidates[transition.action]
            .retain(|rule| rule.predict(transition.before) == transition.after);
    }

    pub fn candidate_count(&self) -> usize {
        self.candidates.iter().map(Vec::len).sum()
    }

    /// Entropy over predicted outcomes, with a uniform prior over surviving rules.
    /// This is a probe heuristic, not a calibrated probability of physical outcomes.
    pub fn disagreement(&self, state: State, action: usize) -> f64 {
        let mut counts = [0usize; 8];
        let rules = &self.candidates[action];
        for rule in rules {
            counts[rule.predict(state) as usize] += 1;
        }
        counts
            .iter()
            .filter(|&&n| n > 0)
            .map(|&n| {
                let p = n as f64 / rules.len() as f64;
                -p * p.log2()
            })
            .sum()
    }
    pub fn fit(data: &[Transition]) -> Self {
        let mut candidates = vec![Vec::new(); 3];
        for (action, rules) in candidates.iter_mut().enumerate() {
            for yes in 0..8 {
                for no in 0..8 {
                    if yes & no != 0 {
                        continue;
                    }
                    for effect in 0..8 {
                        let rule = Rule {
                            required_true: yes,
                            required_false: no,
                            set_bits: effect,
                        };
                        if data
                            .iter()
                            .filter(|t| t.action == action)
                            .all(|t| rule.predict(t.before) == t.after)
                        {
                            rules.push(rule);
                        }
                    }
                }
            }
        }
        Self { candidates }
    }
}
impl WorldModel for Consensus {
    fn predict(&self, state: State, action: usize) -> Option<State> {
        let rules = self.candidates.get(action)?;
        let prediction = rules.first()?.predict(state);
        rules
            .iter()
            .all(|r| r.predict(state) == prediction)
            .then_some(prediction)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{collect_interactions, search, Goal, LearnedModel};
    #[test]
    fn training_does_not_enter_test_states() {
        for order in ORDERS {
            for seed in 0..32 {
                let allowed = training_states(&order);
                for t in explore(&order, seed, 48) {
                    assert!(allowed.contains(&t.before) && allowed.contains(&t.after));
                }
            }
        }
    }
    #[test]
    fn uncertainty_is_not_a_noop() {
        assert_eq!(Consensus::fit(&[]).predict(0, 0), None);
        assert_eq!(Memory(vec![]).predict(0, 0), None);
        let model = Consensus::fit(&[Transition {
            before: 0,
            action: 0,
            after: 1,
        }]);
        assert_eq!(model.predict(0, 0), Some(1));
        assert_eq!(model.predict(2, 0), None);
    }
    #[test]
    fn full_data_resolves_predictions() {
        let model = Consensus::fit(&collect_interactions());
        for t in collect_interactions() {
            assert_eq!(model.predict(t.before, t.action), Some(t.after));
        }
    }
    #[test]
    fn changed_dependencies_change_the_plan() {
        let order = [2, 0, 1];
        let data: Vec<_> = (0..8)
            .flat_map(|s| {
                (0..3).map(move |a| Transition {
                    before: s,
                    action: a,
                    after: step(s, a, &order),
                })
            })
            .collect();
        let model = LearnedModel::fit(&data).unwrap();
        assert_eq!(
            search(&model, 0, Goal { required_true: 7 }, 3),
            Some(vec![2, 0, 1])
        );
    }
}
