//! Online evidence collection, separate from environment execution.
use crate::transfer::Consensus;
use crate::{search, Goal, State, Transition, WorldModel};

#[derive(Clone, Copy, Debug)]
pub enum Strategy {
    Fixed,
    Random,
    Disagreement,
}
impl Strategy {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed_cycle",
            Self::Random => "random",
            Self::Disagreement => "disagreement",
        }
    }
}
pub const STRATEGIES: [Strategy; 3] = [Strategy::Fixed, Strategy::Random, Strategy::Disagreement];

#[derive(Clone, Copy, Debug)]
pub struct Decision {
    pub action: usize,
    pub probe: bool,
    pub predicted: Option<State>,
    pub score: f64,
}

pub struct Agent {
    pub model: Consensus,
    pub strategy: Strategy,
    pub used: usize,
    pub budget: usize,
    pub goal: Goal,
    random: u64,
}
impl Agent {
    pub fn new(model: Consensus, strategy: Strategy, budget: usize, seed: u64, goal: Goal) -> Self {
        Self {
            model,
            strategy,
            used: 0,
            budget,
            goal,
            random: seed + 1,
        }
    }
    pub fn choose(&mut self, state: State) -> Option<Decision> {
        if self.goal.satisfied(state) || self.used >= self.budget {
            return None;
        }
        if let Some(plan) = search(&self.model, state, self.goal, self.budget - self.used) {
            if let Some(&action) = plan.first() {
                return Some(Decision {
                    action,
                    probe: false,
                    predicted: self.model.predict(state, action),
                    score: 0.0,
                });
            }
        }
        let action = match self.strategy {
            Strategy::Fixed => self.used % 3,
            Strategy::Random => {
                self.random ^= self.random << 13;
                self.random ^= self.random >> 7;
                self.random ^= self.random << 17;
                (self.random % 3) as usize
            }
            Strategy::Disagreement => {
                // Deterministic low-index tie break; this is disclosed in the report.
                let mut best = (0, self.model.disagreement(state, 0));
                for a in 1..3 {
                    let score = self.model.disagreement(state, a);
                    if score > best.1 {
                        best = (a, score);
                    }
                }
                if best.1 <= 1e-12 {
                    return None;
                } // Repeating known no-ops is not exploration.
                best.0
            }
        };
        Some(Decision {
            action,
            probe: true,
            predicted: self.model.predict(state, action),
            score: self.model.disagreement(state, action),
        })
    }
    pub fn observe(&mut self, transition: Transition) {
        self.used += 1;
        self.model.observe(transition);
    }
}

/// Stronger retrieval baseline: transfer observed added bits from nearest states.
/// Majority voting among unique nearest transitions; ties abstain.
pub struct NearestMemory(pub Vec<Transition>);
impl WorldModel for NearestMemory {
    fn predict(&self, state: State, action: usize) -> Option<State> {
        let examples: Vec<_> = self.0.iter().filter(|t| t.action == action).collect();
        let distance = examples
            .iter()
            .map(|t| (t.before ^ state).count_ones())
            .min()?;
        let mut seen = std::collections::HashSet::new();
        let mut votes = [0usize; 8];
        for t in examples {
            if (t.before ^ state).count_ones() == distance && seen.insert((t.before, t.after)) {
                votes[(state | (t.after & !t.before)) as usize] += 1;
            }
        }
        let max = *votes.iter().max()?;
        let winners: Vec<_> = votes
            .iter()
            .enumerate()
            .filter(|(_, n)| **n == max)
            .collect();
        (max > 0 && winners.len() == 1).then(|| winners[0].0 as State)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::{explore, step, ORDERS};
    #[test]
    fn evidence_shrinks_candidates_and_resolves_observed_transition() {
        let mut model = Consensus::fit(&[]);
        let count = model.candidate_count();
        model.observe(Transition {
            before: 0,
            action: 0,
            after: 1,
        });
        assert!(model.candidate_count() < count);
        assert_eq!(model.predict(0, 0), Some(1));
        let count = model.candidate_count();
        model.observe(Transition {
            before: 0,
            action: 0,
            after: 1,
        });
        assert_eq!(model.candidate_count(), count);
    }
    #[test]
    fn probes_and_goal_actions_share_budget() {
        let mut agent = Agent::new(
            Consensus::fit(&[]),
            Strategy::Disagreement,
            1,
            0,
            Goal { required_true: 7 },
        );
        let d = agent.choose(0).unwrap();
        assert!(d.probe);
        agent.observe(Transition {
            before: 0,
            action: d.action,
            after: step(0, d.action, &ORDERS[0]),
        });
        assert!(agent.choose(1).is_none());
    }
    #[test]
    fn online_agent_learns_without_oracle_in_decision() {
        for order in ORDERS {
            let mut agent = Agent::new(
                Consensus::fit(&explore(&order, 0, 6)),
                Strategy::Disagreement,
                6,
                0,
                Goal { required_true: 7 },
            );
            let mut state = 2;
            while let Some(d) = agent.choose(state) {
                let after = step(state, d.action, &order);
                agent.observe(Transition {
                    before: state,
                    action: d.action,
                    after,
                });
                state = after;
            }
            assert!(agent.used <= 6);
            assert!(agent.model.candidates.iter().all(|c| !c.is_empty()));
        }
    }
    #[test]
    fn retrieval_uses_features_and_deduplicates_repeats() {
        let example = Transition {
            before: 0,
            action: 0,
            after: 1,
        };
        let model = NearestMemory(vec![example, example]);
        assert_eq!(model.predict(2, 0), Some(3));
        assert_eq!(model.predict(2, 1), None);
    }
}
