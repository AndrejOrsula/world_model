//! Deterministic controlled-position trajectories and matched forecast windows for the training
//! and validation splits.

pub const RHO: f64 = 0.8;
pub const BETA: f64 = 0.1;
pub const HISTORY: usize = 4;
pub const HORIZONS: [usize; 4] = [1, 4, 8, 16];
pub const TRANSITIONS: usize = 80;
pub const MIN_TRAIN_EXCITATION_RATIO: f64 = 0.5;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Split {
    Train,
    Validation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitDescriptor {
    pub split: Split,
    pub split_index: u64,
    pub trajectories: usize,
    pub transitions: usize,
}

impl Split {
    pub const fn descriptor(self) -> SplitDescriptor {
        let (split_index, trajectories) = match self {
            Self::Train => (0, 256),
            Self::Validation => (1, 64),
        };
        SplitDescriptor {
            split: self,
            split_index,
            trajectories,
            transitions: TRANSITIONS,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trajectory {
    /// Observed positions, including the final successor: `TRANSITIONS + 1` values.
    pub positions: Vec<f32>,
    /// Scalar controls; `controls[t]` drives the transition from `positions[t]`.
    pub controls: Vec<f32>,
    /// Generator-only state, retained for analytic checks and never fed to the model.
    pub velocities: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ForecastOrigin {
    pub trajectory: usize,
    pub origin: usize,
    pub horizon: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchedForecast {
    pub origin: ForecastOrigin,
    pub target: f32,
    pub persistence: f32,
    pub first_action_flipped_target: f32,
}

/// Per-split/per-trajectory `SplitMix64` stream. No process RNG state is shared.
#[derive(Clone, Copy)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        // Midpoint conversion yields values strictly inside (0, 1).
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }
}

pub fn generate(split: Split) -> Vec<Trajectory> {
    let descriptor = split.descriptor();
    (0..descriptor.trajectories)
        .map(|trajectory| generate_one(descriptor.split_index, trajectory))
        .collect()
}

fn generate_one(split_index: u64, trajectory_id: usize) -> Trajectory {
    let mut rng = SplitMix64(
        0x2026_1014_0000_0000_u64
            ^ split_index.wrapping_mul(0xd6e8_feb8_6659_fd93)
            ^ (trajectory_id as u64).wrapping_mul(0xa076_1d64_78bd_642f),
    );
    let mut positions = Vec::with_capacity(TRANSITIONS + 1);
    let mut velocities = Vec::with_capacity(TRANSITIONS + 1);
    let mut controls = Vec::with_capacity(TRANSITIONS);
    positions.push((2.0 * rng.unit() - 1.0) as f32);
    velocities.push((0.5 * rng.unit() - 0.25) as f32);
    for _ in 0..TRANSITIONS {
        let control = if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 };
        let next_velocity =
            RHO * f64::from(*velocities.last().expect("initial velocity")) + BETA * control;
        let next_position = f64::from(*positions.last().expect("initial position")) + next_velocity;
        controls.push(control as f32);
        velocities.push(next_velocity as f32);
        positions.push(next_position as f32);
    }
    Trajectory {
        positions,
        controls,
        velocities,
    }
}

/// Create every admissible origin for a given horizon after split selection.
pub fn matched_forecasts(data: &[Trajectory], horizon: usize) -> Vec<MatchedForecast> {
    assert!(HORIZONS.contains(&horizon), "unsupported horizon");
    data.iter()
        .enumerate()
        .flat_map(|(trajectory_id, trajectory)| {
            (HISTORY - 1..=TRANSITIONS - horizon).map(move |origin| {
                let factual = oracle_future(trajectory, origin, horizon, false);
                let flipped = oracle_future(trajectory, origin, horizon, true);
                MatchedForecast {
                    origin: ForecastOrigin {
                        trajectory: trajectory_id,
                        origin,
                        horizon,
                    },
                    target: factual,
                    persistence: trajectory.positions[origin],
                    first_action_flipped_target: flipped,
                }
            })
        })
        .collect()
}

fn oracle_future(trajectory: &Trajectory, origin: usize, horizon: usize, flip_first: bool) -> f32 {
    let mut velocity = f64::from(trajectory.velocities[origin]);
    let mut position = f64::from(trajectory.positions[origin]);
    for step in 0..horizon {
        let mut action = f64::from(trajectory.controls[origin + step]);
        if flip_first && step == 0 {
            action = -action;
        }
        velocity = RHO * velocity + BETA * action;
        position += velocity;
    }
    position as f32
}

/// Smallest/largest singular-value ratio for standardized `[v_t, u_t]` rows.
/// Returns zero for a constant column or rank-deficient matrix.
pub fn training_excitation_ratio(data: &[Trajectory]) -> f64 {
    let mut n = 0.0;
    let (mut mean_v, mut mean_u) = (0.0, 0.0);
    for trajectory in data {
        for t in 0..TRANSITIONS {
            n += 1.0;
            let dv = f64::from(trajectory.velocities[t]);
            let du = f64::from(trajectory.controls[t]);
            mean_v += (dv - mean_v) / n;
            mean_u += (du - mean_u) / n;
        }
    }
    let (mut vv, mut uu, mut vu) = (0.0, 0.0, 0.0);
    for trajectory in data {
        for t in 0..TRANSITIONS {
            let dv = f64::from(trajectory.velocities[t]) - mean_v;
            let du = f64::from(trajectory.controls[t]) - mean_u;
            vv += dv * dv;
            uu += du * du;
            vu += dv * du;
        }
    }
    if n == 0.0 || vv == 0.0 || uu == 0.0 {
        return 0.0;
    }
    // Column-standardized Gram matrix has diagonal `n`; this direct 2x2
    // eigensolve gives singular values without an external linear algebra crate.
    let correlation = (vu / (vv * uu).sqrt()).clamp(-1.0, 1.0);
    (((1.0 - correlation.abs()) / (1.0 + correlation.abs())).sqrt()).max(0.0)
}
