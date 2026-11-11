//! Deterministic XY Cartesian gantry (pick-and-place robot) simulator.
//!
//! The two belt-driven axes are mechanically decoupled, so each advances independently. An
//! axis integrates a DC-motor force proportional to the normalized command, linear damping
//! (back-EMF plus viscous friction), Coulomb friction with stiction, and rigid end-stops at
//! its travel limit. The x axis carries the y beam, so it moves more mass; both carry the
//! payload held by the tool head.

/// Control period in seconds (20 Hz servo loop).
pub const DT: f32 = 0.05;
/// Motor force in newtons at a normalized command of 1.
pub const MOTOR_FORCE: f32 = 24.0;
/// Back-EMF plus viscous damping in N·s/m.
pub const DAMPING: f32 = 18.0;
/// Coulomb (sliding) friction force in newtons.
pub const COULOMB_FRICTION: f32 = 1.2;
/// Breakaway force in newtons that a resting axis must exceed to move.
pub const STICTION: f32 = 1.8;
/// Largest normalized motor command.
pub const ACTION_LIMIT: f32 = 1.0;
/// Velocity bound accepted at the protocol boundary, in m/s; the motor alone cannot exceed it.
pub const VELOCITY_LIMIT: f32 = 1.5;
/// Accepted payload range in kilograms.
pub const PAYLOAD_MIN: f32 = 0.0;
pub const PAYLOAD_MAX: f32 = 2.0;

/// One linear axis: its travel limit (end-stops at `±travel` metres) and the mass it moves
/// without payload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    pub name: &'static str,
    pub travel: f32,
    pub mass: f32,
}

/// The x axis moves the y beam, its carriage and the tool head.
pub const X_AXIS: Axis = Axis {
    name: "x",
    travel: 0.60,
    mass: 3.2,
};
/// The y axis moves its carriage and the tool head.
pub const Y_AXIS: Axis = Axis {
    name: "y",
    travel: 0.35,
    mass: 1.1,
};
pub const AXES: [Axis; 2] = [X_AXIS, Y_AXIS];

impl Axis {
    pub fn moving_mass(&self, payload: f32) -> f32 {
        self.mass + payload
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisState {
    pub position: f32,
    pub velocity: f32,
}

/// Advances one axis by [`DT`] under a normalized motor `command`.
///
/// Within a step the motor force and the friction direction are held, so the linear damped
/// motion integrates exactly. Sliding friction never reverses motion: when the motor cannot
/// break stiction the axis stops where its velocity reaches zero. End-stops are rigid and
/// absorb all velocity.
pub fn step(axis: &Axis, payload: f32, state: AxisState, command: f32) -> AxisState {
    let drive = MOTOR_FORCE * command;
    let holds = drive.abs() <= STICTION;
    if state.velocity == 0.0 && holds {
        return state;
    }
    let direction = if state.velocity == 0.0 {
        drive.signum()
    } else {
        state.velocity.signum()
    };
    let time_constant = axis.moving_mass(payload) / DAMPING;
    let terminal = (drive - COULOMB_FRICTION * direction) / DAMPING;
    let mut elapsed = DT;
    let mut decay = (-DT / time_constant).exp();
    let mut velocity = terminal + (state.velocity - terminal) * decay;
    if holds && velocity * direction < 0.0 {
        decay = terminal / (terminal - state.velocity);
        elapsed = -time_constant * decay.ln();
        velocity = 0.0;
    }
    let position = state.position
        + terminal * elapsed
        + (state.velocity - terminal) * time_constant * (1.0 - decay);
    if position.abs() >= axis.travel {
        return AxisState {
            position: axis.travel.copysign(position),
            velocity: 0.0,
        };
    }
    AxisState { position, velocity }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REST: AxisState = AxisState {
        position: 0.0,
        velocity: 0.0,
    };

    fn run(
        axis: &Axis,
        payload: f32,
        mut state: AxisState,
        command: f32,
        steps: usize,
    ) -> AxisState {
        for _ in 0..steps {
            state = step(axis, payload, state, command);
        }
        state
    }

    #[test]
    fn a_resting_axis_holds_until_the_motor_breaks_stiction() {
        let below = STICTION / MOTOR_FORCE * 0.99;
        assert_eq!(step(&Y_AXIS, 0.0, REST, below), REST);
        assert_eq!(step(&Y_AXIS, 0.0, REST, -below), REST);
        let moved = step(&Y_AXIS, 0.0, REST, 0.2);
        assert!(moved.velocity > 0.0 && moved.position > 0.0, "{moved:?}");
    }

    #[test]
    fn one_step_matches_the_exact_damped_motion() {
        let state = AxisState {
            position: 0.1,
            velocity: 0.3,
        };
        let next = step(&X_AXIS, 1.0, state, 0.5);
        let mass = 4.2_f32;
        let decay = (-DAMPING * DT / mass).exp();
        let terminal = (0.5 * MOTOR_FORCE - COULOMB_FRICTION) / DAMPING;
        let velocity = terminal + (0.3 - terminal) * decay;
        let position = 0.1 + terminal * DT + (0.3 - terminal) * mass / DAMPING * (1.0 - decay);
        assert!((next.velocity - velocity).abs() < 1e-6, "{next:?}");
        assert!((next.position - position).abs() < 1e-6, "{next:?}");
    }

    #[test]
    fn full_command_settles_at_the_motor_terminal_speed() {
        let terminal = (MOTOR_FORCE - COULOMB_FRICTION) / DAMPING;
        let start = AxisState {
            position: -X_AXIS.travel,
            velocity: 0.0,
        };
        let y = run(
            &Y_AXIS,
            0.0,
            AxisState {
                position: -Y_AXIS.travel,
                velocity: 0.0,
            },
            1.0,
            6,
        );
        assert!((y.velocity - terminal).abs() < 0.01, "{y:?}");
        let x = run(&X_AXIS, 0.0, start, 1.0, 16);
        assert!((x.velocity - terminal).abs() < 0.03, "{x:?}");
        assert!(terminal < VELOCITY_LIMIT);
    }

    #[test]
    fn payload_and_the_carried_beam_slow_acceleration() {
        let light = step(&Y_AXIS, 0.0, REST, 1.0).velocity;
        let loaded = step(&Y_AXIS, PAYLOAD_MAX, REST, 1.0).velocity;
        let x_axis = step(&X_AXIS, 0.0, REST, 1.0).velocity;
        assert!(light > loaded && loaded > 0.0, "{light} {loaded}");
        assert!(light > x_axis && x_axis > 0.0, "{light} {x_axis}");
    }

    #[test]
    fn friction_stops_a_coasting_axis_without_reversing_it() {
        let mut state = AxisState {
            position: 0.0,
            velocity: 0.5,
        };
        for _ in 0..40 {
            let next = step(&X_AXIS, 2.0, state, 0.0);
            assert!(
                next.velocity >= 0.0 && next.velocity <= state.velocity,
                "{next:?}"
            );
            assert!(next.position >= state.position);
            state = next;
        }
        assert_eq!(state.velocity, 0.0);
        assert_eq!(step(&X_AXIS, 2.0, state, 0.0), state);
    }

    #[test]
    fn end_stops_clamp_position_and_absorb_velocity() {
        for axis in AXES {
            let pinned = run(&axis, 0.0, REST, 1.0, 120);
            assert_eq!(
                pinned,
                AxisState {
                    position: axis.travel,
                    velocity: 0.0
                }
            );
            let reverse = run(&axis, 1.0, REST, -1.0, 120);
            assert_eq!(reverse.position, -axis.travel);
            assert_eq!(reverse.velocity, 0.0);
            let backing_off = step(&axis, 0.0, pinned, -1.0);
            assert!(backing_off.position < axis.travel && backing_off.velocity < 0.0);
        }
    }
}
