#[path = "../examples/support/fixture.rs"]
mod fixture;

use fixture::{BETA, HISTORY, HORIZONS, RHO, Split, TRANSITIONS};

#[test]
fn split_descriptors_are_stable() {
    assert_eq!(Split::Train.descriptor().trajectories, 256);
    assert_eq!(Split::Validation.descriptor().trajectories, 64);
    assert_eq!(Split::Train.descriptor().split_index, 0);
    assert_eq!(Split::Validation.descriptor().split_index, 1);
    assert_eq!(
        [Split::Train, Split::Validation].map(|split| split.descriptor().transitions),
        [80; 2]
    );
}

#[test]
fn generation_is_stable_and_obeys_the_damped_integrator_equations() {
    let first = fixture::generate(Split::Validation);
    let repeated = fixture::generate(Split::Validation);
    assert_eq!(first, repeated);
    assert_eq!(first.len(), 64);
    let trajectory = &first[0];
    assert_eq!(trajectory.positions.len(), TRANSITIONS + 1);
    assert_eq!(trajectory.velocities.len(), TRANSITIONS + 1);
    assert_eq!(trajectory.controls.len(), TRANSITIONS);
    for t in 0..TRANSITIONS {
        let expected_velocity =
            RHO * f64::from(trajectory.velocities[t]) + BETA * f64::from(trajectory.controls[t]);
        let expected_position = f64::from(trajectory.positions[t]) + expected_velocity;
        assert!((f64::from(trajectory.velocities[t + 1]) - expected_velocity).abs() < 2e-7);
        assert!((f64::from(trajectory.positions[t + 1]) - expected_position).abs() < 2e-7);
        assert!(matches!(trajectory.controls[t], -1.0 | 1.0));
    }
}

#[test]
fn controls_are_exciting_on_train_and_have_direct_analytic_action_effect() {
    let train = fixture::generate(Split::Train);
    let ratio = fixture::training_excitation_ratio(&train);
    assert!(
        ratio >= fixture::MIN_TRAIN_EXCITATION_RATIO,
        "ratio={ratio}"
    );

    let trajectory = &train[0];
    let horizon_one = fixture::matched_forecasts(std::slice::from_ref(trajectory), 1);
    assert_eq!(horizon_one.len(), TRANSITIONS - HISTORY + 1);
    for matched in horizon_one {
        let expected = -2.0 * BETA * f64::from(trajectory.controls[matched.origin.origin]);
        let response = f64::from(matched.first_action_flipped_target - matched.target);
        assert!((response - expected).abs() < 3e-7);
        assert_eq!(
            matched.persistence,
            trajectory.positions[matched.origin.origin]
        );
    }
}

#[test]
fn every_horizon_uses_the_same_admissible_target_indices_for_all_baselines() {
    let data = fixture::generate(Split::Validation);
    for horizon in HORIZONS {
        let matched = fixture::matched_forecasts(&data, horizon);
        let origins_per_trajectory = TRANSITIONS - horizon - (HISTORY - 1) + 1;
        assert_eq!(matched.len(), 64 * origins_per_trajectory);
        for item in matched.iter().take(origins_per_trajectory) {
            assert!(item.origin.origin >= HISTORY - 1);
            assert!(item.origin.origin + horizon <= TRANSITIONS);
            let trajectory = &data[item.origin.trajectory];
            assert_eq!(item.persistence, trajectory.positions[item.origin.origin]);
            assert!(
                (item.target - trajectory.positions[item.origin.origin + horizon]).abs() < 2e-6
            );
        }
    }
}
