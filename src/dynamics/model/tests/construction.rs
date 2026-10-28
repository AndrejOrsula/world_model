use super::*;

#[test]
fn revision_counter_reports_exhaustion_without_wrapping() {
    let counter = AtomicU64::new(u64::MAX);
    assert_eq!(checked_next_counter(&counter), None);
    assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
}

#[test]
fn keyed_initialization_is_path_stable_and_bounded() {
    use burn::module::{Module, ModuleVisitor};
    struct Values {
        tensors: Vec<Vec<f32>>,
        bounds: Vec<f32>,
        last_bound: f32,
    }
    impl ModuleVisitor for Values {
        fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<D>>) {
            let dims = param.val().dims();
            let fan_in = if D == 4 {
                dims[1..].iter().product::<usize>()
            } else if D == 2 {
                dims[0]
            } else {
                0
            };
            if fan_in != 0 {
                self.last_bound = 1.0 / (fan_in as f32).sqrt();
            }
            self.bounds.push(self.last_bound);
            self.tensors
                .push(param.val().into_data().try_to_vec::<f32>().unwrap());
        }
    }
    fn values(model: &Model) -> Values {
        let mut values = Values {
            tensors: Vec::new(),
            bounds: Vec::new(),
            last_bound: 1.0,
        };
        model.visit(&mut values);
        values
    }

    // The unrelated draw below advances Flex's global RNG on purpose.
    let _rng = crate::internal::test_rng::FlexRngGuard::lock();
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(8),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(8),
        ..Default::default()
    }])
    .unwrap();
    let key = crate::dynamics::noise::NoiseKey::new(101);
    let first = config
        .build_model_with_init(&device, Init::Keyed(key))
        .unwrap();
    let _unrelated = Tensor::<1>::random([37], burn::tensor::Distribution::Default, &device);
    let same = config
        .build_model_with_init(&device, Init::Keyed(key))
        .unwrap();
    let other = config
        .build_model_with_init(
            &device,
            Init::Keyed(crate::dynamics::noise::NoiseKey::new(102)),
        )
        .unwrap();
    let first_values = values(&first);
    assert_eq!(first_values.tensors, values(&same).tensors);
    assert_ne!(first_values.tensors, values(&other).tensors);

    for (parameter, bound) in first_values.tensors.iter().zip(&first_values.bounds) {
        assert!(parameter.iter().all(|value| value.abs() <= *bound));
    }

    let pixel_config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(8),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(8),
        obs_dim: crate::config::Field::Set(192),
        pixel: crate::config::Field::Set(Some((3, 8, 8))),
        ..Default::default()
    }])
    .unwrap();
    let pixel_model = pixel_config
        .build_model_with_init(&device, Init::Keyed(key))
        .unwrap();
    let pixel_values = values(&pixel_model);
    assert_ne!(pixel_values.tensors.len(), 0);
    for (parameter, bound) in pixel_values.tensors.iter().zip(&pixel_values.bounds) {
        assert!(parameter.iter().all(|value| value.abs() <= *bound));
    }
}
