#![cfg(feature = "flex")]

use burn::tensor::{Device, Tensor, TensorData};
use world_model::unstable::{
    ConvEncoder, GruCell, LatentEncoder, MixedComponentDescriptor, MixedEncoder, Mlp, Twohot,
    continue_bce, soft_latent_unimix, straight_through_unimix, symexp, symlog,
};

#[test]
fn shared_primitives_are_reachable_through_unstable() {
    assert!((symexp(symlog(-3.0)) - -3.0).abs() < 1e-5);

    let codec = Twohot::new(3, 2.0);
    let mut encoded = vec![0.0; codec.bins()];
    codec.encode_into(0.0, &mut encoded);
    assert_eq!(encoded, [0.0, 1.0, 0.0]);
    assert_eq!(codec.decode(&encoded), 0.0);

    let device = Device::flex();
    let logits = Tensor::from_data(TensorData::new(vec![0.0, 1.0], [1, 1, 2]), &device);
    let soft = soft_latent_unimix(logits.clone(), 0.1);
    assert_eq!(soft.dims(), [1, 2]);

    let mut rng = rand::rng();
    let sampled = straight_through_unimix(logits.clone(), &mut rng, &device, 0.1);
    assert_eq!(sampled.dims(), [1, 1, 2]);

    let continuation = continue_bce(
        Tensor::from_data(TensorData::new(vec![0.0], [1, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0], [1, 1]), &device),
        1.0,
    );
    assert_eq!(continuation.dims(), [1]);
    assert!(continuation.into_data().try_to_vec::<f32>().unwrap()[0].is_finite());
}

#[test]
fn checked_compat_constructors_build_all_primitive_and_mixed_variants() {
    let device = Device::flex();
    let mlp = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let gru = GruCell::try_new_compat(2, 3, &device).unwrap();
    let conv = ConvEncoder::try_new_compat(1, 4, 4, 2, &device).unwrap();
    let mixed = MixedEncoder::try_new_compat(
        &[
            MixedComponentDescriptor::State { offset: 0, dim: 2 },
            MixedComponentDescriptor::Pixels {
                offset: 2,
                channels: 1,
                height: 4,
                width: 4,
            },
        ],
        18,
        4,
        2,
        &device,
    )
    .unwrap();

    let vector = Tensor::from_data(TensorData::new(vec![1.0, -2.0, 3.0], [1, 3]), &device);
    let mlp_first = mlp.forward(vector.clone());
    let mlp_second = mlp.forward(vector);
    assert_eq!(mlp_first.dims(), [1, 2]);
    assert_ne!(values(mlp_first.clone()), [0.0, 0.0]);
    assert_eq!(values(mlp_first), values(mlp_second));

    let x = Tensor::from_data(TensorData::new(vec![1.0, -0.5], [1, 2]), &device);
    let h = Tensor::from_data(TensorData::new(vec![0.25, -0.75, 1.5], [1, 3]), &device);
    let next = gru.step(x, h);
    assert_eq!(next.dims(), [1, 3]);
    assert_nonzero(next);

    let image_values: Vec<f32> = (0..16).map(|n| n as f32 / 8.0 - 1.0).collect();
    let image = Tensor::from_data(TensorData::new(image_values.clone(), [1, 16]), &device);
    let pixels = conv.forward_flat(image);
    assert_eq!(pixels.dims(), [1, 2]);
    assert_nonzero(pixels);

    let mixed_values = [1.0, -0.5].into_iter().chain(image_values).collect();
    let observation = Tensor::from_data(TensorData::new(mixed_values, [1, 18]), &device);
    let mixed_encoder = LatentEncoder::Mixed(mixed);
    let encoded = mixed_encoder.forward(observation);
    assert_eq!(encoded.dims(), [1, 2]);
    assert_nonzero(encoded);
}

#[cfg(feature = "training")]
#[test]
fn compat_primitive_outputs_keep_attached_input_gradients() {
    let device = Device::flex().autodiff();
    let mlp = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let input =
        Tensor::from_data(TensorData::new(vec![3.0, 2.0, 1.0], [1, 3]), &device).require_grad();
    let gradients = mlp.forward(input.clone()).sum().backward();
    assert_gradient(input.grad(&gradients).unwrap());

    let gru = GruCell::try_new_compat(2, 3, &device).unwrap();
    let input = Tensor::from_data(TensorData::new(vec![1.0, 2.0], [1, 2]), &device).require_grad();
    let hidden = Tensor::from_data(TensorData::new(vec![0.5, 1.5, 2.5], [1, 3]), &device);
    let gradients = gru.step(input.clone(), hidden).sum().backward();
    assert_gradient(input.grad(&gradients).unwrap());

    let conv = ConvEncoder::try_new_compat(1, 4, 4, 2, &device).unwrap();
    let image = Tensor::from_data(
        TensorData::new((0..16).map(|n| n as f32 / 8.0 + 0.25).collect(), [1, 16]),
        &device,
    )
    .require_grad();
    let gradients = conv.forward_flat(image.clone()).sum().backward();
    assert_gradient(image.grad(&gradients).unwrap());

    let mixed = MixedEncoder::try_new_compat(
        &[
            MixedComponentDescriptor::State { offset: 0, dim: 2 },
            MixedComponentDescriptor::Pixels {
                offset: 2,
                channels: 1,
                height: 4,
                width: 4,
            },
        ],
        18,
        4,
        2,
        &device,
    )
    .unwrap();
    let observation = Tensor::from_data(
        TensorData::new(
            vec![1.0, 2.0]
                .into_iter()
                .chain((0..16).map(|n| n as f32 / 8.0 + 0.25))
                .collect(),
            [1, 18],
        ),
        &device,
    )
    .require_grad();
    let gradients = mixed.forward(observation.clone()).sum().backward();
    assert_gradient(observation.grad(&gradients).unwrap());
}

#[test]
fn checked_compat_constructors_refuse_invalid_or_unrepresentable_shapes() {
    let device = Device::flex();
    assert!(Mlp::try_new_compat(0, 2, 1, &device).is_err());
    assert!(Mlp::try_new_compat(usize::MAX, 2, 1, &device).is_err());
    assert!(Mlp::try_new_compat(isize::MAX as usize / 4, 1, 1, &device).is_err());
    assert!(GruCell::try_new_compat(usize::MAX, 1, &device).is_err());
    assert!(ConvEncoder::try_new_compat(1, usize::MAX, 1, 1, &device).is_err());
    assert!(
        MixedEncoder::try_new_compat(
            &[MixedComponentDescriptor::State { offset: 1, dim: 2 }],
            3,
            2,
            1,
            &device,
        )
        .is_err()
    );
    assert!(
        MixedEncoder::try_new_compat(
            &[MixedComponentDescriptor::Pixels {
                offset: 0,
                channels: usize::MAX,
                height: 2,
                width: 1,
            }],
            1,
            2,
            1,
            &device,
        )
        .is_err()
    );
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

fn assert_nonzero<const D: usize>(tensor: Tensor<D>) {
    let values = values(tensor);
    assert!(values.iter().all(|value| value.is_finite()));
    assert!(values.iter().any(|value| value.abs() > 1.0e-8));
}

#[cfg(feature = "training")]
fn assert_gradient<const D: usize>(gradient: Tensor<D>) {
    let values = values(gradient);
    assert!(values.iter().all(|value| value.is_finite()));
    assert!(values.iter().any(|value| value.abs() > 1.0e-8));
}
