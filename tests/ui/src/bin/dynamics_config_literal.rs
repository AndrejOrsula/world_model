use world_model::unstable::DynamicsConfig;

fn main() {
    let _config = DynamicsConfig {
        obs_dim: 4,
        ..DynamicsConfig::default()
    };
}
