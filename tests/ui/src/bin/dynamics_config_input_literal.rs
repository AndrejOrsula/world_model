use world_model::config::Field;
use world_model::dynamics::ConfigInput;

fn main() {
    let _layer = ConfigInput {
        obs_dim: Field::Set(4),
        ..Default::default()
    };
}
