use world_model::unstable::TwohotError;

fn describe(error: TwohotError) -> &'static str {
    match error {
        TwohotError::InvalidBins => "bins",
        TwohotError::UnrepresentableGrid => "grid",
        TwohotError::NonFiniteTarget => "target",
        TwohotError::OutputLength { .. } => "length",
    }
}

fn main() {
    let _ = describe(TwohotError::InvalidBins);
}
