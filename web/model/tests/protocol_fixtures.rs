use std::collections::HashSet;

use serde_json::Value;
use world_model_web::PROTOCOL_SCHEMA;
use world_model_web::engine::{ForecastRequest, validate_request};

fn finite_vector(value: &Value, length: usize) -> bool {
    value.as_array().is_some_and(|values| {
        values.len() == length
            && values
                .iter()
                .all(|entry| entry.as_f64().is_some_and(f64::is_finite))
    })
}

fn finite_rows(value: &Value, length: Option<usize>, row_length: usize) -> bool {
    value.as_array().is_some_and(|rows| {
        length.is_none_or(|expected| rows.len() == expected)
            && rows.iter().all(|row| finite_vector(row, row_length))
    })
}

fn finite_values(value: &Value, length: usize) -> bool {
    value.as_array().is_some_and(|values| {
        values.len() == length
            && values
                .iter()
                .all(|entry| entry.as_f64().is_some_and(f64::is_finite))
    })
}

fn response_metric_is_valid(value: &Value) -> bool {
    value
        .as_f64()
        .is_some_and(|number| number.is_finite() && number >= 0.0)
}

#[test]
fn shared_protocol_fixture_matches_rust_contract() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/protocol-v2.json"))
            .expect("shared protocol fixture is valid JSON");
    let request: ForecastRequest =
        serde_json::from_value(fixture["request"].clone()).expect("fixture request deserializes");
    assert_eq!(request.schema, PROTOCOL_SCHEMA);
    assert!(validate_request(&request).is_ok());

    let response = &fixture["response"];
    assert_eq!(
        response["schema"].as_u64(),
        Some(u64::from(PROTOCOL_SCHEMA))
    );
    assert_eq!(response["seed"].as_u64(), Some(u64::from(request.seed)));
    assert_eq!(response["horizon"].as_u64(), Some(request.horizon as u64));
    assert!(response["backend"].is_string());
    assert!(response["trained"].is_boolean());
    assert!(response["updates"].as_u64().is_some());

    let horizon = request.horizon;
    assert!(finite_rows(&response["history"], None, 4));
    assert!(
        response["history"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty())
    );
    assert!(finite_vector(&response["initial"], 4));

    let model = &response["model"];
    assert_eq!(model["family"].as_str(), Some("dynamics"));
    assert!(model["trained"].is_boolean());
    assert!(model["updates"].as_u64().is_some());

    let branches = response["branches"]
        .as_array()
        .expect("branches is an array");
    assert_eq!(branches.len(), 3);
    let mut ids = HashSet::new();
    for branch in branches {
        let id = branch["id"].as_str().expect("branch id is a string");
        assert!(ids.insert(id), "branch ids are unique");
        assert!(finite_rows(&branch["actions"], Some(horizon), 2));
        assert!(finite_rows(&branch["predicted"], Some(horizon + 1), 4));
        assert!(finite_rows(&branch["truth"], Some(horizon + 1), 4));
        assert!(finite_values(&branch["error"], horizon));
        assert!(response_metric_is_valid(&branch["rmse"]));
        assert!(response_metric_is_valid(&branch["persistenceRmse"]));
    }
    for id in ["coast", "command", "brake"] {
        assert!(ids.contains(id), "required branch {id} is present");
    }
}
