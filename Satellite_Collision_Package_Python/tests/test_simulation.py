from satellite_collision import CollisionConfig, run_case


def test_short_baseline_runs_and_returns_structured_outputs():
    result = run_case(CollisionConfig(contact_end_s=0.8, total_end_s=1.0, max_step_s=0.01))
    contact, attitude, wheel = result.history()
    assert not contact.empty
    assert not attitude.empty
    assert not wheel.empty
    assert result.summary()["ContactDataEndGlobal_s"] <= 0.800001
