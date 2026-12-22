"""Standard full-system cases from the scenario inventory."""

STANDARD_CASES = (
    "attitude_priority_hover", "attitude_priority_inclined_exit", "attitude_priority_inverted",
    "blade_film_exit", "coupled_exit", "distributed_wave_exit", "dynamic_wake_exit", "hover",
    "hull_film_exit", "near_water_hover", "sectional_exit", "spectrum_exit", "still_entry",
    "still_exit", "spectrum_coupled_exit", "travel_exit",
)
BENCHMARK_CASE = "spectrum_coupled_exit_wake10ms"
SPECTRUM_CLOCKS = {
    "spectrum_coupled_exit": (.001, 10001),
    BENCHMARK_CASE: (.01, 1001),
}
CASE_OVERRIDES = {
    BENCHMARK_CASE: ("spectrum_coupled_exit", {"model_versions": {"wake_period_s": .01}}),
}
