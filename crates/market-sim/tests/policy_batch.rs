use market_sim::application::market_day::MarketDay;
use market_sim::application::ports::{ShockAddress, ShockKind, ShockSource};
use market_sim::application::scenario::PopulationCounts;
use market_sim::domain::classical::{BandWidth, ClassicalMethod, ClassicalPolicy};
use market_sim::domain::hedging::{
    CallExposure, CallObservation, HedgingPolicy, Moneyness, Observation, PolicyError,
    TargetPosition,
};
use market_sim::domain::market::{Fill, Order, Side};
use market_sim::domain::units::{
    AgentId, AnnualizedVolatility, ContractSize, FundingRate, LotSize, Lots, MarketStep, NetLots,
    OneWayCommissionRate, Shares, TradingDays,
};
use market_sim::infrastructure::config::parse_scenario;
use market_sim::infrastructure::neural_policy::{ModelError, NeuralPolicy};

const MODEL: &str = include_str!("fixtures/prototype-model.json");
const YEAR: TradingDays = TradingDays::new(252);

fn observation(
    moneyness: f64,
    remaining: u32,
    volatility: f64,
    held: f64,
    exposure: i32,
    fee: f64,
) -> Observation {
    let size = ContractSize::new(exposure.unsigned_abs()).unwrap();
    Observation {
        as_of: MarketStep::new(2),
        shares_held: Shares::new(held).unwrap(),
        annualized_volatility: AnnualizedVolatility::new(volatility).unwrap(),
        commission: OneWayCommissionRate::new(fee).unwrap(),
        call: Some(CallObservation {
            moneyness: Moneyness::new(moneyness).unwrap(),
            time_to_expiry: TradingDays::new(remaining),
            underlying_exposure: if exposure > 0 {
                CallExposure::Short(size)
            } else {
                CallExposure::Long(size)
            },
        }),
    }
}

fn empty_target() -> TargetPosition {
    TargetPosition {
        target_shares: Shares::new(0.0).unwrap(),
    }
}

#[test]
fn layer_major_batch_matches_independently_calculated_scalar_outputs() {
    let policy = NeuralPolicy::from_json(MODEL, YEAR).unwrap();
    let first = observation(1.04, 16, 0.22, 0.33, 1, 0.001);
    let second = observation(0.93, 4, 0.30, -0.40, -2, 0.003);
    let third = observation(1.0, 20, 0.19, 0.0, 1, 0.0);
    let input = [
        first,
        Observation {
            call: None,
            ..first
        },
        second,
        third,
    ];
    let mut output = [empty_target(); 4];
    policy.targets(&input, &mut output).unwrap();

    // The independent scalar reference evaluates one observation at a time.
    let expected = [
        0.722_429_277_812_440_5,
        0.0,
        -0.286_230_821_763_369_3,
        0.448_014_077_719_748_55,
    ];
    for (target, expected) in output.iter().zip(expected) {
        assert!((target.target_shares.get() - expected).abs() < 1e-14);
    }
    let mut single = [empty_target()];
    policy.targets(&[third], &mut single).unwrap();
    assert_eq!(single[0], output[3]);
    assert_eq!(
        policy.targets(&input, &mut single),
        Err(PolicyError::BatchLengthMismatch)
    );
}

#[test]
fn diagnostic_batches_capture_the_original_neural_inputs_and_output() {
    let model = NeuralPolicy::from_json(MODEL, YEAR).unwrap();
    let classical = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        FundingRate::new(0.0).unwrap(),
        YEAR,
    )
    .unwrap();
    let short_call = observation(1.0, 7, 0.2, 0.6, 3, 0.001);
    let inputs = [
        short_call,
        Observation {
            call: None,
            ..short_call
        },
    ];
    let mut targets = [empty_target(); 2];
    let mut decisions = [None; 2];
    model
        .targets_with_decisions(&inputs, &mut targets, &mut decisions)
        .unwrap();
    let action = decisions[0].unwrap();
    assert_eq!(
        action.features,
        [0.0, 7.0 / 252.0, 0.2, 0.6 / 3.0, 1.0, 0.001]
    );
    assert_eq!(action.target_fraction * 3.0, targets[0].target_shares.get());
    assert_eq!(decisions[1], None);
    for policy in [&model as &dyn HedgingPolicy, &classical] {
        assert_eq!(
            policy.targets_with_decisions(&inputs, &mut targets, &mut []),
            Err(PolicyError::BatchLengthMismatch)
        );
    }
    classical
        .targets_with_decisions(&inputs, &mut targets, &mut decisions)
        .unwrap();
    assert_eq!(decisions, [None; 2]);
}

#[test]
fn invalid_model_shape_and_nonfinite_inference_are_rejected() {
    let invalid =
        NeuralPolicy::from_json(r#"{"schema_version":1,"hidden":[],"output_bias":0}"#, YEAR)
            .unwrap_err();
    assert!(matches!(invalid, ModelError::InvalidModel));
    assert!(invalid.to_string().contains("hidden layer"));
    let malformed =
        NeuralPolicy::from_json(&MODEL.replace("0.0, 0.0, -4.0", "0.0, 0.0"), YEAR).unwrap_err();
    assert!(matches!(malformed, ModelError::Json(_)));
    assert!(malformed.to_string().contains("length"));
    assert!(NeuralPolicy::from_json(MODEL, TradingDays::new(0)).is_err());
    assert!(NeuralPolicy::from_json(&MODEL.replace("version\": 1", "version\": 2"), YEAR).is_err());

    let weights = r#"{"schema_version":1,"hidden":[{"weights":[0,0,1e308,-1e308,0,0],"bias":0,"output_weight":1}],"output_bias":0}"#;
    let policy = NeuralPolicy::from_json(weights, YEAR).unwrap();
    let input = [observation(1.0, 2, f64::MAX, f64::MAX, 1, 0.0)];
    assert_eq!(
        policy.targets(&input, &mut [empty_target()]),
        Err(PolicyError::EvaluationFailed)
    );
}

#[test]
fn classical_policies_exercise_limits_and_position_sign() {
    let rate = FundingRate::new(0.0).unwrap();
    assert!(BandWidth::new(-0.1).is_err());
    assert!(BandWidth::new(f64::NAN).is_err());
    assert!(
        ClassicalPolicy::new(ClassicalMethod::BlackScholes, rate, TradingDays::new(0)).is_err()
    );
    let policy = ClassicalPolicy::new(ClassicalMethod::BlackScholes, rate, YEAR).unwrap();
    let obs = observation(1.0, 1, 0.0, 0.1, -2, 0.0);
    assert_eq!(
        policy.targets(&[obs], &mut []),
        Err(PolicyError::BatchLengthMismatch)
    );
    let mut target = [empty_target()];
    policy.targets(&[obs], &mut target).unwrap();
    assert_eq!(target[0].target_shares.get(), -1.0);
}

// AI-assisted (OpenAI Codex). Scalar expectations exercise both hidden layers and normalization.
#[test]
fn selected_checkpoint_requires_the_portable_export() {
    NeuralPolicy::from_portable_json(&portable_model().to_string(), YEAR).unwrap();
    assert!(matches!(
        NeuralPolicy::from_portable_json(MODEL, YEAR),
        Err(ModelError::InvalidModel)
    ));
    assert!(NeuralPolicy::from_portable_json("{}", YEAR).is_err());
}

fn portable_model() -> serde_json::Value {
    serde_json::json!({
        "schema_version": 2,
        "normalization": {
            "mean": [0, 0, 0.125, 0, 0, 0],
            "scale": [1, 1, 0.25, 1, 1, 1]
        },
        "layers": [
            {"weights": [[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]], "bias": [0, 0]},
            {"weights": [[2, -1], [0, 0]], "bias": [0, 0]},
            {"weights": [[1, 0]], "bias": [0]}
        ]
    })
}

#[test]
fn portable_batch_matches_scalar_and_reuses_buffers() {
    let policy = NeuralPolicy::from_json(&portable_model().to_string(), YEAR).unwrap();
    let short = observation(1.0, 0, 0.25, 0.5, 2, 0.0);
    let long = observation(0.9, 20, 0.0, -1.0, -4, 0.004);
    let no_call = Observation {
        call: None,
        ..short
    };
    let mut output = [empty_target(); 3];

    policy
        .targets(&[short, no_call, long], &mut output)
        .unwrap();
    for (target, (volatility, fraction, exposure)) in output.iter().zip([
        (0.25_f64, 0.25_f64, 2.0),
        (0.0, 0.0, 0.0),
        (0.0, -0.25, -4.0),
    ]) {
        let logit = (2.0 * ((volatility - 0.125) / 0.25).tanh() - fraction.tanh()).tanh();
        let expected = exposure / (1.0 + (-logit).exp());
        assert!((target.target_shares.get() - expected).abs() < 1e-14);
    }
    policy.targets(&[], &mut []).unwrap();
    let expected = output[2];
    policy.targets(&[long], &mut output[..1]).unwrap();
    assert_eq!(output[0], expected);
}

#[test]
fn portable_loader_rejects_invalid_artifacts_and_inference_overflow() {
    use serde_json::json;

    for (pointer, value) in [
        ("/schema_version", json!(3)),
        ("/normalization/mean", json!([0])),
        ("/normalization/scale/2", json!(0)),
        ("/normalization/scale/2", json!(-1)),
        ("/layers/0/weights/0", json!([0])),
        ("/layers/0/bias", json!([])),
        ("/layers/1/bias", json!([0])),
        ("/layers/2/weights/0", json!([0])),
    ] {
        let mut model = portable_model();
        *model.pointer_mut(pointer).unwrap() = value;
        assert!(
            NeuralPolicy::from_json(&model.to_string(), YEAR).is_err(),
            "{pointer}"
        );
    }

    let model = portable_model();
    let policy = NeuralPolicy::from_json(&model.to_string(), YEAR).unwrap();
    // Normalizing a finite volatility can overflow before the first tanh.
    let overflow = observation(1.0, 2, f64::MAX, 0.0, 1, 0.0);
    assert_eq!(
        policy.targets(&[overflow], &mut [empty_target()]),
        Err(PolicyError::EvaluationFailed)
    );
    let input = observation(1.0, 2, 0.25, 0.0, 1, 0.0);
    for layer in [1, 2] {
        let mut model = portable_model();
        model["layers"][layer]["weights"][0][0] = json!(f64::MAX);
        model["layers"][layer]["bias"][0] = json!(f64::MAX);
        let policy = NeuralPolicy::from_json(&model.to_string(), YEAR).unwrap();
        assert_eq!(
            policy.targets(&[input], &mut [empty_target()]),
            Err(PolicyError::EvaluationFailed)
        );
    }
    let safe = observation(1.0, 2, 0.125, 0.0, 1, 0.0);
    let mut target = [empty_target()];
    policy.targets(&[safe], &mut target).unwrap();
    assert_eq!(target[0].target_shares.get(), 0.5);
}

#[derive(serde::Deserialize)]
struct OrderParityFixture {
    cases: Vec<OrderParityCase>,
    invalid_models: Vec<NamedModel>,
}

#[derive(serde::Deserialize)]
struct NamedModel {
    name: String,
    model: String,
}

#[derive(serde::Deserialize)]
struct OrderParityCase {
    #[serde(flatten)]
    checkpoint: NamedModel,
    lot_micros: u32,
    rows: Vec<OrderParityRow>,
}

#[derive(serde::Deserialize)]
struct OrderParityRow {
    moneyness: f64,
    remaining: u32,
    volatility: f64,
    held_lots: i64,
    exposure: i32,
    fee: f64,
    expected_shares: f64,
    expected_order_lots: i64,
}

fn order_parity_fixture() -> OrderParityFixture {
    serde_json::from_str(include_str!("fixtures/checkpoint-order-parity.json")).unwrap()
}

#[test]
fn python_checkpoint_parity_reaches_submitted_market_orders() {
    struct Counterparty(Side);

    impl ShockSource for Counterparty {
        fn draw(&self, address: ShockAddress) -> u64 {
            match (address.kind, self.0) {
                (ShockKind::AgentSignal, Side::Buy) => u64::MAX,
                (ShockKind::AgentSignal, Side::Sell) => 0,
                _ => 1 << 63,
            }
        }
    }

    let mut scenario = parse_scenario(include_str!("fixtures/simulation-config.json")).unwrap();
    scenario.population = PopulationCounts {
        fundamentalists: 0,
        trend_traders: 0,
        noise_traders: 1,
        hedgers: 1,
    };
    let noise_trader = AgentId::new(0);
    let hedger = AgentId::new(1);

    for case in order_parity_fixture().cases {
        let NamedModel { name, model } = case.checkpoint;
        scenario.instrument.lot_size = LotSize::new(case.lot_micros).unwrap();
        let market = MarketDay::new(&scenario).unwrap();
        let inputs: Vec<_> = case
            .rows
            .iter()
            .map(|row| {
                let held = scenario.instrument.shares(NetLots::new(row.held_lots));
                observation(
                    row.moneyness,
                    row.remaining,
                    row.volatility,
                    held.get(),
                    row.exposure,
                    row.fee,
                )
            })
            .collect();
        let policy = NeuralPolicy::from_json(&model, YEAR).unwrap();
        let mut targets = vec![empty_target(); inputs.len()];
        policy.targets(&inputs, &mut targets).unwrap();

        for (index, (row, target)) in case.rows.iter().zip(targets).enumerate() {
            let label = format!("{name}, row {index}");
            let held = NetLots::new(row.held_lots);
            let close = market.state().close;
            let expected_lots = row.expected_order_lots;
            let expected_order = Lots::new(expected_lots.unsigned_abs()).ok().map(|lots| {
                let side = if expected_lots > 0 {
                    Side::Buy
                } else {
                    Side::Sell
                };
                Order::new(hedger, side, lots, close)
            });
            assert_eq!(
                scenario
                    .limits
                    .hedge_order(scenario.instrument, hedger, held, target, close),
                Ok(expected_order),
                "{label}"
            );

            let reference_target = TargetPosition {
                target_shares: Shares::new(row.expected_shares).unwrap(),
            };
            assert_eq!(
                scenario.limits.hedge_order(
                    scenario.instrument,
                    hedger,
                    held,
                    reference_target,
                    close
                ),
                Ok(expected_order),
                "{label}: order from parsed Python reference"
            );

            // The noise trader has enough lots and a crossing limit to fill any
            // expected order. Testing both sides also detects a spurious order.
            for counterparty in [Side::Buy, Side::Sell] {
                let prepared = market
                    .prepare(
                        &Counterparty(counterparty),
                        &[NetLots::new(0), held],
                        &[target],
                    )
                    .unwrap();
                let expected_fill = expected_order
                    .filter(|order| order.side() != counterparty)
                    .map(|order| {
                        let (buyer, seller) = if counterparty == Side::Buy {
                            (noise_trader, hedger)
                        } else {
                            (hedger, noise_trader)
                        };
                        Fill::new(buyer, seller, order.lots(), close).unwrap()
                    });
                assert_eq!(prepared.fills(), expected_fill.as_slice(), "{label}");
            }
            let shares = target.target_shares.get();
            assert!(
                (shares - row.expected_shares).abs() <= 1e-12,
                "{label}: Rust {shares}, Python {}",
                row.expected_shares
            );
        }
    }
}

#[test]
fn expired_calls_have_flat_classical_targets() {
    for method in [
        ClassicalMethod::BlackScholes,
        ClassicalMethod::Leland,
        ClassicalMethod::Band {
            width: BandWidth::new(0.2).unwrap(),
        },
    ] {
        let policy = ClassicalPolicy::new(method, FundingRate::new(0.0).unwrap(), YEAR).unwrap();
        for exposure in [100, -100] {
            for moneyness in [0.8, 1.0, 1.2] {
                let obs = observation(moneyness, 0, 0.2, 15.0, exposure, 0.001);
                let mut target = [TargetPosition {
                    target_shares: obs.shares_held,
                }];
                policy.targets(&[obs], &mut target).unwrap();
                assert_eq!(target[0].target_shares.get(), 0.0, "{method:?}, {obs:?}");
            }
        }
    }
}

#[test]
fn no_trade_band_clips_each_edge_to_the_signed_call_exposure() {
    let policy = ClassicalPolicy::new(
        ClassicalMethod::Band {
            width: BandWidth::new(0.2).unwrap(),
        },
        FundingRate::new(0.0).unwrap(),
        YEAR,
    )
    .unwrap();
    for exposure in [100, -100] {
        let direction = f64::from(exposure).signum();
        // At zero volatility the live hedge centers are 0, 50 and 100 shares for a short call.
        for (moneyness, held, expected) in [
            (0.8, -10.0, 0.0),
            (0.8, 15.0, 15.0),
            (0.8, 25.0, 20.0),
            (1.0, 20.0, 30.0),
            (1.0, 55.0, 55.0),
            (1.0, 80.0, 70.0),
            (1.2, 75.0, 80.0),
            (1.2, 90.0, 90.0),
            (1.2, 110.0, 100.0),
        ] {
            let obs = observation(moneyness, 1, 0.0, direction * held, exposure, 0.0);
            let mut target = [empty_target()];
            policy.targets(&[obs], &mut target).unwrap();
            assert_eq!(
                target[0].target_shares.get(),
                direction * expected,
                "{obs:?}"
            );
        }
    }
}

#[test]
fn portable_loader_rejects_python_positional_records() {
    for NamedModel { name, model } in order_parity_fixture().invalid_models {
        assert!(NeuralPolicy::from_json(&model, YEAR).is_err(), "{name}");
    }
}

#[test]
#[ignore = "requires the exported Python checkpoint and reference rows"]
fn external_portable_checkpoint_matches_python_targets() {
    #[derive(serde::Deserialize)]
    struct ReferenceRow {
        moneyness: f64,
        remaining: u32,
        volatility: f64,
        held: f64,
        exposure: i32,
        fee: f64,
        expected_shares: f64,
    }

    let model = std::fs::read_to_string(std::env::var_os("NEURAL_CHECKPOINT").unwrap()).unwrap();
    let reference = std::fs::read_to_string(std::env::var_os("NEURAL_REFERENCE").unwrap()).unwrap();
    let rows: Vec<ReferenceRow> = serde_json::from_str(&reference).unwrap();
    assert!(!rows.is_empty());
    let inputs: Vec<_> = rows
        .iter()
        .map(|row| {
            let mut observation = observation(
                row.moneyness,
                row.remaining,
                row.volatility,
                row.held,
                if row.exposure == 0 { 1 } else { row.exposure },
                row.fee,
            );
            if row.exposure == 0 {
                observation.call = None;
            }
            observation
        })
        .collect();
    let policy = NeuralPolicy::from_json(&model, YEAR).unwrap();
    let mut targets = vec![empty_target(); rows.len()];
    policy.targets(&inputs, &mut targets).unwrap();
    let mut max_error = 0.0_f64;
    for (index, (target, row)) in targets.iter().zip(&rows).enumerate() {
        let shares = target.target_shares.get();
        let error = (shares - row.expected_shares).abs();
        max_error = max_error.max(error);
        assert!(
            error <= 1e-12,
            "row {index}: Rust {shares}; Python {}",
            row.expected_shares
        );
        let exposure = f64::from(row.exposure);
        assert!((exposure.min(0.0)..=exposure.max(0.0)).contains(&shares));
    }
    println!(
        "Compared {} rows; max absolute share error {max_error:e}",
        rows.len()
    );
}

#[test]
fn zero_commission_leland_matches_bs_orders_at_a_lot_boundary() {
    let scenario = parse_scenario(include_str!("fixtures/integrated-scenario.json")).unwrap();
    let rate = FundingRate::new(0.0).unwrap();
    let bs = ClassicalPolicy::new(ClassicalMethod::BlackScholes, rate, YEAR).unwrap();
    let leland = ClassicalPolicy::new(ClassicalMethod::Leland, rate, YEAR).unwrap();
    for (exposure, expected_side) in [(1, Side::Buy), (-1, Side::Sell)] {
        let obs = observation(1.0, 10, 0.251_689_841_386_960_6, 0.0, exposure, 0.0);
        let order = |policy: &ClassicalPolicy| {
            let mut target = [empty_target()];
            policy.targets(&[obs], &mut target).unwrap();
            scenario
                .limits
                .hedge_order(
                    scenario.instrument,
                    AgentId::new(0),
                    NetLots::new(0),
                    target[0],
                    scenario.initial_close,
                )
                .unwrap()
                .unwrap()
        };
        let expected = order(&bs);
        assert_eq!(
            (expected.side(), expected.lots().get()),
            (expected_side, 51)
        );
        assert_eq!(order(&leland), expected);
    }
}

#[test]
fn neural_sigmoid_preserves_tail_targets_and_whole_lot_orders() {
    let scenario = parse_scenario(include_str!("fixtures/integrated-scenario.json")).unwrap();
    // A positive sub-lot target keeps the final held lot; genuine underflow liquidates it.
    for (bias, expected, held_lots, expected_sale) in [
        (-40.0, 4.248_354_255_291_589e-18, 1, 0),
        (-700.0, 9.859_676_543_759_77e-305, 1, 0),
        (-1000.0, 0.0, 1, 1),
        (0.0, 0.5, 50, 0),
        (700.0, 1.0, 100, 0),
    ] {
        let model = serde_json::json!({"schema_version":1, "hidden":[{"weights":[0,0,0,0,0,0], "bias":0, "output_weight":0}], "output_bias":bias});
        let policy = NeuralPolicy::from_json(&model.to_string(), YEAR).unwrap();
        let held = NetLots::new(held_lots);
        let obs = observation(1.0, 1, 0.2, scenario.instrument.shares(held).get(), 1, 0.0);
        let mut target = [empty_target()];
        policy.targets(&[obs], &mut target).unwrap();
        let order = scenario
            .limits
            .hedge_order(
                scenario.instrument,
                AgentId::new(0),
                held,
                target[0],
                scenario.initial_close,
            )
            .unwrap();
        assert_eq!(
            order.map(|order| (order.side(), order.lots().get())),
            (expected_sale > 0).then_some((Side::Sell, expected_sale)),
            "logit {bias}"
        );
        assert!(
            (target[0].target_shares.get() - expected).abs() <= expected * 1e-14,
            "logit {bias}"
        );
    }
}

#[test]
fn deterministic_hedges_follow_the_cash_funding_boundary() {
    for (days, remaining, rate, spot, strike) in [
        (1, 1, 0.16, 25_u32, 29_u32),
        (252, 1, 0.082, 126000, 126041),
        (1, 1, -0.2, 125, 100),
        (1, 1, -0.75, 400, 100),
        (1, 3, 0.05, 8000, 9261),
        (1, 3, 1.0, 100, 800),
    ] {
        let policy = ClassicalPolicy::new(
            ClassicalMethod::BlackScholes,
            FundingRate::new(rate).unwrap(),
            TradingDays::new(days),
        )
        .unwrap();
        let boundary = f64::from(spot) / f64::from(strike);
        for (ratio, expected) in [
            (f64::from(spot - 1) / f64::from(strike), 0.0),
            (boundary.next_down(), 0.0),
            (boundary, 50.0),
            (boundary.next_up(), 100.0),
            (f64::from(spot + 1) / f64::from(strike), 100.0),
        ] {
            let obs = observation(ratio, remaining, 0.0, 0.0, 100, 0.0);
            let mut target = [empty_target()];
            policy.targets(&[obs], &mut target).unwrap();
            assert_eq!(
                target[0].target_shares.get(),
                expected,
                "moneyness {ratio}, rate {rate}, D={days}, remaining={remaining}"
            );
        }
    }
}

#[test]
fn pricing_rejects_a_nonpositive_daily_funding_factor() {
    for rate in [-2.0, -2.5] {
        assert!(
            ClassicalPolicy::new(
                ClassicalMethod::BlackScholes,
                FundingRate::new(rate).unwrap(),
                TradingDays::new(2)
            )
            .is_err()
        );
    }
}

#[test]
fn tiny_positive_volatility_keeps_the_forward_delta_at_the_funded_strike() {
    let policy = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        FundingRate::new(0.25).unwrap(),
        TradingDays::new(1),
    )
    .unwrap();
    for (remaining, spot, strike) in [(1, 80_u32, 100_u32), (2, 64, 100)] {
        for (ticks, expected) in [(spot, 50.0), (spot - 1, 0.0), (spot + 1, 100.0)] {
            let obs = observation(
                f64::from(ticks) / f64::from(strike),
                remaining,
                1e-18,
                0.0,
                100,
                0.0,
            );
            let mut target = [empty_target()];
            policy.targets(&[obs], &mut target).unwrap();
            assert_eq!(
                target[0].target_shares.get(),
                expected,
                "{ticks}/{strike}, {remaining} days"
            );
        }
    }
    // One-year ATM-forward delta is Phi(sigma/2), including at ordinary volatility.
    let mut target = [empty_target()];
    policy
        .targets(&[observation(0.8, 1, 0.2, 0.0, 100, 0.0)], &mut target)
        .unwrap();
    assert!((target[0].target_shares.get() - 53.982_783_727_702_9).abs() < 1e-12);
}

#[test]
fn subnormal_discount_keeps_forward_moneyness_in_the_log_domain() {
    let policy = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        FundingRate::new(1.0).unwrap(),
        TradingDays::new(1),
    )
    .unwrap();
    // With 100% simple daily funding, the forward strike for 1023 days is 2^-1023.
    let days = 1023;
    let sigma = 0.1;
    let observation = observation(f64::MIN_POSITIVE / 2.0, days, sigma, 0.0, 1, 0.0);
    let mut target = [empty_target()];
    policy.targets(&[observation], &mut target).unwrap();
    let expected = 0.5 * libm::erfc(-sigma * f64::from(days).sqrt() / (2.0 * 2.0_f64.sqrt()));
    assert!((target[0].target_shares.get() - expected).abs() < 1e-13);
}
