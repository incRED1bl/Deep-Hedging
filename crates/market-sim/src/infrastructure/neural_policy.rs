use std::cell::RefCell;
use std::fmt;
use std::marker::PhantomData;

use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};

use crate::domain::classical::hedge_exposure;
use crate::domain::hedging::{
    HedgingPolicy, NeuralDecision, Observation, PolicyError, PolicyProvenance, TargetPosition,
};
use crate::domain::units::{Shares, TradingDays};

const FEATURES: usize = 6;

#[derive(Debug)]
pub enum ModelError {
    Json(serde_json::Error),
    InvalidModel,
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(error) => error.fmt(formatter),
            Self::InvalidModel => formatter
                .write_str("invalid model version, hidden layer, normalization or day count"),
        }
    }
}

impl std::error::Error for ModelError {}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HiddenUnit {
    weights: [f64; FEATURES],
    bias: f64,
    output_weight: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrototypeModel {
    #[serde(rename = "schema_version")]
    _schema_version: u32,
    hidden: Vec<HiddenUnit>,
    output_bias: f64,
}

// AI-assisted (OpenAI Codex). Checked against v1 regression and v2 inference tests.
#[derive(Deserialize)]
struct ModelVersion {
    schema_version: u32,
}

// Serde's derived struct visitors also accept positional sequences. Restrict
// these checkpoint fields to named objects while retaining derived field checks.
#[derive(Clone, Debug)]
struct NamedObject<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for NamedObject<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = NamedObject<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object with named fields")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(NamedObject)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Normalization {
    mean: [f64; FEATURES],
    scale: [f64; FEATURES],
}

impl Normalization {
    fn apply(&self, features: [f64; FEATURES]) -> [f64; FEATURES] {
        std::array::from_fn(|column| (features[column] - self.mean[column]) / self.scale[column])
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DenseLayer {
    weights: Vec<Vec<f64>>,
    bias: Vec<f64>,
}

impl DenseLayer {
    fn has_shape(&self, inputs: usize, outputs: usize) -> bool {
        self.weights.len() == outputs
            && self.bias.len() == outputs
            && self.weights.iter().all(|row| row.len() == inputs)
    }

    fn evaluate(
        &self,
        input: &[f64],
        output: &mut [f64],
        activation: fn(f64) -> f64,
    ) -> Result<(), PolicyError> {
        for ((slot, weights), bias) in output.iter_mut().zip(&self.weights).zip(&self.bias) {
            let value = *bias + sum_products(weights, input);
            if !value.is_finite() {
                return Err(PolicyError::EvaluationFailed);
            }
            *slot = activation(value);
        }
        Ok(())
    }
}

// Match CPython 3.12's Neumaier compensation for sum() over float products.
fn sum_products(weights: &[f64], input: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut correction = 0.0;
    for (weight, feature) in weights.iter().zip(input) {
        let product = weight * feature;
        let next = sum + product;
        correction += if sum.abs() >= product.abs() {
            (sum - next) + product
        } else {
            (product - next) + sum
        };
        sum = next;
    }
    if correction != 0.0 && correction.is_finite() {
        sum += correction;
    }
    sum
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PortableModel {
    #[serde(rename = "schema_version")]
    _schema_version: u32,
    normalization: NamedObject<Normalization>,
    layers: [NamedObject<DenseLayer>; 3],
}

impl PortableModel {
    fn is_valid(&self) -> bool {
        let [NamedObject(first), NamedObject(second), NamedObject(output)] = &self.layers;
        let width = first.bias.len();
        width > 0
            && first.has_shape(FEATURES, width)
            && second.has_shape(width, width)
            && output.has_shape(width, 1)
            && self.normalization.0.scale.iter().all(|scale| *scale > 0.0)
    }

    fn evaluate_batch(&self, batch: &mut InferenceBatch) -> Result<(), PolicyError> {
        let [NamedObject(first), NamedObject(second), NamedObject(output)] = &self.layers;
        let width = first.bias.len();
        let activation_count = width * batch.rows.len();
        batch.first.resize(activation_count, 0.0);
        batch.second.resize(activation_count, 0.0);

        for (row, activations) in batch.rows.iter().zip(batch.first.chunks_exact_mut(width)) {
            let features = self.normalization.0.apply(row.features);
            first.evaluate(&features, activations, f64::tanh)?;
        }
        for (input, activations) in batch
            .first
            .chunks_exact(width)
            .zip(batch.second.chunks_exact_mut(width))
        {
            second.evaluate(input, activations, f64::tanh)?;
        }
        for (row, input) in batch.rows.iter_mut().zip(batch.second.chunks_exact(width)) {
            output.evaluate(
                input,
                std::slice::from_mut(&mut row.logit),
                std::convert::identity,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum Model {
    Prototype(PrototypeModel),
    Portable(Box<PortableModel>),
}

#[derive(Clone, Debug)]
pub struct NeuralPolicy {
    model: Model,
    checkpoint_json: Box<str>,
    days_per_year: TradingDays,
    batch: RefCell<InferenceBatch>,
}

#[derive(Clone, Debug, Default)]
struct InferenceBatch {
    rows: Vec<InferenceRow>,
    first: Vec<f64>,
    second: Vec<f64>,
}

#[derive(Clone, Debug)]
struct InferenceRow {
    index: usize,
    features: [f64; FEATURES],
    exposure: f64,
    logit: f64,
}

impl NeuralPolicy {
    /// Load the portable export used for selected policies and research transfer.
    pub fn from_portable_json(input: &str, days_per_year: TradingDays) -> Result<Self, ModelError> {
        let policy = Self::from_json(input, days_per_year)?;
        match policy.model {
            Model::Portable(_) => Ok(policy),
            Model::Prototype(_) => Err(ModelError::InvalidModel),
        }
    }

    pub fn from_json(input: &str, days_per_year: TradingDays) -> Result<Self, ModelError> {
        let NamedObject(ModelVersion { schema_version }) =
            serde_json::from_str(input).map_err(ModelError::Json)?;
        let model = match schema_version {
            1 => {
                let model: PrototypeModel =
                    serde_json::from_str(input).map_err(ModelError::Json)?;
                if model.hidden.is_empty() {
                    return Err(ModelError::InvalidModel);
                }
                Model::Prototype(model)
            }
            2 => {
                let model: PortableModel = serde_json::from_str(input).map_err(ModelError::Json)?;
                if !model.is_valid() {
                    return Err(ModelError::InvalidModel);
                }
                Model::Portable(Box::new(model))
            }
            _ => return Err(ModelError::InvalidModel),
        };
        if days_per_year.get() == 0 {
            return Err(ModelError::InvalidModel);
        }
        Ok(Self {
            model,
            checkpoint_json: input.into(),
            days_per_year,
            batch: RefCell::new(InferenceBatch::default()),
        })
    }
}

impl HedgingPolicy for NeuralPolicy {
    fn provenance(&self) -> PolicyProvenance<'_> {
        PolicyProvenance::Neural {
            checkpoint_json: &self.checkpoint_json,
            days_per_year: self.days_per_year,
        }
    }

    fn targets(
        &self,
        observations: &[Observation],
        targets: &mut [TargetPosition],
    ) -> Result<(), PolicyError> {
        self.evaluate(observations, targets, None)
    }

    fn targets_with_decisions(
        &self,
        observations: &[Observation],
        targets: &mut [TargetPosition],
        decisions: &mut [Option<NeuralDecision>],
    ) -> Result<(), PolicyError> {
        if decisions.len() != observations.len() {
            return Err(PolicyError::BatchLengthMismatch);
        }
        decisions.fill(None);
        self.evaluate(observations, targets, Some(decisions))
    }
}

impl NeuralPolicy {
    fn evaluate(
        &self,
        observations: &[Observation],
        targets: &mut [TargetPosition],
        mut decisions: Option<&mut [Option<NeuralDecision>]>,
    ) -> Result<(), PolicyError> {
        if observations.len() != targets.len() {
            return Err(PolicyError::BatchLengthMismatch);
        }
        let mut batch = self.batch.borrow_mut();
        batch.rows.clear();
        for (index, (observation, target)) in
            observations.iter().zip(targets.iter_mut()).enumerate()
        {
            let Some(call) = observation.call else {
                target.target_shares = Shares::new(0.0).expect("zero shares");
                continue;
            };
            let exposure = hedge_exposure(call.underlying_exposure);
            batch.rows.push(InferenceRow {
                index,
                features: [
                    call.moneyness.get().ln(),
                    f64::from(call.time_to_expiry.get()) / f64::from(self.days_per_year.get()),
                    observation.annualized_volatility.get(),
                    observation.shares_held.get() / exposure.abs(),
                    exposure.signum(),
                    observation.commission.get(),
                ],
                exposure,
                logit: 0.0,
            });
        }
        match &self.model {
            Model::Prototype(model) => model.evaluate_batch(&mut batch.rows),
            Model::Portable(model) => model.evaluate_batch(&mut batch)?,
        }
        for row in &batch.rows {
            if !row.logit.is_finite() {
                return Err(PolicyError::EvaluationFailed);
            }
            let fraction = match &self.model {
                Model::Prototype(_) if row.logit < 0.0 => {
                    let exp = row.logit.exp();
                    exp / (1.0 + exp)
                }
                Model::Prototype(_) => 1.0 / (1.0 + (-row.logit).exp()),
                // Match the checkpoint exporter's sigmoid at whole-lot boundaries.
                Model::Portable(_) => 0.5 + 0.5 * (row.logit / 2.0).tanh(),
            };
            if let Some(decisions) = decisions.as_deref_mut() {
                decisions[row.index] = Some(NeuralDecision {
                    features: row.features,
                    target_fraction: fraction,
                });
            }
            let shares = row.exposure * fraction;
            targets[row.index].target_shares =
                Shares::new(shares).expect("sigmoid exposure is finite");
        }
        Ok(())
    }
}

impl PrototypeModel {
    fn evaluate_batch(&self, batch: &mut [InferenceRow]) {
        for row in batch.iter_mut() {
            row.logit = self.output_bias;
        }
        for unit in &self.hidden {
            for row in batch.iter_mut() {
                let activation = unit
                    .weights
                    .iter()
                    .zip(row.features)
                    .fold(unit.bias, |sum, (weight, feature)| sum + weight * feature);
                row.logit += unit.output_weight * activation.tanh();
            }
        }
    }
}
