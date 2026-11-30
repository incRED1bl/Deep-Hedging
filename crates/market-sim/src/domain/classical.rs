use super::hedging::{
    CallExposure, HedgingPolicy, Observation, PolicyError, PolicyProvenance, TargetPosition,
};
use super::units::{DomainError, FundingRate, Shares, TradingDays};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClassicalMethod {
    BlackScholes,
    Leland,
    Band { width: BandWidth },
}

/// No-trade half-width as a fraction of the contract's share exposure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandWidth(f64);

impl BandWidth {
    pub const fn get(self) -> f64 {
        self.0
    }

    pub fn new(width: f64) -> Result<Self, DomainError> {
        if !(0.0..=1.0).contains(&width) {
            return Err(DomainError::InvalidValue("hedge band width"));
        }
        Ok(Self(width))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassicalPolicy {
    method: ClassicalMethod,
    annual_rate: FundingRate,
    days_per_year: TradingDays,
}

impl ClassicalPolicy {
    pub fn new(
        method: ClassicalMethod,
        annual_rate: FundingRate,
        days_per_year: TradingDays,
    ) -> Result<Self, DomainError> {
        annual_rate.daily_funding_ratio(days_per_year)?;
        Ok(Self {
            method,
            annual_rate,
            days_per_year,
        })
    }
}

impl HedgingPolicy for ClassicalPolicy {
    fn provenance(&self) -> PolicyProvenance<'_> {
        PolicyProvenance::Classical {
            method: self.method,
            annual_funding_rate: self.annual_rate,
            days_per_year: self.days_per_year,
        }
    }

    fn targets(
        &self,
        observations: &[Observation],
        targets: &mut [TargetPosition],
    ) -> Result<(), PolicyError> {
        if observations.len() != targets.len() {
            return Err(PolicyError::BatchLengthMismatch);
        }
        let pricing = CallPricing::new(self.annual_rate, self.days_per_year)
            .expect("classical policy constructor validated the funding terms");
        for (observation, target) in observations.iter().zip(targets) {
            let Some(call) = observation
                .call
                .filter(|call| call.time_to_expiry.get() > 0)
            else {
                target.target_shares = Shares::new(0.0).expect("zero shares");
                continue;
            };
            let exposure = hedge_exposure(call.underlying_exposure);
            let annualized = observation.annualized_volatility.get();
            let width = match self.method {
                ClassicalMethod::Band { width } => width.0,
                _ => 0.0,
            };
            let volatility =
                if self.method == ClassicalMethod::Leland && observation.commission.get() != 0.0 {
                    let adjustment = observation.commission.get()
                        * (8.0 * pricing.days_per_year / std::f64::consts::PI).sqrt();
                    annualized.sqrt() * (annualized + adjustment).sqrt()
                } else {
                    annualized
                };
            if !(volatility * (f64::from(call.time_to_expiry.get()) / pricing.days_per_year).sqrt())
                .is_finite()
            {
                return Err(PolicyError::EvaluationFailed);
            }
            let delta = pricing
                .terms(call.moneyness.get(), call.time_to_expiry, volatility)
                .0;
            let center = exposure * delta;
            let band = exposure.abs() * width;
            let min = (center - band).max(exposure.min(0.0));
            let max = (center + band).min(exposure.max(0.0));
            let position = observation.shares_held.get().clamp(min, max);
            target.target_shares = Shares::new(position).expect("finite delta and exposure");
        }
        Ok(())
    }
}

pub(crate) fn hedge_exposure(exposure: CallExposure) -> f64 {
    match exposure {
        CallExposure::Short(size) => f64::from(size.get()),
        CallExposure::Long(size) => -f64::from(size.get()),
    }
}

/// Discounting implied by the ledger's simple daily funding before rounding cash.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CallPricing {
    days_per_year: f64,
    log_daily_growth: f64,
    daily_discount_ratio: (u64, u64),
}

impl CallPricing {
    pub(crate) fn new(rate: FundingRate, days_per_year: TradingDays) -> Result<Self, DomainError> {
        let (principal, funded) = rate.daily_funding_ratio(days_per_year)?;
        let days_per_year = f64::from(days_per_year.get());
        let daily_rate = rate.get() / days_per_year;
        // log1p retains small rates. Near a zero funding factor use its integer-derived ratio.
        let log_daily_growth = if daily_rate < -0.5 {
            (funded as f64 / principal as f64).ln()
        } else {
            daily_rate.ln_1p()
        };
        Ok(Self {
            days_per_year,
            log_daily_growth,
            daily_discount_ratio: (principal, funded),
        })
    }

    /// No-dividend European call delta and premium as a fraction of its strike.
    pub(crate) fn terms(
        self,
        moneyness: f64,
        remaining: TradingDays,
        volatility: f64,
    ) -> (f64, f64) {
        let days = f64::from(remaining.get());
        let total_volatility = volatility * (days / self.days_per_year).sqrt();
        let log_growth = days * self.log_daily_growth;
        if total_volatility == 0.0 {
            let strike = self.discounted_strike(remaining.get(), log_growth);
            let delta = if moneyness > strike {
                1.0
            } else if moneyness < strike {
                0.0
            } else {
                0.5
            };
            return (delta, (moneyness - strike).max(0.0));
        }
        let log_spot = moneyness.ln();
        let mut log_forward = log_spot + log_growth;
        // Around the funded strike, adding opposing logarithms can erase the sign
        // or introduce a spurious move larger than a narrow volatility interval.
        let cancellation_range = log_spot
            .abs()
            .min(log_growth.abs())
            .min(std::f64::consts::LN_2);
        if log_forward.abs() < cancellation_range {
            let strike = self.discounted_strike(remaining.get(), log_growth);
            if strike.is_normal() {
                log_forward = ((moneyness - strike) / strike).ln_1p();
            }
        }
        let standardized = log_forward / total_volatility;
        let half_volatility = total_volatility / 2.0;
        let delta = normal_cdf(standardized + half_volatility);
        let lower = standardized - half_volatility;
        let discounted_probability = (-log_growth + log_normal_cdf(lower)).exp();
        let price_ratio = moneyness * delta - discounted_probability;
        (delta, price_ratio.clamp(0.0, moneyness))
    }

    fn discounted_strike(self, days: u32, log_growth: f64) -> f64 {
        let (principal, funded) = self.daily_discount_ratio;
        // An exact threshold on the u64 price grid has a reduced numerator and
        // denominator that both fit in u64, even after compounding all days.
        let (mut gcd, mut remainder) = (principal, funded);
        while remainder != 0 {
            (gcd, remainder) = (remainder, gcd % remainder);
        }
        match (
            (principal / gcd).checked_pow(days),
            (funded / gcd).checked_pow(days),
        ) {
            (Some(spot_ticks), Some(strike_ticks)) => spot_ticks as f64 / strike_ticks as f64,
            _ => (-log_growth).exp(),
        }
    }
}

fn normal_cdf(value: f64) -> f64 {
    0.5 * libm::erfc(-value * std::f64::consts::FRAC_1_SQRT_2)
}

fn log_normal_cdf(value: f64) -> f64 {
    if value >= -10.0 {
        return normal_cdf(value).ln();
    }
    // Mills ratio expansion prevents underflow before applying the discount.
    let square = value * value;
    let inv = 1.0 / square;
    let ratio = 1.0 + inv * (-1.0 + inv * (3.0 + inv * (-15.0 + inv * (105.0 - 945.0 * inv))));
    -0.5 * square - (-value).ln() - 0.5 * std::f64::consts::TAU.ln() + ratio.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_call_uses_discounted_intrinsic_value() {
        let pricing =
            CallPricing::new(FundingRate::new(0.0).unwrap(), TradingDays::new(252)).unwrap();
        assert_eq!(pricing.terms(0.8, TradingDays::new(0), 0.4), (0.0, 0.0));
        assert_eq!(pricing.terms(1.0, TradingDays::new(0), 0.4), (0.5, 0.0));
        assert_eq!(pricing.terms(1.25, TradingDays::new(252), 0.0), (1.0, 0.25));
    }

    #[test]
    fn extreme_discount_retains_the_nonzero_tail_term() {
        let pricing =
            CallPricing::new(FundingRate::new(-0.5).unwrap(), TradingDays::new(1)).unwrap();
        let volatility = (2.0 * std::f64::consts::LN_2).sqrt();
        let (delta, ratio) = pricing.terms(1.0, TradingDays::new(1100), volatility);
        // 1/2 - 2^1100 * Phi(-sqrt(2200 * ln(2))), evaluated at 60-digit precision.
        assert!((delta - 0.5).abs() < 1e-12);
        assert!((ratio - 0.489_790_566_073_970_7).abs() < 1e-12);
        // At zero volatility the same extreme discount leaves the call worthless.
        assert_eq!(pricing.terms(1.0, TradingDays::new(1100), 0.0), (0.0, 0.0));
    }
}
