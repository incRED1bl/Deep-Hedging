use super::ports::{ShockAddress, ShockKind, ShockSource};
use super::scenario::Scenario;
use crate::domain::agents::{AgentDecision, AgentPopulation};
use crate::domain::hedging::TargetPosition;
use crate::domain::market::auction::{AuctionError, AuctionResult, clear_auction};
use crate::domain::market::{Fill, Order, OrderLimits, Side};
use crate::domain::units::{
    AgentId, AnnualizedVolatility, DomainError, GrossReturn, MarketStep, NetLots, PriceTicks,
};

const VARIANCE_DECAY: f64 = 0.94;
const FULL_ORDER_SIGNAL: f64 = 0.03;
const MAX_BACKGROUND_LIMIT_MOVE: f64 = 0.05;
const HEDGE_LIMIT_MOVE: f64 = 0.02;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarketDayError {
    Domain(DomainError),
    Auction(AuctionError),
    PositionCount {
        expected: usize,
        actual: usize,
    },
    ClosingPositionMismatch {
        agent: AgentId,
        expected: NetLots,
        actual: NetLots,
    },
    HedgeTargetCount {
        expected: usize,
        actual: usize,
    },
}

impl From<DomainError> for MarketDayError {
    fn from(error: DomainError) -> Self {
        Self::Domain(error)
    }
}

impl From<AuctionError> for MarketDayError {
    fn from(error: AuctionError) -> Self {
        Self::Auction(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarketState {
    pub step: MarketStep,
    pub close: PriceTicks,
    pub gross_return: GrossReturn,
    pub annualized_volatility: AnnualizedVolatility,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PositionAggregate {
    pub net_lots: i128,
    pub gross_lots: u128,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CohortPositions {
    pub fundamentalists: PositionAggregate,
    pub trend_traders: PositionAggregate,
    pub noise_traders: PositionAggregate,
    pub hedgers: PositionAggregate,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarketRecord {
    pub state: MarketState,
    pub fills: Vec<Fill>,
    pub traded_lots: u64,
    pub positions: CohortPositions,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarketDay {
    scenario: Scenario,
    state: MarketState,
    log_fundamental: f64,
    population: AgentPopulation,
}

impl MarketDay {
    pub fn new(scenario: &Scenario) -> Result<Self, MarketDayError> {
        scenario.validate()?;
        let counts = scenario.population;
        Ok(Self {
            scenario: *scenario,
            state: MarketState {
                step: MarketStep::new(0),
                close: scenario.initial_close,
                gross_return: GrossReturn::new(1.0).expect("unit gross return is valid"),
                annualized_volatility: scenario.initial_volatility,
            },
            log_fundamental: (scenario.initial_close.get() as f64).ln(),
            population: AgentPopulation::new(
                counts.fundamentalists,
                counts.trend_traders,
                counts.noise_traders,
                counts.hedgers,
            ),
        })
    }

    pub const fn state(&self) -> MarketState {
        self.state
    }

    pub const fn population(&self) -> &AgentPopulation {
        &self.population
    }

    /// Uses the last committed close and positions to prepare the next auction.
    /// Holdings are in ascending AgentId order. Targets are in hedger order.
    pub fn prepare(
        &self,
        shocks: &(impl ShockSource + ?Sized),
        opening_positions: &[NetLots],
        hedge_targets: &[TargetPosition],
    ) -> Result<PreparedDay, MarketDayError> {
        self.prepare_with_hedge_orders(shocks, opening_positions, hedge_targets, false)
    }

    // AI assistance: OpenAI Codex (order diagnostics and fill reconciliation).
    pub(crate) fn prepare_with_hedge_orders(
        &self,
        shocks: &(impl ShockSource + ?Sized),
        opening_positions: &[NetLots],
        hedge_targets: &[TargetPosition],
        record_hedge_orders: bool,
    ) -> Result<PreparedDay, MarketDayError> {
        self.check_position_count(opening_positions)?;
        let hedger_count = self.population.hedgers().len();
        if hedge_targets.len() != hedger_count {
            return Err(MarketDayError::HedgeTargetCount {
                expected: hedger_count,
                actual: hedge_targets.len(),
            });
        }

        let MarketState {
            step,
            close,
            gross_return,
            annualized_volatility,
        } = self.state;
        let next_step = MarketStep::new(step.get().checked_add(1).ok_or(DomainError::Overflow)?);
        let mut next = self.clone();
        let anchor = (self.scenario.initial_close.get() as f64).ln();
        let public_shock = self.shock(shocks, None, ShockKind::Fundamental);
        next.log_fundamental += 0.01 * (anchor - self.log_fundamental)
            + self.scenario.shock_scales.public_fundamental * public_shock;
        check_signal_range(next.log_fundamental)?;
        let fundamental_gap = next.log_fundamental - (close.get() as f64).ln();
        let last_log_return = gross_return.get().ln();

        let mut targets = hedge_targets.iter().copied();
        let mut orders = Vec::with_capacity(self.population.len());
        let mut hedge_orders = Vec::new();
        for (agent, &held) in next
            .population
            .agents_mut()
            .iter_mut()
            .zip(opening_positions)
        {
            let id = agent.id();
            let decision = agent.decide(
                fundamental_gap,
                last_log_return,
                &self.scenario.shock_scales,
                || self.shock(shocks, Some(id), ShockKind::AgentSignal),
                || targets.next().expect("one target per hedger"),
            );
            let diagnostics = record_hedge_orders.then_some(&mut hedge_orders);
            if let Some(order) = self.order(id, held, decision, diagnostics)? {
                orders.push(order);
            }
        }
        let auction = clear_auction(next_step, close, &orders)?;

        let ratio = auction.close.get() as f64 / close.get() as f64;
        let gross_return = GrossReturn::new(ratio).expect("ratio of positive ticks is positive");
        let annualized_return =
            ratio.ln() * f64::from(self.scenario.trading_days_per_year.get()).sqrt();
        let volatility = (VARIANCE_DECAY.sqrt() * annualized_volatility.get())
            .hypot((1.0 - VARIANCE_DECAY).sqrt() * annualized_return);
        next.state = MarketState {
            step: next_step,
            close: auction.close,
            gross_return,
            annualized_volatility: AnnualizedVolatility::new(volatility)
                .expect("weighted norm of annualized values is finite"),
        };
        let expected_closing_positions =
            positions_after_execution(opening_positions, &auction.fills);
        Ok(PreparedDay {
            next,
            auction,
            expected_closing_positions,
            hedge_orders,
        })
    }

    #[inline]
    fn order(
        &self,
        id: AgentId,
        held: NetLots,
        decision: AgentDecision,
        diagnostics: Option<&mut Vec<HedgeOrderRecord>>,
    ) -> Result<Option<Order>, DomainError> {
        let limits = self.scenario.limits;
        let close = self.state.close;
        match decision {
            AgentDecision::Background(signal) => {
                check_signal_range(signal)?;
                let fraction = (signal / FULL_ORDER_SIGNAL).clamp(-1.0, 1.0);
                let limit = relative_limit(
                    close,
                    signal.clamp(-MAX_BACKGROUND_LIMIT_MOVE, MAX_BACKGROUND_LIMIT_MOVE),
                );
                limits.background_order(id, held, fraction, limit)
            }
            AgentDecision::Hedge(target) => {
                let requested =
                    OrderLimits::requested_hedge_lots(self.scenario.instrument, held, target);
                let order = limits.limit_order(id, held, requested, close)?;
                if let Some(diagnostics) = diagnostics {
                    let submitted = order.map_or(0, |order| {
                        let lots = i128::from(order.lots().get());
                        match order.side() {
                            Side::Buy => lots,
                            Side::Sell => -lots,
                        }
                    });
                    diagnostics.push(HedgeOrderRecord {
                        agent: id,
                        opening_lots: held,
                        closing_lots: held,
                        requested_lots: requested,
                        submitted_lots: submitted,
                    });
                }
                Ok(order.map(|order| {
                    let log_move = match order.side() {
                        Side::Buy => HEDGE_LIMIT_MOVE,
                        Side::Sell => -HEDGE_LIMIT_MOVE,
                    };
                    Order::new(
                        id,
                        order.side(),
                        order.lots(),
                        relative_limit(close, log_move),
                    )
                }))
            }
        }
    }

    fn check_position_count(&self, positions: &[NetLots]) -> Result<(), MarketDayError> {
        let expected = self.population.len();
        if positions.len() != expected {
            return Err(MarketDayError::PositionCount {
                expected,
                actual: positions.len(),
            });
        }
        Ok(())
    }

    fn shock(
        &self,
        shocks: &(impl ShockSource + ?Sized),
        agent: Option<AgentId>,
        kind: ShockKind,
    ) -> f64 {
        let draw = shocks.draw(ShockAddress {
            market_seed: self.scenario.seed,
            step: self.state.step,
            agent,
            kind,
            draw_index: 0,
        });
        // The highest 53 bits give exact uniform steps on [-1, 1).
        (draw >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HedgeOrderRecord {
    pub agent: AgentId,
    pub opening_lots: NetLots,
    pub closing_lots: NetLots,
    pub requested_lots: i128,
    pub submitted_lots: i128,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedDay {
    next: MarketDay,
    auction: AuctionResult,
    expected_closing_positions: Vec<NetLots>,
    pub(crate) hedge_orders: Vec<HedgeOrderRecord>,
}

impl PreparedDay {
    pub const fn state(&self) -> MarketState {
        self.next.state()
    }

    pub fn fills(&self) -> &[Fill] {
        &self.auction.fills
    }

    /// Completes the day after reconciling closing positions in AgentId order.
    pub fn finish(
        self,
        closing_positions: &[NetLots],
    ) -> Result<(MarketDay, MarketRecord), MarketDayError> {
        self.next.check_position_count(closing_positions)?;
        if let Some(index) = closing_positions
            .iter()
            .zip(&self.expected_closing_positions)
            .position(|(actual, expected)| actual != expected)
        {
            return Err(MarketDayError::ClosingPositionMismatch {
                agent: AgentId::new(index as u32),
                expected: self.expected_closing_positions[index],
                actual: closing_positions[index],
            });
        }
        let cohorts = self.next.scenario.population;
        let (fundamentalists, rest) = closing_positions.split_at(cohorts.fundamentalists as usize);
        let (trend_traders, rest) = rest.split_at(cohorts.trend_traders as usize);
        let (noise_traders, hedgers) = rest.split_at(cohorts.noise_traders as usize);
        let positions = CohortPositions {
            fundamentalists: aggregate(fundamentalists),
            trend_traders: aggregate(trend_traders),
            noise_traders: aggregate(noise_traders),
            hedgers: aggregate(hedgers),
        };
        let record = MarketRecord {
            state: self.next.state,
            fills: self.auction.fills,
            traded_lots: self.auction.traded_lots,
            positions,
        };
        Ok((self.next, record))
    }
}

fn check_signal_range(value: f64) -> Result<(), DomainError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(DomainError::Overflow)
    }
}

fn aggregate(positions: &[NetLots]) -> PositionAggregate {
    let mut aggregate = PositionAggregate::default();
    for &position in positions {
        aggregate.net_lots += i128::from(position.get());
        aggregate.gross_lots += u128::from(position.get().unsigned_abs());
    }
    aggregate
}

fn positions_after_execution(opening_positions: &[NetLots], fills: &[Fill]) -> Vec<NetLots> {
    let mut positions = opening_positions.to_vec();
    for fill in fills {
        let quantity = i128::from(fill.lots().get());
        for (agent, change) in [(fill.buyer(), quantity), (fill.seller(), -quantity)] {
            let position = &mut positions[agent.get() as usize];
            let updated = i128::from(position.get()) + change;
            // One order per agent means each successive fill moves toward its risk-limited target.
            *position = NetLots::new(i64::try_from(updated).expect("fills honor position limits"));
        }
    }
    positions
}

fn relative_limit(close: PriceTicks, log_move: f64) -> PriceTicks {
    let price = (close.get() as f64 * log_move.exp()).round();
    PriceTicks::new((price as u64).max(1)).expect("rounded limit has a one-tick floor")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::config::parse_scenario;
    use crate::infrastructure::shocks::SeededShocks;

    #[test]
    fn no_orders_are_prepared_past_the_last_representable_step() {
        let scenario =
            parse_scenario(include_str!("../../tests/fixtures/simulation-config.json")).unwrap();
        let mut market = MarketDay::new(&scenario).unwrap();
        market.state.step = MarketStep::new(u32::MAX);
        let opening = vec![NetLots::new(0); market.population.len()];
        let flat = TargetPosition {
            target_shares: scenario.instrument.shares(NetLots::new(0)),
        };
        let targets = vec![flat; market.population.hedgers().len()];
        assert_eq!(
            market.prepare_with_hedge_orders(&SeededShocks, &opening, &targets, true),
            Err(MarketDayError::Domain(DomainError::Overflow)),
        );
    }
}
