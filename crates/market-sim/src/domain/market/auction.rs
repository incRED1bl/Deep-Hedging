use std::cmp::Reverse;
use std::collections::HashSet;

use super::{Fill, Order, Side};
use crate::domain::units::{AgentId, Lots, MarketStep, PriceTicks};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuctionError {
    DuplicateAgent(AgentId),
    QuantityOverflow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuctionResult {
    pub close: PriceTicks,
    pub fills: Vec<Fill>,
    pub traded_lots: u64,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct PriceRank {
    volume: u64,
    imbalance: Reverse<u64>,
    distance_from_prior: Reverse<u64>,
    price: Reverse<u64>,
}

/// Clears one net limit order per agent at a uniform price. With zero
/// executable volume, the previous close carries forward.
pub fn clear_auction(
    step: MarketStep,
    prior_close: PriceTicks,
    orders: &[Order],
) -> Result<AuctionResult, AuctionError> {
    // The market emits orders in AgentId order. Other callers can submit any permutation.
    let sorted_ids = orders
        .windows(2)
        .all(|pair| pair[0].agent() < pair[1].agent());
    let mut participants = (!sorted_ids).then(|| HashSet::with_capacity(orders.len()));
    let mut buys = Vec::new();
    let mut sells = Vec::new();
    let mut total_demand = 0_u64;
    let mut total_supply = 0_u64;
    for order in orders {
        if let Some(ids) = &mut participants
            && !ids.insert(order.agent())
        {
            return Err(AuctionError::DuplicateAgent(order.agent()));
        }
        let lots = order.lots().get();
        match order.side() {
            Side::Buy => {
                total_demand = total_demand
                    .checked_add(lots)
                    .ok_or(AuctionError::QuantityOverflow)?;
                buys.push(order);
            }
            Side::Sell => {
                total_supply = total_supply
                    .checked_add(lots)
                    .ok_or(AuctionError::QuantityOverflow)?;
                sells.push(order);
            }
        }
    }

    if buys.is_empty() || sells.is_empty() {
        return Ok(AuctionResult {
            close: prior_close,
            fills: Vec::new(),
            traded_lots: 0,
        });
    }
    buys.sort_unstable_by_key(|order| (Reverse(order.limit()), order.agent()));
    sells.sort_unstable_by_key(|order| (order.limit(), order.agent()));

    let prior = prior_close.get();
    let mut best = price_rank(prior, 0, 0, prior);
    let mut demand = total_demand;
    let mut supply = 0;
    let mut bids = buys.iter().rev().peekable();
    let mut asks = sells.iter().peekable();
    let mut previous_price = 0;
    // Merge the two price-priority queues in ascending tick order for price discovery.
    while let Some(price) = match (bids.peek(), asks.peek()) {
        (Some(bid), Some(ask)) => Some(bid.limit().min(ask.limit())),
        (Some(bid), None) => Some(bid.limit()),
        (None, Some(ask)) => Some(ask.limit()),
        (None, None) => None,
    } {
        let price = price.get();
        if previous_price != 0 && price - previous_price > 1 {
            let gap_price = prior.clamp(previous_price + 1, price - 1);
            best = best.max(price_rank(gap_price, demand, supply, prior));
        }
        while let Some(ask) = asks.next_if(|ask| ask.limit().get() == price) {
            supply += ask.lots().get();
        }
        best = best.max(price_rank(price, demand, supply, prior));
        while let Some(bid) = bids.next_if(|bid| bid.limit().get() == price) {
            demand -= bid.lots().get();
        }
        previous_price = price;
    }

    let close = PriceTicks::new(best.price.0).expect("candidate price is positive");
    let fills = allocate(step, close, best.volume, &mut buys, &mut sells);
    Ok(AuctionResult {
        close,
        fills,
        traded_lots: best.volume,
    })
}

fn price_rank(price: u64, demand: u64, supply: u64, prior: u64) -> PriceRank {
    PriceRank {
        volume: demand.min(supply),
        imbalance: Reverse(demand.abs_diff(supply)),
        distance_from_prior: Reverse(price.abs_diff(prior)),
        price: Reverse(price),
    }
}

fn allocate(
    step: MarketStep,
    close: PriceTicks,
    mut unfilled: u64,
    buys: &mut [&Order],
    sells: &mut [&Order],
) -> Vec<Fill> {
    let mut fills = Vec::new();
    if unfilled == 0 {
        return fills;
    }

    rotate_at_each_price(buys, step);
    rotate_at_each_price(sells, step);

    let mut buyer = 0;
    let mut seller = 0;
    let mut buy_lots = buys[buyer].lots().get();
    let mut sell_lots = sells[seller].lots().get();
    loop {
        let quantity = buy_lots.min(sell_lots).min(unfilled);
        let lots = Lots::new(quantity).expect("each match has positive remaining lots");
        fills.push(
            Fill::new(buys[buyer].agent(), sells[seller].agent(), lots, close)
                .expect("orders have unique counterparties"),
        );
        unfilled -= quantity;
        if unfilled == 0 {
            return fills;
        }

        buy_lots -= quantity;
        if buy_lots == 0 {
            buyer += 1;
            buy_lots = buys[buyer].lots().get();
        }
        sell_lots -= quantity;
        if sell_lots == 0 {
            seller += 1;
            sell_lots = sells[seller].lots().get();
        }
    }
}

fn rotate_at_each_price(orders: &mut [&Order], step: MarketStep) {
    for level in orders.chunk_by_mut(|left, right| left.limit() == right.limit()) {
        let offset = step.get() as usize % level.len();
        level.rotate_left(offset);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equally_distant_prices_prefer_the_lower_tick() {
        assert!(price_rank(99, 4, 4, 100) > price_rank(101, 4, 4, 100));
    }
}
