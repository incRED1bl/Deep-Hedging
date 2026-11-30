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
    sort_by_priority(&mut buys, Side::Buy, sorted_ids);
    sort_by_priority(&mut sells, Side::Sell, sorted_ids);

    let lowest_bid = buys[buys.len() - 1].limit().get();
    let highest_ask = sells[sells.len() - 1].limit().get();
    let prior = prior_close.get();
    let (price, traded_lots) = if highest_ask <= lowest_bid {
        // All lots on the smaller side can trade. Excluding whole price levels
        // on the excess side reduces imbalance while preserving that volume.
        let (low, high) = match total_demand.cmp(&total_supply) {
            std::cmp::Ordering::Greater => {
                let (bid, excluded) = marginal_level(&buys, total_demand - total_supply);
                (excluded.map_or(highest_ask, |price| price + 1), bid)
            }
            std::cmp::Ordering::Less => {
                let (ask, excluded) = marginal_level(&sells, total_supply - total_demand);
                (ask, excluded.map_or(lowest_bid, |price| price - 1))
            }
            std::cmp::Ordering::Equal => (highest_ask, lowest_bid),
        };
        (prior.clamp(low, high), total_demand.min(total_supply))
    } else {
        let best = discover_price(prior, total_demand, &buys, &sells);
        (best.price.0, best.volume)
    };
    let close = PriceTicks::new(price).expect("candidate price is positive");
    let fills = allocate(step, close, traded_lots, &mut buys, &mut sells);
    Ok(AuctionResult {
        close,
        fills,
        traded_lots,
    })
}

// AI-assisted (OpenAI Codex). An exhaustive small-book test checks the full tick ranking.
// Return the worst level needed to fill the smaller side and the nearest fully excluded level.
fn marginal_level(orders: &[&Order], mut excess: u64) -> (u64, Option<u64>) {
    let mut marginal = orders[orders.len() - 1].limit().get();
    let mut excluded = None;
    for order in orders.iter().rev() {
        let price = order.limit().get();
        if price != marginal {
            excluded = Some(marginal);
            marginal = price;
        }
        if order.lots().get() > excess {
            break;
        }
        excess -= order.lots().get();
    }
    (marginal, excluded)
}

fn discover_price(prior: u64, total_demand: u64, buys: &[&Order], sells: &[&Order]) -> PriceRank {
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

    best
}

// AI-assisted (OpenAI Codex). The permutation test compares ordered fills with the comparison sort.
fn sort_by_priority(orders: &mut Vec<&Order>, side: Side, sorted_ids: bool) {
    let price_key = |order: &Order| match side {
        Side::Buy => u64::MAX - order.limit().get(),
        Side::Sell => order.limit().get(),
    };
    if sorted_ids && orders.len() >= 32 {
        let (first, last) = orders.iter().fold((u64::MAX, 0), |(low, high), order| {
            let price = price_key(order);
            (low.min(price), high.max(price))
        });
        let span = last - first;
        // Bound the cost of visiting empty ticks on sparse books.
        if span < orders.len().saturating_mul(2) as u64 {
            let mut offsets = vec![0; span as usize + 1];
            for order in orders.iter() {
                offsets[(price_key(order) - first) as usize] += 1;
            }
            let mut start = 0;
            for offset in &mut offsets {
                let count = *offset;
                *offset = start;
                start += count;
            }
            // Input is in AgentId order, so stable placement also orders tied prices.
            let mut sorted = vec![orders[0]; orders.len()];
            for &order in orders.iter() {
                let offset = &mut offsets[(price_key(order) - first) as usize];
                sorted[*offset] = order;
                *offset += 1;
            }
            *orders = sorted;
            return;
        }
    }
    orders.sort_unstable_by_key(|order| (price_key(order), order.agent()));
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
    // AI-assisted (OpenAI Codex). These prefixes keep every tied order at the clearing price.
    let eligible_buys = buys.partition_point(|order| order.limit() >= close);
    let eligible_sells = sells.partition_point(|order| order.limit() <= close);
    rotate_at_each_price(&mut buys[..eligible_buys], step);
    rotate_at_each_price(&mut sells[..eligible_sells], step);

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
