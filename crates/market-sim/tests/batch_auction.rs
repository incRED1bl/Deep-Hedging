use market_sim::domain::market::auction::{AuctionError, clear_auction};
use market_sim::domain::market::{Fill, Order, Side};
use market_sim::domain::units::{AgentId, Lots, MarketStep, PriceTicks};

fn price(ticks: u64) -> PriceTicks {
    PriceTicks::new(ticks).unwrap()
}

fn order(agent: u32, side: Side, lots: u64, limit: u64) -> Order {
    Order::new(
        AgentId::new(agent),
        side,
        Lots::new(lots).unwrap(),
        price(limit),
    )
}

fn fill(buyer: u32, seller: u32, lots: u64, ticks: u64) -> Fill {
    Fill::new(
        AgentId::new(buyer),
        AgentId::new(seller),
        Lots::new(lots).unwrap(),
        price(ticks),
    )
    .unwrap()
}

#[test]
fn one_cross_executes_at_the_prior_close_inside_the_gap() {
    let orders = [order(1, Side::Buy, 3, 102), order(2, Side::Sell, 1, 99)];
    let cleared = clear_auction(MarketStep::new(1), price(100), &orders).unwrap();

    assert_eq!(cleared.close, price(100));
    assert_eq!(cleared.traded_lots, 1);
    assert_eq!(cleared.fills, [fill(1, 2, 1, 100)]);
}

#[test]
fn volume_has_priority_over_proximity_to_the_prior_close() {
    let orders = [
        order(1, Side::Buy, 4, 105),
        order(2, Side::Buy, 2, 101),
        order(3, Side::Sell, 1, 99),
        order(4, Side::Sell, 3, 104),
    ];
    let cleared = clear_auction(MarketStep::new(1), price(100), &orders).unwrap();

    assert_eq!(cleared.close, price(104));
    assert_eq!(cleared.traded_lots, 4);
    assert_eq!(cleared.fills, [fill(1, 3, 1, 104), fill(1, 4, 3, 104)]);
}

#[test]
fn imbalance_has_priority_over_proximity_to_the_prior_close() {
    let orders = [
        order(1, Side::Buy, 4, 105),
        order(2, Side::Buy, 3, 100),
        order(3, Side::Sell, 4, 97),
    ];
    let cleared = clear_auction(MarketStep::new(1), price(99), &orders).unwrap();

    assert_eq!(cleared.close, price(101));
    assert_eq!(cleared.fills, [fill(1, 3, 4, 101)]);
}

#[test]
fn higher_buy_limit_has_priority_over_a_buy_at_the_clearing_price() {
    let orders = [
        order(1, Side::Buy, 2, 105),
        order(2, Side::Buy, 1, 105),
        order(3, Side::Buy, 6, 100),
        order(4, Side::Sell, 3, 100),
        order(5, Side::Sell, 20, 101),
    ];
    let cleared = clear_auction(MarketStep::new(2), price(100), &orders).unwrap();

    assert_eq!(cleared.close, price(100));
    assert_eq!(cleared.fills, [fill(1, 4, 2, 100), fill(2, 4, 1, 100)]);
}

#[test]
fn allocation_is_permutation_invariant_and_rotates_tied_orders() {
    let mut orders = [
        order(1, Side::Buy, 2, 105),
        order(2, Side::Buy, 2, 105),
        order(3, Side::Buy, 6, 103),
        order(4, Side::Sell, 1, 98),
        order(5, Side::Sell, 2, 99),
    ];
    let first = clear_auction(MarketStep::new(2), price(100), &orders).unwrap();
    let next = clear_auction(MarketStep::new(3), price(100), &orders).unwrap();
    orders.reverse();

    assert_eq!(
        first,
        clear_auction(MarketStep::new(2), price(100), &orders).unwrap()
    );
    assert_eq!(first.close, price(104));
    assert_eq!(first.traded_lots, 3);
    assert_eq!(
        first.fills,
        [fill(1, 4, 1, 104), fill(1, 5, 1, 104), fill(2, 5, 1, 104)]
    );
    assert_eq!(
        next.fills,
        [fill(2, 4, 1, 104), fill(2, 5, 1, 104), fill(1, 5, 1, 104)]
    );
}

#[test]
fn ordered_books_match_shuffled_price_priority_on_dense_and_sparse_ticks() {
    for spacing in [1, u64::MAX / 16] {
        let orders: Vec<_> = (0..160)
            .map(|id| {
                let (side, level) = if id % 2 == 0 {
                    (Side::Buy, 8 + id % 5)
                } else {
                    (Side::Sell, 4 + id % 7)
                };
                order(
                    id,
                    side,
                    u64::from(1 + id % 13),
                    1 + u64::from(level) * spacing,
                )
            })
            .collect();
        let reversed: Vec<_> = orders.iter().rev().copied().collect();
        let prior = price(1 + 8 * spacing);
        for step in [0, 1, 47] {
            let step = MarketStep::new(step);
            let expected = clear_auction(step, prior, &reversed).unwrap();
            assert!(!expected.fills.is_empty());
            assert_eq!(clear_auction(step, prior, &orders).unwrap(), expected);
        }
    }
}

#[test]
fn tied_sellers_rotate_across_market_steps() {
    let orders = [
        order(1, Side::Buy, 1, 102),
        order(2, Side::Sell, 1, 99),
        order(3, Side::Sell, 1, 99),
    ];
    let first = clear_auction(MarketStep::new(2), price(100), &orders).unwrap();
    let next = clear_auction(MarketStep::new(3), price(100), &orders).unwrap();

    assert_eq!(first.fills, [fill(1, 2, 1, 100)]);
    assert_eq!(next.fills, [fill(1, 3, 1, 100)]);
}

#[test]
fn unfilled_books_keep_the_prior_close() {
    let bid = order(1, Side::Buy, 1, 98);
    let ask = order(2, Side::Sell, 1, 102);
    for orders in [&[][..], &[bid][..], &[ask][..], &[bid, ask][..]] {
        let cleared = clear_auction(MarketStep::new(1), price(100), orders).unwrap();

        assert_eq!(cleared.close, price(100));
        assert_eq!(cleared.traded_lots, 0);
        assert!(cleared.fills.is_empty());
    }
}

#[test]
fn supports_the_entire_positive_tick_and_lot_range() {
    let buy = order(1, Side::Buy, u64::MAX, u64::MAX);
    let sell = order(2, Side::Sell, u64::MAX, 1);
    let prior = u64::MAX - 1;
    let result = clear_auction(MarketStep::new(1), price(prior), &[buy, sell]).unwrap();

    assert_eq!(result.close, price(prior));
    assert_eq!(result.fills, [fill(1, 2, u64::MAX, prior)]);
}

#[test]
fn fully_crossed_books_match_the_ranking_at_every_tick() {
    use std::cmp::Reverse;

    for first_tick in [1, u64::MAX - 4] {
        let last_tick = first_tick + 4;
        let orders_for = |id, side| {
            [first_tick, first_tick + 2, last_tick]
                .into_iter()
                .flat_map(move |tick| [1, 2].map(|lots| order(id, side, lots, tick)))
        };
        let pairs = |first_id, side| {
            orders_for(first_id, side)
                .flat_map(|first| orders_for(first_id + 1, side).map(move |second| [first, second]))
                .collect::<Vec<_>>()
        };
        let sells = pairs(2, Side::Sell);
        for buys in pairs(0, Side::Buy) {
            for asks in &sells {
                if buys[0].limit().min(buys[1].limit()) < asks[0].limit().max(asks[1].limit()) {
                    continue;
                }
                let orders = [buys[0], buys[1], asks[0], asks[1]];
                for prior in first_tick..=last_tick {
                    let ranked = (first_tick..=last_tick).map(|tick| {
                        let demand: u64 = buys
                            .iter()
                            .filter(|bid| bid.limit().get() >= tick)
                            .map(|bid| bid.lots().get())
                            .sum();
                        let supply: u64 = asks
                            .iter()
                            .filter(|ask| ask.limit().get() <= tick)
                            .map(|ask| ask.lots().get())
                            .sum();
                        (
                            demand.min(supply),
                            Reverse(demand.abs_diff(supply)),
                            Reverse(prior.abs_diff(tick)),
                            Reverse(tick),
                        )
                    });
                    let (volume, _, _, Reverse(close)) = ranked.max().unwrap();
                    let actual = clear_auction(MarketStep::new(1), price(prior), &orders).unwrap();
                    assert_eq!((actual.traded_lots, actual.close.get()), (volume, close));
                }
            }
        }
    }
}

#[test]
fn rejects_duplicate_agent_ids_and_side_quantity_overflow() {
    let bid = order(1, Side::Buy, 1, 100);
    let ask = order(1, Side::Sell, 1, 100);

    assert_eq!(
        clear_auction(MarketStep::new(1), price(100), &[bid, ask]),
        Err(AuctionError::DuplicateAgent(AgentId::new(1)))
    );
    let full_bid = order(9, Side::Buy, u64::MAX, 102);
    let extra_bid = order(2, Side::Buy, 1, 100);
    let duplicate = order(9, Side::Buy, 1, 98);
    assert_eq!(
        clear_auction(
            MarketStep::new(1),
            price(100),
            &[full_bid, extra_bid, duplicate]
        ),
        Err(AuctionError::QuantityOverflow)
    );
    assert_eq!(
        clear_auction(
            MarketStep::new(1),
            price(100),
            &[full_bid, duplicate, extra_bid]
        ),
        Err(AuctionError::DuplicateAgent(AgentId::new(9)))
    );
    for side in [Side::Buy, Side::Sell] {
        let orders = [order(1, side, u64::MAX, 100), order(2, side, 1, 100)];
        assert_eq!(
            clear_auction(MarketStep::new(1), price(100), &orders),
            Err(AuctionError::QuantityOverflow)
        );
    }
}
