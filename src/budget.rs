//! How much of the expert cache's budget stays for experts: what a request
//! needs besides them is set aside, and where the OS says how much memory is
//! left, the cache gives way when it runs short. Only a default budget moves.

pub const MB: u64 = 1 << 20;

/// What a request takes beyond what the default budget already leaves free;
/// short prompts need less and keep their budget.
pub const ALLOWANCE: u64 = 200 * MB;
/// The budget never shrinks below this (or below its start, if that is less).
pub const FLOOR: u64 = 1_000_000_000;
/// Free memory below this shrinks the cache.
pub const LOW: u64 = 1024 * MB;
/// What shrinking aims to leave free.
pub const TARGET: u64 = 1280 * MB;
/// Free memory above this, [`CALM`] looks in a row, grows the cache again.
pub const HIGH: u64 = 2048 * MB;
/// The cache shrinks in whole steps and grows one at a time.
pub const STEP: u64 = 256 * MB;
pub const CALM: u32 = 20;

/// What a model's requests take besides the experts, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Allocated once, after the budget is set, whatever the sequences: the
    /// tokenizer.
    pub once: u64,
    /// State that any sequence holds, whatever its length.
    pub fixed: u64,
    /// State per position: attention keys, values and indexer keys.
    pub per_position: u64,
    /// Activations per token of a batch.
    pub per_batch_token: u64,
}

impl Shape {
    /// For a sequence of `positions`, run in batches of up to `batch` tokens.
    pub fn need(&self, positions: usize, batch: usize) -> u64 {
        self.once
            + self.fixed
            + positions as u64 * self.per_position
            + batch.min(positions) as u64 * self.per_batch_token
    }
}

/// The budget out of `base` with `need` bytes of requests to come and the cap
/// of [`Pressure`], never under `floor` (or `base`, if that is less).
pub fn limit(base: u64, need: u64, cap: u64, floor: u64) -> u64 {
    base.saturating_sub(need.saturating_sub(ALLOWANCE))
        .min(cap)
        .max(base.min(floor))
}

/// The cap that free memory puts on the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pressure {
    /// `u64::MAX` when there is none.
    pub cap: u64,
    calm: u32,
}

impl Default for Pressure {
    fn default() -> Self {
        Self {
            cap: u64::MAX,
            calm: 0,
        }
    }
}

impl Pressure {
    /// Take in one look at memory: `available` bytes free, the cache holding
    /// `used` of the `limit` it has now, `uncapped` without this cap.
    pub fn observe(&mut self, available: u64, used: u64, limit: u64, uncapped: u64) {
        if available < LOW {
            // From what is held: a budget not yet filled frees nothing by
            // shrinking a little. A second look before the memory is back
            // gives the same cap, not a smaller one.
            let short = (TARGET - available).div_ceil(STEP) * STEP;
            self.cap = self.cap.min(used.saturating_sub(short));
            self.calm = 0;
        } else if available > HIGH && self.cap != u64::MAX {
            self.calm += 1;
            if self.calm == CALM {
                self.calm = 0;
                // From the limit, which the floor may hold above the cap.
                self.cap = self.cap.max(limit).saturating_add(STEP);
                if self.cap >= uncapped {
                    self.cap = u64::MAX;
                }
            }
        } else {
            self.calm = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    #[test]
    fn short_requests_keep_the_budget_and_long_ones_give_up_the_excess() {
        let s = Shape {
            once: 0,
            fixed: 0,
            per_position: 100_000,
            per_batch_token: 200_000,
        };
        assert_eq!(limit(7 * G, s.need(100, 4096), u64::MAX, FLOOR), 7 * G);
        let need = s.need(8000, 4096);
        assert_eq!(need, 8000 * 100_000 + 4096 * 200_000);
        assert_eq!(
            limit(7 * G, need, u64::MAX, FLOOR),
            7 * G - (need - ALLOWANCE)
        );
        assert_eq!(limit(7 * G, 0, 3 * G, FLOOR), 3 * G);
        // The floor, and a budget below it.
        assert_eq!(limit(2 * G, 5 * G, u64::MAX, FLOOR), FLOOR);
        assert_eq!(limit(FLOOR / 2, 5 * G, 0, FLOOR), FLOOR / 2);
    }

    /// With `avail` bytes free and a trunk already locked (so not counted),
    /// the experts that stay in RAM and all the bytes then held.
    fn held(avail: u64, experts: u64, need: u64) -> (u64, u64) {
        let base = avail - G / 2;
        let cache = limit(base, need, u64::MAX, FLOOR).min(experts);
        (cache, cache + need)
    }

    #[test]
    fn a_model_near_the_ram_size_gives_up_experts_and_a_small_one_does_not() {
        // A large vocabulary, 1,400 prompt tokens and 500 more of reply.
        let s = Shape {
            once: 262_144 * 1350,
            fixed: 0,
            per_position: 450_000,
            per_batch_token: 160 * 2816,
        };
        let need = s.need(1900, 1400);
        let avail = 14 * G;
        // Experts 1.1 GB less than the free memory: they fit at the start, but
        // not with the request, which takes about 1.8 GB.
        let (cache, all) = held(avail, avail - G, need);
        assert!(cache < avail - G, "{cache}");
        assert!(all <= avail - G / 2 + ALLOWANCE, "{all}");
        // Much smaller: every expert stays.
        assert_eq!(held(avail, 8 * G, need).0, 8 * G);
        // Much larger: the cache is what the request leaves.
        let (cache, all) = held(avail, 40 * G, need);
        assert_eq!(cache, avail - G / 2 - (need - ALLOWANCE));
        assert!(all <= avail - G / 2 + ALLOWANCE, "{all}");
    }

    #[test]
    fn the_cache_shrinks_when_short_and_grows_only_after_a_calm_spell() {
        let base = 8 * G;
        let mut p = Pressure::default();
        let look = |p: &mut Pressure, free, used| {
            let now = limit(base, 0, p.cap, FLOOR);
            p.observe(free, used, now, base);
            limit(base, 0, p.cap, FLOOR)
        };
        assert_eq!(look(&mut p, 3 * G, 8 * G), base);
        let shrunk = look(&mut p, 512 * MB, 8 * G);
        assert_eq!(shrunk, 8 * G - 768 * MB);
        // The same shortage seen again before the cache has given way.
        assert_eq!(look(&mut p, 512 * MB, 8 * G), shrunk);
        // Between the marks: nothing moves, and the calm count restarts.
        for i in 0..3 * CALM {
            let free = if i % (CALM - 1) == 0 { LOW + MB } else { 3 * G };
            assert_eq!(look(&mut p, free, shrunk), shrunk);
        }
        assert_eq!(look(&mut p, LOW + MB, shrunk), shrunk);
        for _ in 1..CALM {
            assert_eq!(look(&mut p, 3 * G, shrunk), shrunk);
        }
        assert_eq!(look(&mut p, 3 * G, shrunk), shrunk + STEP);
        for _ in 0..4 * CALM {
            look(&mut p, 3 * G, shrunk);
        }
        assert_eq!(p.cap, u64::MAX);
        // Never below the floor, and back up from it.
        for _ in 0..50 {
            let used = limit(base, 0, p.cap, FLOOR);
            assert!(look(&mut p, 0, used) >= FLOOR);
        }
        assert_eq!(limit(base, 0, p.cap, FLOOR), FLOOR);
        for _ in 0..CALM {
            look(&mut p, 3 * G, FLOOR);
        }
        assert_eq!(limit(base, 0, p.cap, FLOOR), FLOOR + STEP);
    }
}
