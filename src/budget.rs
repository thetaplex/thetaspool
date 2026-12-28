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

/// The f32 values that a CPU batch pass makes for one token, from the model's
/// shapes: the widest layer's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Widths {
    /// The residual stream (every hyper-connection stream of it).
    pub residual: u64,
    /// Query, key and value together.
    pub qkv: u64,
    /// Experts a token takes, and each one's inner width.
    pub top_k: u64,
    pub expert_ff: u64,
    /// An expert's output.
    pub hidden: u64,
    /// The inner width of the feed-forward that every token takes, if any.
    pub shared_ff: u64,
    /// Rows kept from earlier layers until the pass ends.
    pub kept: u64,
}

impl Widths {
    /// Bytes of private memory for one token of a batch.
    ///
    /// The sum of every row a layer makes, as if all were alive at once:
    /// - 4 residual-wide rows: the stream, its normed form, a sublayer's output
    ///   and their sum;
    /// - 3 copies of query, key and value: the matrix output, the normed or
    ///   rotated copy, and the copy for the cache or the attention;
    /// - for each of the top-k experts, its gate and up products and its output;
    /// - gate and up of the shared feed-forward, and the kept rows.
    ///
    /// A quarter is added for what the allocator keeps after a row is freed:
    /// Linux private memory was 1.1 to 1.6 times the live heap.
    pub fn batch_token_bytes(&self) -> u64 {
        let floats = 4 * self.residual
            + 3 * self.qkv
            + self.top_k * (2 * self.expert_ff + self.hidden)
            + 2 * self.shared_ff
            + self.kept;
        floats * 4 * 5 / 4
    }
}

/// What a model's requests take besides the experts, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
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
        self.fixed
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
