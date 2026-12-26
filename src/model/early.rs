//! Expert reads ahead of the router, in one-token CPU passes and all Metal
//! passes of the Qwen path (a prompt's: `guess_prompt`).
//!
//! A layer's experts are read once its router has run, and the layer waits for
//! them. A guess lets the read start earlier: after the router of the layer
//! before, the next layer's router on that layer's router input, moved as far
//! as the previous token's input moved between the two layers. The cache holds
//! the guesses (`ExpertCache::read_ahead`) until the router's own request
//! (`ExpertCache::get_routed`) ends them. Nothing here changes a result: a
//! wrong guess costs compute and a read.
//!
//! When reads are heavy they need cores too (on an encrypted disk, decrypting
//! them), so a pass then computes on fewer threads: a decision of its own.

use super::{Model, route, timed};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Guess once a layer pass lacks more than this many experts on average. A
/// guess costs about 0.1 ms of compute on each layer, and it reads experts that
/// compete with the math: measured on Qwen4 (about 0.35 misses a layer), the
/// shorter wait was lost again to slower math.
const ON_ABOVE: f32 = 1.0;
/// Compute on fewer threads once it lacks more than this many: only then are
/// there enough reads to need the cores.
const THREADS_ON_ABOVE: f32 = 1.0;
/// Either stops again below this share of its threshold, so that an average
/// near it does not switch back and forth.
const OFF: f32 = 0.75;
/// The weight of one layer pass in that average: it spans about 32 of them.
const WEIGHT: f32 = 1.0 / 32.0;

/// A prompt pass guesses up to this many experts of a layer,
const GUESS_CAP: usize = 64;
/// from the router inputs of at most this many of its tokens, evenly spaced:
const GUESS_SAMPLE: usize = 256;
/// those that at least this many of them choose, or one in a pass of fewer
/// than `GUESS_FEW` tokens.
const GUESS_MIN_VOTES: usize = 2;
const GUESS_FEW: usize = 64;

/// Whether to guess, or to use fewer threads, from here on: `on` says whether
/// it does now.
fn switch(on: bool, average: f32, on_above: f32) -> bool {
    if on {
        average >= OFF * on_above
    } else {
        average > on_above
    }
}

/// Compute threads of a pass that reads ahead, out of `threads`.
fn reply_threads(threads: usize) -> usize {
    (threads * 2 / 3).max(2)
}

/// When to read ahead. The fields are public for tests and benchmarks.
pub struct Early {
    /// Whether to read ahead at all.
    pub on: bool,
    /// Compute threads when reads are heavy; none: two thirds of all.
    pub threads: Option<usize>,
    /// `ON_ABOVE` and `THREADS_ON_ABOVE`.
    pub on_above: f32,
    pub threads_on_above: f32,
    /// Experts a layer pass lacked, averaged over recent ones (`f32` bits).
    misses: AtomicU32,
    /// Whether this pass guesses.
    active: AtomicBool,
    /// Whether this pass computes on fewer threads.
    fewer: AtomicBool,
}

impl Default for Early {
    fn default() -> Self {
        Self {
            on: true,
            threads: None,
            on_above: ON_ABOVE,
            threads_on_above: THREADS_ON_ABOVE,
            misses: AtomicU32::new(0),
            active: AtomicBool::new(false),
            fewer: AtomicBool::new(false),
        }
    }
}

impl Early {
    /// A reply pass begins: decide whether it guesses, and return the
    /// threads it computes on (`usize::MAX`: all).
    pub(super) fn begin_pass(&self) -> usize {
        if !self.on {
            return usize::MAX;
        }
        let average = f32::from_bits(self.misses.load(Ordering::Relaxed));
        let step = |state: &AtomicBool, on_above| {
            let now = switch(state.load(Ordering::Relaxed), average, on_above);
            state.store(now, Ordering::Relaxed);
            now
        };
        step(&self.active, self.on_above);
        if !step(&self.fewer, self.threads_on_above) {
            return usize::MAX;
        }
        self.threads
            .unwrap_or_else(|| reply_threads(rayon::current_num_threads()))
    }

    pub(super) fn active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// A layer pass lacked `n` of its experts when its router asked.
    pub(super) fn note(&self, n: usize) {
        let avg = f32::from_bits(self.misses.load(Ordering::Relaxed));
        let avg = avg + (n as f32 - avg) * WEIGHT;
        self.misses.store(avg.to_bits(), Ordering::Relaxed);
    }
}

/// The router inputs of a sequence's last token, per layer, for the guess.
#[derive(Clone, Default)]
pub(super) struct Inputs {
    /// The position after the token they are from; none while a pass writes
    /// them, so a failed pass leaves nothing.
    next: Option<usize>,
    x: Vec<Vec<f32>>,
}

impl Inputs {
    /// A pass at `pos` over `layers` layers begins: the inputs to read and
    /// overwrite, empty unless they are from the token before `pos`.
    pub(super) fn begin(&mut self, pos: usize, layers: usize) -> &mut [Vec<f32>] {
        if self.next.take() != Some(pos) || self.x.len() != layers {
            self.x = vec![vec![]; layers];
        }
        &mut self.x
    }

    /// The pass wrote every layer; `pos` follows its last token.
    pub(super) fn end(&mut self, pos: usize) {
        self.next = Some(pos);
    }
}

/// The router input of the layer after `l`, guessed from this token's `x` at
/// `l` and the previous token's inputs `last`: none without them.
pub(super) fn drift(last: &[Vec<f32>], l: usize, x: &[f32]) -> Option<Vec<f32>> {
    let (from, to) = (last.get(l)?, last.get(l + 1)?);
    (from.len() == x.len() && to.len() == x.len()).then(|| {
        x.iter()
            .zip(to.iter().zip(from))
            .map(|(x, (to, from))| x + (to - from))
            .collect()
    })
}

impl Model {
    /// Read ahead the experts that the router of `layer` chooses for the
    /// inputs that `xs` makes, one a token, if it makes them.
    pub(super) fn read_ahead(&self, layer: usize, xs: impl FnOnce() -> Option<Vec<Vec<f32>>>) {
        let k = self.cfg.top_k;
        let ids = timed(". predict math", || {
            let gate = format!("blk.{layer}.ffn_gate_inp.weight");
            let xs = xs()?;
            // On the CPU on Metal too: `mm` would submit GPU work.
            let lg = match self.backend() {
                "metal" => self
                    .m(&gate)
                    .matmul(&xs.iter().map(Vec::as_slice).collect::<Vec<_>>()),
                _ => self.mm(&gate, &xs),
            };
            let mut all = vec![];
            for lg in &lg {
                let mut ids = route(lg, k).0;
                ids.sort_unstable_by(|&a, &b| lg[b].total_cmp(&lg[a]));
                ids.truncate((k / 2).max(1));
                all.extend(ids);
            }
            all.sort_unstable();
            all.dedup();
            Some((all, 2 * k * xs.len()))
        });
        if let Some((ids, cap)) = ids {
            timed(". predict cache", || {
                self.experts.read_ahead(layer, &ids, cap)
            });
        }
    }

    /// Read ahead, behind the requested reads, the experts of `layer` that many
    /// tokens of a prompt pass are likely to choose: its router on `xs`, the
    /// router inputs of the layer before, a row a token.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn guess_prompt(&self, layer: usize, xs: &[f32]) {
        let (d, k, n_experts) = (self.cfg.hidden, self.cfg.top_k, self.cfg.n_experts);
        let t = xs.len() / d;
        let n = t.min(GUESS_SAMPLE);
        let ids = timed(". predict math", || {
            let sample: Vec<&[f32]> = (0..n).map(|i| &xs[i * t / n * d..][..d]).collect();
            let gate = format!("blk.{layer}.ffn_gate_inp.weight");
            // On the CPU: the GPU has the layer's experts to run.
            let lg = self.m(&gate).matmul(&sample);
            let min = if t < GUESS_FEW { 1 } else { GUESS_MIN_VOTES };
            popular(lg.iter().map(|lg| route(lg, k).0), n_experts, min)
        });
        timed(". predict cache", || {
            self.experts.read_ahead_prompt(layer, &ids, GUESS_CAP)
        });
    }
}

/// The experts that at least `min` of `picks` name, out of `n`, the most
/// named first.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn popular(picks: impl Iterator<Item = Vec<usize>>, n: usize, min: usize) -> Vec<usize> {
    let mut votes = vec![0usize; n];
    picks.flatten().for_each(|e| votes[e] += 1);
    let mut ids: Vec<usize> = (0..n).filter(|&e| votes[e] >= min).collect();
    ids.sort_by_key(|&e| std::cmp::Reverse(votes[e]));
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guessing_switches_on_and_off_apart() {
        let next = |on, average| switch(on, average, 1.0);
        assert!(!next(false, 0.0) && !next(false, 0.9) && !next(false, 1.0));
        assert!(next(false, 1.01));
        assert!(next(true, 1.0) && next(true, 0.9) && next(true, 0.75));
        assert!(!next(true, 0.74));
        assert_eq!([1, 3, 6, 12, 32].map(reply_threads), [2, 2, 4, 8, 21]);
    }

    #[test]
    fn guessing_and_fewer_threads_are_decided_apart() {
        let mut early = Early::default();
        (early.on, early.threads) = (true, Some(3));
        (early.on_above, early.threads_on_above) = (0.25, 1.0);
        let pass = |misses: f32| {
            early.misses.store(misses.to_bits(), Ordering::Relaxed);
            let threads = early.begin_pass();
            (early.active(), threads)
        };
        assert_eq!(pass(0.2), (false, usize::MAX));
        assert_eq!(pass(0.4), (true, usize::MAX));
        assert_eq!(pass(1.2), (true, 3));
        assert_eq!(pass(0.5), (true, usize::MAX));
        assert_eq!(pass(0.1), (false, usize::MAX));
    }

    #[test]
    fn popular_experts_come_first() {
        let picks = || [vec![3, 1], vec![3, 2], vec![3, 2]].into_iter();
        assert_eq!(popular(picks(), 4, 2), [3, 2]);
        assert_eq!(popular(picks(), 4, 1), [3, 2, 1]);
    }

    #[test]
    fn drift_uses_only_the_token_before() {
        let x = |v: f32| vec![v, v];
        let mut inputs = Inputs::default();
        // No previous token.
        assert_eq!(drift(inputs.begin(0, 2), 0, &x(1.0)), None);
        let last = inputs.begin(0, 2);
        (last[0], last[1]) = (x(2.0), x(5.0));
        inputs.end(1);
        let mut snapshot = inputs.clone();
        assert_eq!(drift(inputs.begin(1, 2), 0, &x(10.0)), Some(x(13.0)));
        // The last layer has none after it.
        assert_eq!(drift(&snapshot.x, 1, &x(10.0)), None);
        // That pass did not end: nothing is left of it.
        assert_eq!(drift(inputs.begin(1, 2), 0, &x(10.0)), None);
        // Another position, as after a rewind: nothing.
        assert_eq!(drift(snapshot.begin(7, 2), 0, &x(10.0)), None);
    }
}
