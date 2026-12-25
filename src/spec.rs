//! `--draft auto`: drafts for a greedy reply, made only while they pay.
//!
//! A step runs the picked token, with or without drafts after it. With drafts,
//! `Model::verify_top` runs them in one pass and keeps those the model would
//! have picked, so the text never depends on a draft, only the time does. The
//! drafts come from the MTP block when the model has one, else from the prompt
//! and reply themselves ([`Lookup`]). How many to make, if any, follows from
//! times and acceptance measured in the reply so far ([`best_draft`]).

use crate::model::{Model, SMALL_PASS, State};
use std::collections::HashMap;
use std::io;
use std::time::Instant;

/// Drafts a step makes at most.
pub const MAX_DRAFTS: usize = 4;
const _: () = assert!(MAX_DRAFTS < SMALL_PASS);

/// Proposes what followed the last tokens where they occurred before.
#[derive(Default)]
pub struct Lookup {
    tokens: Vec<u32>,
    /// Where the latest token that followed these two or three is.
    after: HashMap<[u32; 3], usize>,
}

/// The last `n` (2 or 3) of `tokens` as a key; two are padded with a value
/// that no token has.
fn key(tokens: &[u32], n: usize) -> Option<[u32; 3]> {
    let tail = &tokens[tokens.len().checked_sub(n)?..];
    let first = if n == 3 { tail[0] } else { u32::MAX };
    Some([first, tail[n - 2], tail[n - 1]])
}

impl Lookup {
    pub fn push(&mut self, token: u32) {
        for n in [2, 3] {
            if let Some(k) = key(&self.tokens, n) {
                self.after.insert(k, self.tokens.len());
            }
        }
        self.tokens.push(token);
    }

    /// Up to `max` tokens that followed the latest earlier occurrence of the
    /// last three tokens, else of the last two.
    pub fn propose(&self, max: usize) -> &[u32] {
        let found = [3, 2]
            .iter()
            .find_map(|&n| self.after.get(&key(&self.tokens, n)?));
        match found {
            Some(&at) => &self.tokens[at..self.tokens.len().min(at + max)],
            None => &[],
        }
    }
}

/// How many drafts give the most tokens per second; 0 unless that is clearly
/// more than without. Times are in one-token passes: `passes[k - 1]` is a
/// verify pass with `k` drafts, `step` making one draft. `accept[i]` is the
/// chance that draft `i` is right, given that those before it are.
pub fn best_draft(passes: &[f64], step: f64, accept: &[f64]) -> usize {
    // Without drafts: one token in one pass.
    let (mut best, mut rate) = (0, 1.02);
    let (mut all, mut tokens) = (1.0, 1.0);
    for (i, (&pass, &p)) in passes.iter().zip(accept).enumerate() {
        all *= p;
        tokens += all;
        let this = tokens / (pass + step * (i + 1) as f64);
        if this > rate {
            (best, rate) = (i + 1, this);
        }
    }
    best
}

/// The weight of one measurement in the running averages.
const WEIGHT: f64 = 1.0 / 8.0;
/// Steps without drafts between looks at what an MTP block would draft: fewer
/// for its first looks, so that a reply learns early whether drafts pay.
const PROBE_EVERY: usize = 32;
const FIRST_PROBES: u32 = 4;

/// What a pass with `k` drafts costs until one is measured, in one-token
/// passes: `benches/reply.rs` has 1.4 to 1.6 for one draft.
fn expected_pass(k: usize) -> f64 {
    1.0 + 0.5 * k as f64
}

fn average(old: f64, new: f64) -> f64 {
    old + (new - old) * WEIGHT
}

/// The drafting of one reply.
pub struct Auto {
    lookup: Lookup,
    /// Seconds of a one-token pass; 0 until measured.
    one: f64,
    passes_of: [f64; MAX_DRAFTS],
    step: f64,
    accept: [f64; MAX_DRAFTS],
    /// How often each position has been scored.
    scored: [u32; MAX_DRAFTS],
    /// A proposal being compared with the tokens that follow, and how many of
    /// it have matched.
    watched: Option<(Vec<u32>, usize)>,
    quiet: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub passes: usize,
}

impl Auto {
    /// For a reply to `prompt`.
    pub fn new(prompt: &[u32]) -> Self {
        let mut lookup = Lookup::default();
        prompt.iter().for_each(|&t| lookup.push(t));
        Self {
            lookup,
            one: 0.0,
            passes_of: std::array::from_fn(|i| expected_pass(i + 1)),
            step: 0.0,
            // Unknown: not enough to draft on.
            accept: [0.4; MAX_DRAFTS],
            scored: [0; MAX_DRAFTS],
            watched: None,
            quiet: 0,
            drafted: 0,
            accepted: 0,
            passes: 0,
        }
    }

    /// Compare the watched proposal with the tokens now picked.
    fn watch(&mut self, picked: &[u32]) {
        for &token in picked {
            let Some((proposal, at)) = &mut self.watched else {
                return;
            };
            let right = proposal[*at] == token;
            // The first few count for more, the guess above for one.
            let n = &mut self.scored[*at];
            let weight = WEIGHT.max(1.0 / (*n + 2) as f64);
            *n = n.saturating_add(1);
            self.accept[*at] += (right as u8 as f64 - self.accept[*at]) * weight;
            *at += 1;
            if !right || *at == proposal.len() {
                self.watched = None;
            }
        }
    }

    /// `next` was picked and is not run yet: run it, with drafts after it when
    /// that pays. Returns the tokens picked after it, at least one, the last
    /// of them not run yet. None is `banned`, and none follows a `stop` token.
    pub fn step(
        &mut self,
        model: &Model,
        st: &mut State,
        next: u32,
        banned: &[u32],
        stop: &dyn Fn(u32) -> bool,
    ) -> io::Result<Vec<u32>> {
        self.lookup.push(next);
        let mtp = model.mtp;
        if self.passes == 0 && mtp && model.experts.holds_all() {
            // A wrong draft costs no reads, and most are right: draft at once,
            // and let a few misses, not one, stop it.
            self.accept = [0.8; MAX_DRAFTS];
            self.scored = [2; MAX_DRAFTS];
            // Without reads a longer pass costs little more, up to 4 tokens.
            self.passes_of = [1.3, 1.45, 1.6, 3.0];
        }
        // The MTP block's cost and length are known only by running it.
        let k = if self.one == 0.0 {
            0
        } else {
            let k = best_draft(&self.passes_of, self.step, &self.accept);
            if mtp {
                k
            } else {
                k.min(self.lookup.propose(k).len())
            }
        };
        let start = Instant::now();
        let mut drafts = vec![];
        if mtp {
            self.quiet = if k == 0 { self.quiet + 1 } else { 0 };
            let often = if self.scored[0] < FIRST_PROBES {
                PROBE_EVERY / 4
            } else {
                PROBE_EVERY
            };
            let probe = k == 0 && self.watched.is_none() && self.quiet >= often;
            if k > 0 || probe {
                let want = if probe { MAX_DRAFTS } else { k };
                drafts = model.draft(st, next, want)?;
                if self.one > 0.0 && !drafts.is_empty() {
                    let each = start.elapsed().as_secs_f64() / drafts.len() as f64;
                    self.step = average(self.step, each / self.one);
                }
                if self.watched.is_none() && !drafts.is_empty() {
                    self.watched = Some((drafts.clone(), 0));
                }
                if probe {
                    self.quiet = 0;
                    drafts.clear();
                }
            }
        } else if self.watched.is_none() {
            let proposal = self.lookup.propose(MAX_DRAFTS);
            if !proposal.is_empty() {
                self.watched = Some((proposal.to_vec(), 0));
            }
        }
        if !mtp {
            drafts = self.lookup.propose(k).to_vec();
        }
        let start = Instant::now();
        let picked = if drafts.is_empty() {
            let token = model.forward_top(st, next, banned)?;
            let took = start.elapsed().as_secs_f64();
            // The first pass of a reply is often a slow one.
            if self.passes > 0 {
                self.one = if self.one == 0.0 {
                    took
                } else {
                    average(self.one, took)
                };
            }
            // What was measured long ago may no longer hold.
            for (i, pass) in self.passes_of.iter_mut().enumerate() {
                *pass += (expected_pass(i + 1) - *pass) / 256.0;
            }
            vec![token]
        } else {
            let got = model.verify_top(st, next, &drafts, banned, stop)?;
            let i = drafts.len() - 1;
            let took = start.elapsed().as_secs_f64();
            self.passes_of[i] = average(self.passes_of[i], took / self.one);
            self.drafted += drafts.len();
            self.accepted += got.len() - 1;
            got
        };
        self.passes += 1;
        self.watch(&picked);
        // All but the last are run.
        picked[..picked.len() - 1]
            .iter()
            .for_each(|&t| self.lookup.push(t));
        Ok(picked)
    }

    /// Take the rule's measurements as given, for tests: drafts from the next
    /// step on, as many as are proposed.
    #[doc(hidden)]
    pub fn always_draft(&mut self) {
        self.one = f64::MAX;
        self.passes_of = [0.0; MAX_DRAFTS];
        self.accept = [1.0; MAX_DRAFTS];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_proposes_what_followed_the_latest_occurrence() {
        let mut l = Lookup::default();
        let push = |l: &mut Lookup, ts: &[u32]| ts.iter().for_each(|&t| l.push(t));
        assert!(l.propose(4).is_empty());
        push(&mut l, &[1, 2, 3, 4, 5, 9, 2, 3, 7, 8, 1, 2, 3]);
        // Three tokens: 1 2 3 was followed by 4, though 2 3 later by 7.
        assert_eq!(l.propose(2), [4, 5]);
        assert!(l.propose(0).is_empty());
        push(&mut l, &[6, 2, 3]);
        // Only two match now: the latest 2 3 was followed by 6.
        assert_eq!(l.propose(3), [6, 2, 3]);
        // A repeat runs to the end of what there is.
        let mut l = Lookup::default();
        push(&mut l, &[5, 5, 5, 5]);
        assert_eq!(l.propose(4), [5]);
    }

    #[test]
    fn drafts_only_when_they_pay() {
        let passes = [1.5, 2.0, 2.5, 3.0];
        // Nothing accepted, or half: a second token costs half a pass.
        assert_eq!(best_draft(&passes, 0.0, &[0.0; 4]), 0);
        assert_eq!(best_draft(&passes, 0.0, &[0.5; 4]), 0);
        // All accepted: as many as there are.
        assert_eq!(best_draft(&passes, 0.0, &[1.0; 4]), 4);
        // Good at first, then poor: stop where it stops paying.
        assert_eq!(best_draft(&passes, 0.0, &[0.9, 0.2, 0.2, 0.2]), 1);
        // A dear draft step.
        assert_eq!(best_draft(&passes, 0.6, &[0.9; 4]), 0);
        // Passes that cost as much as separate ones never pay.
        assert_eq!(best_draft(&[2.0, 3.0, 4.0, 5.0], 0.0, &[1.0; 4]), 0);
    }
}
