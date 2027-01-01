//! The cheapest way through the places of all breaks. It is asked again after a piece on it was
//! refused, and then only what the refusal can have changed is worked out again.

use super::breaks::work;

/// What a piece costs from each place of its first break to each of its second, row by row.
/// Never negative, infinite where it cannot be.
pub(super) struct Costs {
    pub(super) width: usize,
    pub(super) list: Vec<f64>,
}

impl Costs {
    fn rows(&self) -> std::slice::Chunks<'_, f64> {
        self.list.chunks(self.width)
    }

    /// The least costs up to each place of the second break, from those up to the first, for which
    /// `counts` says whether they are worth a look.
    fn step(&self, sums: &[f64], counts: impl Fn(usize, f64) -> bool, next: &mut Vec<f64>) {
        next.clear();
        next.resize(self.width, f64::INFINITY);
        for (i, (&sum, row)) in sums.iter().zip(self.rows()).enumerate() {
            if counts(i, sum) {
                work(self.width);
                for (next, cost) in next.iter_mut().zip(row) {
                    let way = sum + cost;
                    *next = if way < *next { way } else { *next };
                }
            }
        }
    }

    /// The least cost from each place of the first break on, from those of the second.
    fn step_back(&self, sums: &[f64]) -> Vec<f64> {
        work(self.list.len());
        self.rows().map(|row| least_sum(row, sums)).collect()
    }
}

/// The least `a[i] + b[i]`, in lanes. None of them is negative or not a number, so their order
/// does not matter.
fn least_sum(a: &[f64], b: &[f64]) -> f64 {
    const LANES: usize = 8;
    let mut least = [f64::INFINITY; LANES];
    for (a, b) in a.chunks(LANES).zip(b.chunks(LANES)) {
        for ((least, a), b) in least.iter_mut().zip(a).zip(b) {
            let way = a + b;
            *least = if way < *least { way } else { *least };
        }
    }
    least.into_iter().fold(f64::INFINITY, f64::min)
}

/// The least costs up to each place of each break, from given ones at the first break. Up to break
/// `known` they hold.
struct Forward {
    sums: Vec<Vec<f64>>,
    known: usize,
}

impl Forward {
    fn new(first: Vec<f64>, pieces: usize) -> Self {
        let mut sums = vec![Vec::new(); pieces + 1];
        sums[0] = first;
        Self { sums, known: 0 }
    }

    /// Go on to the end over the places that count by their break, their index and their sum.
    fn follow(&mut self, costs: &[Costs], counts: impl Fn(usize, usize, f64) -> bool) {
        for (k, piece) in costs.iter().enumerate().skip(self.known) {
            let (before, after) = self.sums.split_at_mut(k + 1);
            piece.step(&before[k], |i, sum| counts(k, i, sum), &mut after[0]);
        }
        self.known = costs.len();
    }

    /// The way that led to place `end` of the last break, through the first of equal places.
    fn places(&self, costs: &[Costs], end: usize) -> Vec<usize> {
        let mut places = vec![end; costs.len() + 1];
        for (k, piece) in costs.iter().enumerate().rev() {
            let (to, sums) = (places[k + 1], &self.sums[k]);
            let cost = self.sums[k + 1][to];
            let led =
                |i: &usize| sums[*i] <= cost && sums[*i] + piece.list[i * piece.width + to] == cost;
            places[k] = (0..sums.len()).find(led).unwrap_or(0);
        }
        places
    }
}

/// The best way from one place of a closed contour's first break round to it. It stays the best
/// until one of its own pieces is refused, because a refusal only lifts others.
struct Round {
    cost: f64,
    places: Vec<usize>,
}

/// Pieces before the end over which it is worked out what each last place costs. Over so many the ways
/// to all last places have mostly become one, and the bound on them is exact.
const TAIL: usize = 32;
/// Sums of the same costs in another order differ by far less than this share of `most`.
const ROUNDING: f64 = 1e-9;

pub(super) struct Ways {
    costs: Vec<Costs>,
    closed: bool,
    /// Ways that cost this much or more do not count.
    most: f64,
    /// From any place of the first break.
    up_to: Forward,
    /// The least cost from each place of each break to any place of the last. Those before
    /// break `behind` do not hold.
    on: Vec<Vec<f64>>,
    behind: usize,
    /// The cost from each place (a row) of the last [`TAIL`] breaks to each last place. Those before
    /// break `tail_from` do not hold.
    tail: Vec<Costs>,
    tail_from: usize,
    /// What it costs more at least to end at each place, 0 for a short contour.
    ends: Vec<f64>,
    rounds: Vec<Option<Round>>,
}

impl Ways {
    pub(super) fn new(costs: Vec<Costs>, closed: bool, most: f64) -> Self {
        let first = costs[0].list.len() / costs[0].width;
        let count = costs.len();
        let mut on = vec![Vec::new(); count + 1];
        on[count] = vec![0.0; first];
        Self {
            up_to: Forward::new(vec![0.0; first], count),
            rounds: (0..first).map(|_| None).collect(),
            costs,
            closed,
            most,
            on,
            behind: count,
            tail: Vec::new(),
            tail_from: count,
            ends: vec![0.0; first],
        }
    }

    /// Rule out piece `k` between two of its places.
    pub(super) fn refuse(&mut self, k: usize, from: usize, to: usize) {
        let width = self.costs[k].width;
        self.costs[k].list[from * width + to] = f64::INFINITY;
        self.up_to.known = self.up_to.known.min(k);
        self.behind = self.behind.max(k + 1);
        // Before the tail this is no more than where it begins.
        self.tail_from = self.tail_from.max(k + 1);
        for round in &mut self.rounds {
            if (round.as_ref()).is_some_and(|r| r.places[k] == from && r.places[k + 1] == to) {
                *round = None;
            }
        }
    }

    /// The place in each window with the least sum of all costs, `None` when there is none below
    /// `most`. On a closed contour the last is the first again.
    pub(super) fn cheapest(&mut self) -> Option<Vec<usize>> {
        if !self.closed {
            self.see_up_to();
            return (self.up_to.sums[self.costs.len()][0] < self.most)
                .then(|| self.up_to.places(&self.costs, 0));
        }
        for k in (0..self.behind).rev() {
            self.on[k] = self.costs[k].step_back(&self.on[k + 1]);
        }
        self.behind = 0;
        let margin = ROUNDING * self.most;

        // What a way from each place round to it costs at least.
        let tail = self.costs.len() > 2 * TAIL && self.most.is_finite();
        if tail {
            self.see_ends();
        }
        let mut starts: Vec<(f64, usize)> = (self.on[0].iter().zip(&self.ends))
            .map(|(on, end)| on + end)
            .zip(0..)
            .collect();
        starts.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut known = (self.rounds.iter().flatten()).fold(self.most, |m, r| m.min(r.cost));
        for (i, &(least, start)) in starts.iter().enumerate() {
            if least > known + margin {
                break;
            }
            if self.rounds[start].is_some() {
                continue;
            }
            // The bound is mostly what the best way costs, and with it few places count.
            if !(i == 0 && tail && self.go_round(start, least + margin)) {
                self.go_round(start, known + margin);
            }
            known = self.rounds[start]
                .as_ref()
                .map_or(known, |r| known.min(r.cost));
        }
        let even = |r: &Option<Round>| {
            (r.as_ref()).is_some_and(|r| r.cost < self.most && r.cost <= known + margin)
        };
        let mut best: Vec<usize> = (0..starts.len())
            .filter(|&i| even(&self.rounds[i]))
            .collect();
        if best.len() > 1 {
            best = vec![self.first_of(&best)];
        }
        let round = self.rounds[*best.first()?].as_ref();
        round.map(|round| round.places.clone())
    }

    /// Of places whose ways round cost the same or nearly, the cheapest, and of equal ones the first
    /// by what they cost at least from any other place and to any other.
    fn first_of(&mut self, even: &[usize]) -> usize {
        self.see_up_to();
        let last = &self.up_to.sums[self.costs.len()];
        let mut starts: Vec<(f64, usize)> = (even.iter())
            .map(|&i| (last[i].max(self.on[0][i]), i))
            .collect();
        starts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best = (self.most, even[0]);
        for (least, start) in starts {
            if least > best.0 {
                break;
            }
            if let Some(round) = &self.rounds[start]
                && round.cost < best.0
            {
                best = (round.cost, start);
            }
        }
        best.1
    }

    fn see_up_to(&mut self) {
        let most = self.most;
        self.up_to.follow(&self.costs, |_, _, sum| sum <= most);
    }

    /// Work out the best way round from `start` if it costs less than about `bound`. Whether it
    /// does. A place counts only when the way over it can stay below that.
    fn go_round(&mut self, start: usize, bound: f64) -> bool {
        let mut first = vec![f64::INFINITY; self.rounds.len()];
        first[start] = 0.0;
        let mut sums = Forward::new(first, self.costs.len());
        let (on, end) = (&self.on, self.ends[start]);
        let before = self.costs.len().saturating_sub(TAIL);
        sums.follow(&self.costs, |k, i, sum| {
            let more = if k <= before { end } else { 0.0 };
            sum + on[k][i] + more <= bound
        });
        let cost = sums.sums[self.costs.len()][start];
        // Closer to the bound the best way may have been left out for its rounding.
        let sure = bound.is_infinite() || cost <= bound - 0.5 * ROUNDING * self.most;
        if sure {
            let places = sums.places(&self.costs, start);
            self.rounds[start] = Some(Round { cost, places });
        }
        sure
    }

    /// From break `TAIL` before the end, the way to a certain last place costs so much more at least
    /// than the way to the best one. What leads up to that break costs at least [`Self::on`] at
    /// the start less what it is there, so `on` at the start and this bound a way round from below.
    fn see_ends(&mut self) {
        let count = self.costs.len();
        let (from, ends) = (count - TAIL, self.rounds.len());
        if self.tail_from == from {
            // The ways on have not changed there either.
            return;
        }
        let empty = || Costs {
            width: ends,
            list: Vec::new(),
        };
        self.tail.resize_with(TAIL, empty);
        for k in (from..self.tail_from).rev() {
            let piece = &self.costs[k];
            let mut list = Vec::with_capacity(piece.list.len() / piece.width * ends);
            if k + 1 == count {
                list.extend_from_slice(&piece.list);
            } else {
                let mut to = Vec::new();
                for row in piece.rows() {
                    self.tail[k + 1 - from].step(row, |_, cost| cost.is_finite(), &mut to);
                    list.extend_from_slice(&to);
                }
            }
            self.tail[k - from].list = list;
        }
        self.tail_from = from;
        self.ends.fill(f64::INFINITY);
        for (row, &on) in self.tail[0].rows().zip(&self.on[from]) {
            // No way that counts leads over the other places.
            if on <= self.most * (1.0 + ROUNDING) {
                for (more, cost) in self.ends.iter_mut().zip(row) {
                    *more = more.min(cost - on);
                }
            }
        }
    }
}
