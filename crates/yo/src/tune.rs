//! Search for the constants with which a kernel runs fastest.
//!
//! A [`Tuner`] has axes with choices, and a [`Pick`] has one of each. The caller builds a
//! kernel for a pick, and the tuner measures it:
//!
//! 1. Each candidate runs once before it is measured, as the first launch is slower.
//!    Then it runs as often as a clock needs to be exact.
//! 2. The candidates take turns, so that a disturbance does not hit only one of them.
//!    The least time counts. Whoever is much slower than the best is dropped early.
//!
//! A small space is tried as a whole. In a larger one, the search changes one axis at a
//! time to its best choice until nothing helps, and starts again from random picks while
//! time is left. The random picks are the same each time.
//!
//! The result stays in a file per device, name, choices and sizes. It is used again if
//! the kernel that it leads to is still the same.

use std::{
    env, fmt, fs,
    hash::{Hash, Hasher},
    ops::Index,
    path::{Path, PathBuf},
    process,
    sync::Arc,
    time::{Duration, Instant},
};

use rustc_hash::FxHasher;
use yo_device::{Error, Result};

use crate::{Device, Kernel};

/// The time that one measurement takes at least, as clocks and launches vary.
const LEAST: Duration = Duration::from_millis(2);

/// The most picks that are all tried.
const ALL: usize = 64;

/// How often a random pick is looked for that the condition permits.
const TRIES: usize = 1000;

/// How much slower than the best a candidate may be after each round.
const LIMITS: [f64; 3] = [2.0, 1.3, 1.1];

/// The first line of a file with a result.
const VERSION: &str = "yo tune 1";

/// The choice for each axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Pick<T>(Vec<(Arc<str>, T)>);

impl<T> Pick<T> {
    /// Returns the axes with their choices.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.0.iter().map(|(name, v)| (&**name, v))
    }
}

impl<T> Index<&str> for Pick<T> {
    type Output = T;

    fn index(&self, name: &str) -> &T {
        let found = self.iter().find(|(n, _)| *n == name);

        found.expect("the axis exists").1
    }
}

impl<T: fmt::Display> fmt::Display for Pick<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (k, (name, v)) in self.iter().enumerate() {
            let gap = if k > 0 { ", " } else { "" };
            write!(f, "{gap}{name}={v}")?;
        }

        Ok(())
    }
}

/// A pick that ran.
#[derive(Clone, Debug)]
pub struct Trial<T> {
    /// The choices.
    pub pick: Pick<T>,

    /// The time of one launch.
    pub seconds: f64,
}

/// What a search found.
#[derive(Clone, Debug)]
pub struct Tuned<T> {
    /// All that ran, the fastest first. There is at least one.
    pub trials: Vec<Trial<T>>,

    /// Picks whose kernels failed. A remembered result has none.
    pub failed: Vec<(Pick<T>, Error)>,

    /// Whether the result was remembered from an earlier search.
    pub is_old: bool,
}

impl<T> Tuned<T> {
    /// Returns the fastest pick.
    pub fn best(&self) -> &Pick<T> {
        &self.trials[0].pick
    }

    /// Returns the time of one launch of the fastest pick.
    pub fn seconds(&self) -> f64 {
        self.trials[0].seconds
    }
}

/// A condition on picks.
type Test<'a, T> = Box<dyn Fn(&Pick<T>) -> bool + 'a>;

/// A space of choices, and how to search it.
///
/// ```
/// use yo::{Level, Tuner, open};
/// use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};
///
/// let device = open("ref", Level::Balanced)?;
/// let data = device.array(Scalar::F32, 1024)?;
///
/// // Clears an array in tiles of B elements.
/// let best = Tuner::new("clear")
///     .axis("B", [4, 8, 16])
///     .only(|pick| 1024 % pick["B"] == 0)
///     .seconds(0.1)
///     .remember(false)
///     .run(&device, &[1024], |pick| {
///         let tile = pick["B"];
///         let mut b = Builder::new("clear");
///         let y = b.param(Param::ptr("y", Scalar::F32, Access::Write));
///         let group = b.group_id(0);
///         let size = b.int(Ty::I32, tile);
///         let start = b.binary(Op::Mul, group, size);
///         let zeros = b.bits(Ty::vector(Scalar::F32, tile as u32), 0);
///         b.store(y, start, zeros);
///
///         let kernel = device.compile(&b.finish())?;
///         let grid = [(1024 / tile) as u32, 1, 1];
///         let data = &data;
///
///         Ok((kernel.clone(), move || kernel.launch(grid, &[yo::Arg::Array(data)])))
///     })?;
///
/// println!("{} takes {} s", best.best(), best.seconds());
/// # Ok::<(), yo::Error>(())
/// ```
pub struct Tuner<'a, T = i64> {
    name: String,
    axes: Vec<(Arc<str>, Vec<T>)>,
    test: Option<Test<'a, T>>,
    budget: Duration,
    rounds: usize,
    remembers: bool,
}

/// A pick as the number of the choice for each axis.
type Place = Vec<usize>;

/// A kernel that is measured.
struct Runner<F> {
    place: Place,
    launch: F,
    /// The launches of one measurement.
    count: u32,
    best: f64,
}

/// The state of a search.
struct Search<'a, T, B> {
    tuner: &'a Tuner<'a, T>,
    device: &'a Device,
    build: B,
    end: Instant,
    trials: Vec<(Place, f64)>,
    failed: Vec<(Place, Error)>,
}

impl<'a, T: Clone + fmt::Display> Tuner<'a, T> {
    /// Returns a tuner without axes. The name tells its results from others on disk.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            axes: Vec::new(),
            test: None,
            budget: Duration::from_secs(10),
            rounds: 5,
            remembers: true,
        }
    }

    /// Adds an axis with its choices.
    pub fn axis(mut self, name: &str, choices: impl IntoIterator<Item = T>) -> Self {
        self.axes.push((name.into(), choices.into_iter().collect()));
        self
    }

    /// Tries only picks for which a condition holds.
    pub fn only(mut self, test: impl Fn(&Pick<T>) -> bool + 'a) -> Self {
        self.test = Some(Box::new(test));
        self
    }

    /// Sets the time after which no new candidate starts. It is 10 s otherwise.
    pub fn seconds(mut self, seconds: f64) -> Self {
        self.budget = Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX);
        self
    }

    /// Sets how often a candidate is measured. It is 5 times otherwise.
    pub fn rounds(mut self, rounds: usize) -> Self {
        self.rounds = rounds.max(1);
        self
    }

    /// Sets whether results are read from disk and written there.
    pub fn remember(mut self, on: bool) -> Self {
        self.remembers = on;
        self
    }

    /// Searches the fastest pick.
    ///
    /// `sizes` has what the best pick depends on, such as extents of arrays. Results are
    /// shared by all sizes between the same powers of two. `build` returns a kernel and a
    /// function that launches it. It may fail for some picks. Kernels are launched many
    /// times, and in any order.
    pub fn run<F: Fn() -> Result<()>>(
        &self,
        device: &Device,
        sizes: &[usize],
        mut build: impl FnMut(&Pick<T>) -> Result<(Arc<Kernel>, F)>,
    ) -> Result<Tuned<T>> {
        let path = self.path(device, sizes).filter(|_| self.remembers);
        if let Some(path) = &path
            && let Some(old) = self.recall(device, path, &mut build)
        {
            return Ok(old);
        }

        let now = Instant::now();
        let mut search = Search {
            tuner: self,
            device,
            build,
            end: now
                .checked_add(self.budget)
                .unwrap_or(now + Duration::from_secs(1 << 30)),
            trials: Vec::new(),
            failed: Vec::new(),
        };

        match self.all() {
            Some(all) => search.measure(all, self.rounds)?,
            None => search.walk()?,
        }

        let Search {
            mut trials,
            failed,
            mut build,
            ..
        } = search;
        trials.sort_by(|a, b| a.1.total_cmp(&b.1));

        let Some((best, _)) = trials.first() else {
            return Err(match failed.into_iter().next() {
                Some((_, e)) => e,
                None => Error::new("there are no constants to try"),
            });
        };

        if let Some(path) = path {
            let (kernel, _) = build(&self.pick(best))?;
            store(&path, hash(&kernel), &trials);
        }

        Ok(Tuned {
            trials: self.trials(&trials),
            failed: failed
                .into_iter()
                .map(|(at, e)| (self.pick(&at), e))
                .collect(),
            is_old: false,
        })
    }

    fn pick(&self, place: &[usize]) -> Pick<T> {
        let choice =
            |((name, list), &k): (&(Arc<str>, Vec<T>), &usize)| (name.clone(), list[k].clone());

        Pick(self.axes.iter().zip(place).map(choice).collect())
    }

    fn trials(&self, list: &[(Place, f64)]) -> Vec<Trial<T>> {
        list.iter()
            .map(|(place, seconds)| Trial {
                pick: self.pick(place),
                seconds: *seconds,
            })
            .collect()
    }

    fn permits(&self, place: &[usize]) -> bool {
        self.test
            .as_ref()
            .is_none_or(|test| test(&self.pick(place)))
    }

    /// Returns all places, if they are few.
    fn all(&self) -> Option<Vec<Place>> {
        let sizes = self.axes.iter().map(|(_, list)| list.len());
        let total = sizes.clone().try_fold(1usize, |n, d| n.checked_mul(d))?;
        if total > ALL * ALL {
            return None;
        }

        let place = |mut k: usize| -> Place {
            let digits = sizes.clone().map(|n| {
                let digit = k % n;
                k /= n;
                digit
            });
            digits.collect()
        };
        let mut all: Vec<Place> = (0..total).map(place).collect();
        all.retain(|p| self.permits(p));

        (all.len() <= ALL).then_some(all)
    }

    /// Returns the file for a result.
    fn path(&self, device: &Device, sizes: &[usize]) -> Option<PathBuf> {
        let var = |name: &str| {
            let path = PathBuf::from(env::var_os(name)?);
            // The specification of XDG tells to ignore relative paths.
            path.is_absolute().then_some(path)
        };
        let base = var("XDG_CACHE_HOME").or_else(|| Some(var("HOME")?.join(".cache")))?;

        let mut hasher = FxHasher::default();
        (&self.name, device.name(), &device.caps().name).hash(&mut hasher);
        (device.level() as u8).hash(&mut hasher);
        for (name, list) in &self.axes {
            name.hash(&mut hasher);
            for v in list {
                v.to_string().hash(&mut hasher);
            }
        }
        for &n in sizes {
            n.checked_ilog2().hash(&mut hasher);
        }

        let name = format!("{:016x}", hasher.finish());

        Some(base.join("yo").join("tune").join(name))
    }

    /// Reads a result, if it is intact and still fits.
    fn recall<F: Fn() -> Result<()>>(
        &self,
        device: &Device,
        path: &Path,
        build: &mut impl FnMut(&Pick<T>) -> Result<(Arc<Kernel>, F)>,
    ) -> Option<Tuned<T>> {
        let text = fs::read_to_string(path).ok()?;
        let mut lines = text.lines();
        if lines.next()? != VERSION {
            return None;
        }
        let source = u64::from_str_radix(lines.next()?, 16).ok()?;

        let mut trials = Vec::new();
        for line in lines {
            let (seconds, place) = line.split_once(' ')?;
            let place: Place = place
                .split_whitespace()
                .map(|s| s.parse().ok())
                .collect::<Option<_>>()?;

            let fits = |(k, (_, list)): (&usize, &(Arc<str>, Vec<T>))| *k < list.len();
            if place.len() != self.axes.len() || !place.iter().zip(&self.axes).all(fits) {
                return None;
            }
            trials.push((place, seconds.parse().ok()?));
        }

        // The sizes may be others, and the kernel may have changed.
        let (best, _) = trials.first()?;
        if !self.permits(best) {
            return None;
        }
        let (kernel, launch) = build(&self.pick(best)).ok()?;
        if hash(&kernel) != source {
            return None;
        }

        // As after a search, the results are there.
        launch().and_then(|()| device.sync()).ok()?;

        Some(Tuned {
            trials: self.trials(&trials),
            failed: Vec::new(),
            is_old: true,
        })
    }
}

impl<T, B, F> Search<'_, T, B>
where
    T: Clone + fmt::Display,
    B: FnMut(&Pick<T>) -> Result<(Arc<Kernel>, F)>,
    F: Fn() -> Result<()>,
{
    /// Returns the time of `count` launches in seconds.
    fn time(&self, launch: &F, count: u32) -> Result<f64> {
        let start = Instant::now();
        for _ in 0..count {
            launch()?;
        }
        self.device.sync()?;

        Ok(start.elapsed().as_secs_f64())
    }

    /// Whether there is a result, and no time for another.
    fn is_over(&self) -> bool {
        !self.trials.is_empty() && Instant::now() >= self.end
    }

    /// Builds a candidate, and measures it once. Returns `None` if it fails.
    fn start(&mut self, place: Place) -> Option<Runner<F>> {
        let built = (self.build)(&self.tuner.pick(&place));

        let ready = built.and_then(|(_, launch)| {
            self.device.sync()?;
            self.time(&launch, 1)?;

            let least = LEAST.as_secs_f64();
            let mut count = 1;
            let mut seconds = self.time(&launch, count)?;

            while seconds < least {
                let more = (least / seconds.max(1e-7)).ceil() as u32;
                count *= more.clamp(2, 100);
                seconds = self.time(&launch, count)?;
            }

            Ok(Runner {
                place: place.clone(),
                launch,
                count,
                best: seconds / f64::from(count),
            })
        });

        match ready {
            Ok(runner) => Some(runner),
            Err(e) => {
                self.failed.push((place, e));
                None
            }
        }
    }

    /// Measures candidates by turns, and adds their times to the trials.
    fn measure(&mut self, places: Vec<Place>, rounds: usize) -> Result<()> {
        let mut alive: Vec<Runner<F>> = Vec::new();
        let mut best = f64::INFINITY;

        for place in places {
            if self.is_over() || (!alive.is_empty() && Instant::now() >= self.end) {
                break;
            }

            if let Some(runner) = self.start(place) {
                best = best.min(runner.best);
                alive.push(runner);
            }
        }

        for round in 0..rounds {
            let limit = LIMITS[round.min(LIMITS.len() - 1)] * best;
            let (rest, slow) = alive.into_iter().partition(|r| r.best <= limit);
            alive = rest;
            self.finish(slow);

            // The first measurement was in `start`.
            if round + 1 == rounds || Instant::now() >= self.end {
                break;
            }

            for runner in &mut alive {
                let seconds = self.time(&runner.launch, runner.count)?;
                runner.best = runner.best.min(seconds / f64::from(runner.count));
                best = best.min(runner.best);
            }
        }

        self.finish(alive);

        Ok(())
    }

    fn finish(&mut self, done: Vec<Runner<F>>) {
        for r in done {
            match self.trials.iter_mut().find(|(place, _)| *place == r.place) {
                Some((_, seconds)) => *seconds = seconds.min(r.best),
                None => self.trials.push((r.place, r.best)),
            }
        }
    }

    /// Searches a large space one axis at a time.
    fn walk(&mut self) -> Result<()> {
        let mut random = 0x9e37_79b9_7f4a_7c15u64;

        while !self.is_over() {
            let Some(mut here) = self.random(&mut random) else {
                break;
            };
            let known = self.trials.len() + self.failed.len();

            loop {
                let before = here.clone();

                for k in 0..here.len() {
                    here = self.improve(here, k)?;
                }

                if here == before || self.is_over() {
                    break;
                }
            }

            // Another start that leads to nothing new ends the search.
            if self.trials.len() + self.failed.len() == known {
                break;
            }
        }

        // The best ones run against each other, as they were measured at different times.
        self.trials.sort_by(|a, b| a.1.total_cmp(&b.1));
        let best = self.trials.iter().take(4).map(|t| t.0.clone()).collect();
        self.end = self.end.max(Instant::now() + self.tuner.budget / 10);

        self.measure(best, self.tuner.rounds)
    }

    /// Returns a random place that the condition permits.
    fn random(&self, state: &mut u64) -> Option<Place> {
        let mut next = |n: usize| {
            // The generator xorshift.
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            (*state >> 16) as usize % n
        };

        let axes = &self.tuner.axes;
        let mut place = || -> Place { axes.iter().map(|(_, list)| next(list.len())).collect() };

        (0..TRIES).map(|_| place()).find(|p| self.tuner.permits(p))
    }

    /// Returns a place with the best choice along an axis.
    fn improve(&mut self, here: Place, axis: usize) -> Result<Place> {
        let line: Vec<Place> = (0..self.tuner.axes[axis].1.len())
            .map(|k| {
                let mut place = here.clone();
                place[axis] = k;
                place
            })
            .collect();

        let is_new = |p: &&Place| {
            let ran = self.trials.iter().any(|t| t.0 == **p);
            !ran && !self.failed.iter().any(|f| f.0 == **p) && self.tuner.permits(p)
        };
        let new: Vec<Place> = line.iter().filter(is_new).cloned().collect();
        self.measure(new, 2)?;

        let along = self.trials.iter().filter(|t| line.contains(&t.0));
        let best = along.min_by(|a, b| a.1.total_cmp(&b.1));

        Ok(best.map_or(here, |t| t.0.clone()))
    }
}

/// Returns a number that changes with the kernel.
fn hash(kernel: &Kernel) -> u64 {
    let mut hasher = FxHasher::default();
    kernel.source().to_string().hash(&mut hasher);

    hasher.finish()
}

/// Writes a result. A failure only means that the search runs again.
fn store(path: &Path, source: u64, trials: &[(Place, f64)]) {
    let mut text = format!("{VERSION}\n{source:016x}\n");
    for (place, seconds) in trials {
        let place: Vec<String> = place.iter().map(usize::to_string).collect();
        text += &format!("{seconds:e} {}\n", place.join(" "));
    }

    // The file appears under its name only when it is complete.
    let part = path.with_extension(format!("{}.part", process::id()));
    let done = (path.parent().map_or(Ok(()), fs::create_dir_all))
        .and_then(|()| fs::write(&part, text))
        .and_then(|()| fs::rename(&part, path));
    if done.is_err() {
        let _ = fs::remove_file(&part);
    }
}
