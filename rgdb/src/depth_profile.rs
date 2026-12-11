//! Learned soft depth weights: per hop-class, the arrival-depth profile of rewarded
//! answers relative to background mass. Prior is `terminal(k)`, so cold start
//! reproduces the shipped hard-terminal behavior; evidence smooths it.
//!
//! Optional profile classes: a caller can tag a query with a class (for example the seed's table), so
//! question shapes that share a hop count but answer at different depths learn apart. Every event also
//! feeds the shared profile, and a class's prior is the shared profile's weights, so a class with little
//! evidence behaves like the shared one.

use thiserror::Error;

use crate::depth_weights::DepthWeights;

#[derive(Debug, Error)]
pub enum DepthProfileError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("corrupt snapshot: {0}")]
    Corrupt(String),
}

#[derive(Debug, Clone, Copy)]
pub struct DepthProfileConfig {
    /// κ — pseudo-count mass on the `terminal(k)` prior.
    pub prior_strength: f32,
    /// ε — denominator smoothing / minimum background.
    pub floor: f32,
    /// Auto-refresh cadence in feedback events (engine-side). 0 = manual.
    pub rebuild_every_n: u32,
}

impl Default for DepthProfileConfig {
    fn default() -> Self {
        Self { prior_strength: 10.0, floor: 1e-3, rebuild_every_n: 64 }
    }
}

/// Per hop-class `k in 0..=max_depth`: accumulated answer and background mass per depth.
/// Caps the classes a snapshot may hold, before allocating.
const MAX_CLASSES: u32 = 4096;

#[derive(Debug, Clone)]
pub struct DepthProfileStore {
    max_depth: usize,
    // Row-major [hop][depth], each (max_depth+1) x (max_depth+1).
    answer: Vec<f32>,
    background: Vec<f32>,
    /// class -> (answer, background), same layout as the shared pair.
    classes: std::collections::BTreeMap<u32, (Vec<f32>, Vec<f32>)>,
    cfg: DepthProfileConfig,
    events_since_rebuild: u32,
}

impl DepthProfileStore {
    pub fn new(max_depth: usize, cfg: DepthProfileConfig) -> Self {
        let sz = (max_depth + 1) * (max_depth + 1);
        Self {
            max_depth,
            answer: vec![0.0; sz],
            background: vec![0.0; sz],
            classes: Default::default(),
            cfg,
            events_since_rebuild: 0,
        }
    }

    pub fn max_depth(&self) -> usize { self.max_depth }
    pub fn config(&self) -> DepthProfileConfig { self.cfg }
    pub fn events_since_rebuild(&self) -> u32 { self.events_since_rebuild }
    pub fn rebuild_marker(&mut self) { self.events_since_rebuild = 0; }

    /// Accumulate one feedback event. `answer_profile[d]` = mass the rewarded target
    /// received at depth d; `background_profile[d]` = total mass at depth d over all
    /// nodes. Both length `max_depth+1`; out-of-range hops and lengths are ignored.
    pub fn record(&mut self, hop: usize, answer_profile: &[f32], background_profile: &[f32], signal: f32) {
        self.record_class(None, hop, answer_profile, background_profile, signal);
    }

    /// As `record`; with a class, the event also feeds that class's profile.
    pub fn record_class(&mut self, class: Option<u32>, hop: usize, answer_profile: &[f32], background_profile: &[f32], signal: f32) {
        let w = self.max_depth + 1;
        if hop > self.max_depth || answer_profile.len() != w || background_profile.len() != w {
            return;
        }
        let add = |answer: &mut [f32], background: &mut [f32]| {
            for d in 0..w {
                let idx = hop * w + d;
                answer[idx] = (answer[idx] + signal * answer_profile[d]).max(0.0);
                background[idx] = (background[idx] + signal * background_profile[d]).max(0.0);
            }
        };
        add(&mut self.answer, &mut self.background);
        if let Some(c) = class {
            let sz = w * w;
            let (a, b) = self.classes.entry(c).or_insert_with(|| (vec![0.0; sz], vec![0.0; sz]));
            add(a, b);
        }
        self.events_since_rebuild = self.events_since_rebuild.saturating_add(1);
    }

    /// Classes with evidence, ascending.
    pub fn classes(&self) -> Vec<u32> { self.classes.keys().copied().collect() }

    /// Weights for hop-class `k` under profile `class`: the class's own evidence with the shared
    /// profile's weights as its prior (same pseudo-count mass as the `terminal(k)` prior). No class, or
    /// one with no evidence yet, gives exactly `weights_for(k)`.
    pub fn weights_for_class(&self, class: Option<u32>, hop: usize) -> DepthWeights {
        let shared = self.weights_for(hop);
        let Some((a, b)) = class.and_then(|c| self.classes.get(&c)) else { return shared };
        let w = self.max_depth + 1;
        let hop = hop.min(self.max_depth);
        let k = self.cfg.prior_strength;
        let g = shared.as_slice();
        let raw: Vec<f32> = (0..w).map(|d| (a[hop * w + d] + k * g[d]) / (b[hop * w + d] + k + self.cfg.floor)).collect();
        let m = raw.iter().cloned().fold(0.0f32, f32::max);
        if m <= 0.0 {
            return shared;
        }
        DepthWeights::from_vec(raw.iter().map(|x| (x / m).clamp(0.0, 1.0)).collect(), self.max_depth).unwrap_or(shared)
    }

    /// Soft `DepthWeights` for hop-class `k`. Discriminative ratio of answer to
    /// background mass per depth, blended with a `terminal(k)` pseudo-count prior,
    /// then max-normalized. Cold start (no evidence) == `terminal(k)` exactly.
    pub fn weights_for(&self, hop: usize) -> DepthWeights {
        let w = self.max_depth + 1;
        let k = self.cfg.prior_strength;
        let eps = self.cfg.floor;
        let hop = hop.min(self.max_depth);
        // prior_answer = terminal(hop) one-hot; prior_background = uniform 1.0.
        let mut raw = vec![0.0f32; w];
        for d in 0..w {
            let idx = hop * w + d;
            let prior_answer = if d == hop { 1.0 } else { 0.0 };
            let a = self.answer[idx] + k * prior_answer;
            let b = self.background[idx] + k * 1.0 + eps;
            raw[d] = a / b;
        }
        let m = raw.iter().cloned().fold(0.0f32, f32::max);
        let norm: Vec<f32> = if m > 0.0 {
            raw.iter().map(|x| (x / m).clamp(0.0, 1.0)).collect()
        } else {
            // no signal anywhere -> fall back to the hard prior.
            return DepthWeights::terminal(self.max_depth, hop).expect("hop <= max_depth");
        };
        DepthWeights::from_vec(norm, self.max_depth)
            .unwrap_or_else(|_| DepthWeights::terminal(self.max_depth, hop).expect("hop <= max_depth"))
    }

    pub fn save(&self, path: &str) -> Result<(), DepthProfileError> {
        let tmp = format!("{path}.tmp");
        if let Err(e) = self.write_snapshot(&tmp) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn write_snapshot(&self, tmp: &str) -> Result<(), DepthProfileError> {
        use byteorder::{LittleEndian, WriteBytesExt};
        use std::io::Write;
        let mut f = std::fs::File::create(tmp)?;
        f.write_all(b"RGDP")?;
        // version 1 has no classes; 2 appends them, so a store without classes stays readable by older builds
        f.write_u32::<LittleEndian>(if self.classes.is_empty() { 1 } else { 2 })?;
        f.write_u32::<LittleEndian>(self.max_depth as u32)?;
        for &x in &self.answer { f.write_f32::<LittleEndian>(x)?; }
        for &x in &self.background { f.write_f32::<LittleEndian>(x)?; }
        f.write_f32::<LittleEndian>(self.cfg.prior_strength)?;
        f.write_f32::<LittleEndian>(self.cfg.floor)?;
        f.write_u32::<LittleEndian>(self.cfg.rebuild_every_n)?;
        if !self.classes.is_empty() {
            f.write_u32::<LittleEndian>(self.classes.len() as u32)?;
            for (c, (a, b)) in &self.classes {
                f.write_u32::<LittleEndian>(*c)?;
                for &x in a.iter().chain(b) { f.write_f32::<LittleEndian>(x)?; }
            }
        }
        f.flush()?;
        Ok(())
    }

    pub fn load(path: &str) -> Result<Self, DepthProfileError> {
        use byteorder::{LittleEndian, ReadBytesExt};
        use std::io::Read;
        const MAX_DEPTH: usize = 4096; // a wildly generous cap before allocating
        let file_len = std::fs::metadata(path)?.len();
        let mut f = std::fs::File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"RGDP" {
            return Err(DepthProfileError::Corrupt("bad magic".into()));
        }
        let version = f.read_u32::<LittleEndian>()?;
        if version != 1 && version != 2 {
            return Err(DepthProfileError::Corrupt(format!("unsupported version {version}")));
        }
        let max_depth = f.read_u32::<LittleEndian>()? as usize;
        if max_depth > MAX_DEPTH {
            return Err(DepthProfileError::Corrupt(format!("max_depth={max_depth} too large")));
        }
        let sz = (max_depth + 1) * (max_depth + 1);
        let need = (sz as u64).saturating_mul(4).saturating_mul(2);
        if need > file_len {
            return Err(DepthProfileError::Corrupt(format!(
                "max_depth={max_depth} implies {need} bytes but file is {file_len}"
            )));
        }
        let mut answer = vec![0.0f32; sz];
        for x in answer.iter_mut() { *x = f.read_f32::<LittleEndian>()?; }
        let mut background = vec![0.0f32; sz];
        for x in background.iter_mut() { *x = f.read_f32::<LittleEndian>()?; }
        let cfg = DepthProfileConfig {
            prior_strength: f.read_f32::<LittleEndian>()?,
            floor: f.read_f32::<LittleEndian>()?,
            rebuild_every_n: f.read_u32::<LittleEndian>()?,
        };
        let mut classes = std::collections::BTreeMap::new();
        if version == 2 {
            let n = f.read_u32::<LittleEndian>()?;
            if n > MAX_CLASSES || (n as u64).saturating_mul(4 + 8 * sz as u64) > file_len {
                return Err(DepthProfileError::Corrupt(format!("{n} classes do not fit the file")));
            }
            for _ in 0..n {
                let c = f.read_u32::<LittleEndian>()?;
                let mut a = vec![0.0f32; sz];
                for x in a.iter_mut() { *x = f.read_f32::<LittleEndian>()?; }
                let mut b = vec![0.0f32; sz];
                for x in b.iter_mut() { *x = f.read_f32::<LittleEndian>()?; }
                classes.insert(c, (a, b));
            }
        }
        Ok(Self { max_depth, answer, background, classes, cfg, events_since_rebuild: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(max_depth: usize) -> DepthProfileStore {
        DepthProfileStore::new(max_depth, DepthProfileConfig::default())
    }

    #[test]
    fn cold_start_weights_equal_terminal_k() {
        let s = store(4);
        for k in 0..=4 {
            let w = s.weights_for(k);
            let want = crate::depth_weights::DepthWeights::terminal(4, k).unwrap();
            assert_eq!(w.as_slice(), want.as_slice(), "hop {k}");
        }
    }

    #[test]
    fn evidence_shifts_weight_toward_the_answer_depth() {
        // Answers land at depth 1 (a shortcut) even though the query is hop-class 3;
        // background is flat. The learned weight at depth 1 must rise above terminal(3)'s 0.
        let mut s = store(3);
        for _ in 0..50 {
            // answer_profile: all its mass at depth 1; background: flat across depths.
            s.record(3, &[0.0, 1.0, 0.0, 0.0], &[1.0, 1.0, 1.0, 1.0], 1.0);
        }
        let w = s.weights_for(3);
        assert!(w.as_slice()[1] > 0.0, "depth-1 weight must rise from evidence, got {:?}", w.as_slice());
        assert!(w.as_slice()[3] > 0.0, "depth-3 prior must persist, got {:?}", w.as_slice());
    }

    #[test]
    fn derived_weights_are_always_valid() {
        // A pathological all-zero-answer record must still yield a usable DepthWeights.
        let mut s = store(2);
        s.record(2, &[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0], 1.0);
        let w = s.weights_for(2);
        assert_eq!(w.as_slice().len(), 3);
        assert!(w.as_slice().iter().any(|&x| x > 0.0));
    }

    #[test]
    fn save_load_roundtrip() {
        let mut s = store(3);
        s.record(3, &[0.0, 1.0, 0.0, 0.0], &[1.0, 1.0, 1.0, 1.0], 2.0);
        let path = "test_depth_profile_roundtrip.bin";
        s.save(path).unwrap();
        let t = DepthProfileStore::load(path).unwrap();
        assert_eq!(t.weights_for(3).as_slice(), s.weights_for(3).as_slice());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn classes_learn_apart_and_start_from_the_shared_profile() {
        let mut s = store(4);
        // class 1 answers at depth 2, class 2 at depth 4, both asked as hop 2
        for _ in 0..60 {
            s.record_class(Some(1), 2, &[0.0, 0.0, 1.0, 0.0, 0.0], &[1.0; 5], 1.0);
            s.record_class(Some(2), 2, &[0.0, 0.0, 0.0, 0.0, 1.0], &[1.0; 5], 1.0);
        }
        let (c1, c2) = (s.weights_for_class(Some(1), 2), s.weights_for_class(Some(2), 2));
        assert!(c1.as_slice()[2] > c1.as_slice()[4], "class 1 keeps depth 2: {:?}", c1.as_slice());
        assert!(c2.as_slice()[4] > c2.as_slice()[2], "class 2 moves to depth 4: {:?}", c2.as_slice());
        // an unseen class and no class both get the shared profile
        assert_eq!(s.weights_for_class(Some(9), 2).as_slice(), s.weights_for(2).as_slice());
        assert_eq!(s.weights_for_class(None, 2).as_slice(), s.weights_for(2).as_slice());

        let path = "test_depth_profile_classes.bin";
        s.save(path).unwrap();
        let t = DepthProfileStore::load(path).unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(t.classes(), vec![1, 2]);
        assert_eq!(t.weights_for_class(Some(2), 2).as_slice(), c2.as_slice());
    }

    #[test]
    fn load_rejects_bad_magic() {
        let path = "test_depth_profile_badmagic.bin";
        std::fs::write(path, b"NOPEnothing").unwrap();
        assert!(DepthProfileStore::load(path).is_err());
        let _ = std::fs::remove_file(path);
    }
}
