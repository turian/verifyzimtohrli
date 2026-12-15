//! Google ODAQ v1 + BSU study replay. The independent manifest binds the
//! provider's trial/file keys and listener means, not a count of unique sources.
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, env, fs, path::Path, process::ExitCode};
use verifyzimtohrli::{
    budgets::{self, RegisteredPolicy},
    compare::Budget,
    holdout::read_pinned,
    odaq::{Manifest, TRIALS, VERSION, validate_manifest},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scores {
    version: String,
    manifest_sha256: String,
    profile: String,
    device: Option<String>,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    distances: [f64; 2],
}

// Midranks centered on (n+1)/2. Tied observations occupy [start, end).
fn centered_ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_unstable_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && values[order[start]] == values[order[end]] {
            end += 1;
        }
        for &i in &order[start..end] {
            ranks[i] = ((start + end) as f64 - values.len() as f64) / 2.0;
        }
        start = end;
    }
    ranks
}

fn spearman(distances: &[f64], mos: &[f64]) -> Result<f64, String> {
    let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
    for (x, y) in centered_ranks(distances).into_iter().zip(centered_ranks(mos)) {
        xy += x * y;
        xx += x * x;
        yy += y * y;
    }
    if xx == 0.0 || yy == 0.0 {
        return Err("Spearman is undefined for constant distances or MOS".into());
    }
    Ok(xy / (xx * yy).sqrt())
}

struct Observation {
    channels: [f64; 2],
    rms: f64,
}

// Both modes join by trial/file ID and return scores in pinned manifest order.
fn validated(manifest: &Manifest, pin: &str, scores: &Scores) -> Result<Vec<Observation>, String> {
    validate_manifest(manifest)?;
    if scores.version != VERSION
        || scores.manifest_sha256 != pin || !matches!(scores.profile.as_str(), "torch" | "google")
    {
        return Err("wrong study, manifest pin or scoring profile".into());
    }
    if scores.rows.len() != manifest.pairs.len() {
        return Err("expected 210 score rows".into());
    }
    let mut by_id = HashMap::new();
    for row in &scores.rows {
        let [a, b] = row.distances;
        // Match Goohrli.NormalizedAudioDistance's binary64 accumulation and final square root.
        let rms = ((a * a + b * b) / 2.0).sqrt();
        let observation = Observation { channels: row.distances, rms };
        if !rms.is_finite() || by_id.insert(row.id.clone(), observation).is_some() {
            return Err(format!("{}: nonfinite RMS or duplicate score", row.id));
        }
    }

    manifest.pairs.iter().map(|pair| {
        by_id.remove(&pair.id).ok_or_else(|| format!("{}: missing score", pair.id))
    }).collect()
}

fn evaluate(manifest: Manifest, pin: &str, scores: Scores) -> Result<Value, String> {
    let observations = validated(&manifest, pin, &scores)?;
    let distances: Vec<_> = observations.iter().map(|row| row.rms).collect();
    let means: Vec<_> = manifest.pairs.iter().map(|pair| pair.mos).collect();
    let rho = spearman(&distances, &means)?;
    Ok(json!({
        "version": VERSION, "manifest_sha256": pin, "profile": scores.profile,
        "trials": TRIALS, "pairs": distances.len(),
        "spearman_signed": rho, "spearman_abs": rho.abs()
    }))
}

#[derive(Default)]
struct Violations {
    count: usize,
    first: Option<Value>,
}

impl Violations {
    fn check(
        &mut self,
        rule: &Budget,
        id: &str,
        index: Option<usize>,
        google: f64,
        torch: f64,
    ) -> Result<(), String> {
        let limit = rule.absolute + rule.relative * google.abs();
        if !limit.is_finite() {
            return Err("score budget overflow".into());
        }
        let diff = (google - torch).abs();
        if diff > limit {
            self.count += 1;
            self.first.get_or_insert_with(|| json!({
                "id": id, "index": index, "google": google, "torch": torch,
                "absolute_difference": diff, "limit": limit,
            }));
        }
        Ok(())
    }
}

struct DeviceBudget<'a> {
    registration_sha256: &'a str,
    device: &'a str,
    selected: RegisteredPolicy,
}

// Every unordered pair of trial rows contributes one ordering. This includes
// repeated audio because the study assigns ranks to trials, not unique files.
fn rank_changes(manifest: &Manifest, google: &[Observation], torch: &[Observation]) -> Value {
    use std::cmp::Ordering::Equal;

    let (mut repeated, mut google_mismatch, mut torch_mismatch) = (0, 0, 0);
    let (mut splits, mut merges, mut reversals) = (0, 0, 0);
    for (i, a) in manifest.pairs.iter().enumerate() {
        for (j, b) in manifest.pairs[..i].iter().enumerate() {
            let same = a.reference_sha256 == b.reference_sha256
                && a.estimate_sha256 == b.estimate_sha256;
            // validated() has already rejected nonfinite RMS values.
            let g = google[i].rms.partial_cmp(&google[j].rms).unwrap();
            let t = torch[i].rms.partial_cmp(&torch[j].rms).unwrap();
            repeated += usize::from(same);
            google_mismatch += usize::from(same != (g == Equal));
            torch_mismatch += usize::from(same != (t == Equal));
            if g != t {
                match (g, t) {
                    (Equal, _) => splits += 1,
                    (_, Equal) => merges += 1,
                    _ => reversals += 1,
                }
            }
        }
    }
    let rms = |rows: &[Observation]| rows.iter().map(|o| o.rms).collect::<Vec<_>>();
    let x = rms(google);
    let y = rms(torch);
    let moved = centered_ranks(&x).into_iter().zip(centered_ranks(&y))
        .filter(|(a, b)| a != b).count();
    let mos: Vec<_> = manifest.pairs.iter().map(|pair| pair.mos).collect();
    let delta = match (spearman(&x, &mos), spearman(&y, &mos)) {
        (Ok(g), Ok(t)) => json!({"signed": t - g, "absolute": t.abs() - g.abs()}),
        _ => Value::Null,
    };
    json!({
        "same_pcm_pairs": repeated, "google_tie_pcm_disagreements": google_mismatch,
        "torch_tie_pcm_disagreements": torch_mismatch, "split_ties": splits,
        "new_ties": merges, "reversals": reversals, "changed_midranks": moved,
        "spearman_delta": delta,
    })
}

fn compare(
    manifest: &Manifest,
    pin: &str,
    google: Scores,
    torch: Scores,
    budget: Option<DeviceBudget<'_>>,
    private: &str,
) -> Result<Value, String> {
    if google.profile != "google" || torch.profile != "torch" {
        return Err("expected Google followed by Torch".into());
    }
    if let Some(b) = &budget
        && (torch.device.as_deref() != Some(b.device)
            || google.device.as_deref().is_some_and(|d| d != "cpu"))
    {
        return Err("missing or mismatched score device".into());
    }
    // Never forward untrusted field values or private trial IDs to the log.
    let google = validated(manifest, pin, &google).map_err(|_| "invalid Google study or scores")?;
    let torch = validated(manifest, pin, &torch).map_err(|_| "invalid Torch study or scores")?;
    let (mut different_channels, mut different_rms) = (0usize, 0usize);
    let (mut max_abs_channel, mut max_abs_rms) = (0.0, 0.0);
    let (mut channel, mut rms) = (Value::Null, Value::Null);
    let policy = budget.as_ref().map(|b| &b.selected.policy);
    let mut channels_over = Violations::default();
    let mut rms_over = Violations::default();
    for ((pair, a), b) in manifest.pairs.iter().zip(&google).zip(&torch) {
        for index in 0..2 {
            let diff = (a.channels[index] - b.channels[index]).abs();
            if let Some(p) = policy {
                channels_over.check(
                    &p.channel, &pair.id, Some(index), a.channels[index], b.channels[index],
                )?;
            }
            different_channels += usize::from(diff != 0.0);
            if diff > max_abs_channel {
                max_abs_channel = diff;
                channel = json!({"id": pair.id, "index": index});
            }
        }
        let diff = (a.rms - b.rms).abs();
        if let Some(rule) = policy.and_then(|p| p.rms.as_ref()) {
            rms_over.check(rule, &pair.id, None, a.rms, b.rms)?;
        }
        different_rms += usize::from(diff != 0.0);
        if diff > max_abs_rms {
            max_abs_rms = diff;
            rms = json!({"id": pair.id});
        }
    }
    let mut summary = json!({
        "pairs": manifest.pairs.len(), "channels": manifest.pairs.len() * 2,
        "ranks": rank_changes(manifest, &google, &torch),
        "different_channels": different_channels, "different_rms": different_rms,
        "max_abs_channel": max_abs_channel, "max_abs_rms": max_abs_rms,
    });
    let mut locator = json!({"manifest_sha256": pin, "channel": channel, "rms": rms});
    if let Some(b) = budget {
        for report in [&mut summary, &mut locator] {
            report["registration_sha256"] = json!(b.registration_sha256);
            report["policy_sha256"] = json!(b.selected.sha256);
            report["device"] = json!(b.device);
        }
        locator["first_channel_over_budget"] = json!(channels_over.first);
        locator["first_rms_over_budget"] = json!(rms_over.first);
    }
    write_private(private, &locator)?;
    if channels_over.count != 0 || rms_over.count != 0 {
        return Err(format!(
            "channels over budget: {}, RMS over budget: {}", channels_over.count, rms_over.count
        ));
    }
    Ok(summary)
}

fn write_private(path: &str, locator: &Value) -> Result<(), String> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(path)
        .map_err(|_| "cannot create private locator")?;
    serde_json::to_writer(file, locator).map_err(|_| "cannot write private locator".into())
}

// Count adjacent equalities (a group of k adds k-1) separately from
// positive gaps. Only the folded stereo scores enter the study ranking.
fn spacing(mut values: Vec<f64>) -> Value {
    values.sort_by(f64::total_cmp);
    let mut ties = 0;
    let mut least: Option<f64> = None;
    for pair in values.windows(2) {
        let gap = pair[1] - pair[0];
        if gap == 0.0 {
            ties += 1;
        } else {
            least = Some(least.map_or(gap, |old| old.min(gap)));
        }
    }
    json!({"adjacent_ties": ties, "min_positive_gap": least})
}

fn variation(manifest: &Manifest, pin: &str, a: Scores, b: Scores) -> Result<Value, String> {
    let read = |scores: &Scores| {
        if scores.profile != "google" {
            return Err("expected two Google runs");
        }
        validated(manifest, pin, scores).map_err(|_| "invalid reference observations")
    };
    let first = read(&a)?;
    let second = read(&b)?;
    let mut changed = 0;
    let mut max_diff = 0.0_f64;
    for (x, y) in first.iter().zip(&second) {
        for (u, v) in x.channels.into_iter().zip(y.channels) {
            if u.to_bits() != v.to_bits() {
                changed += 1;
            }
            max_diff = max_diff.max((u - v).abs());
        }
    }
    let rms = |rows: &[Observation]| rows.iter().map(|o| o.rms).collect::<Vec<_>>();
    let x = rms(&first);
    let y = rms(&second);
    let moved = centered_ranks(&x).iter().zip(centered_ranks(&y))
        .filter(|(u, v)| **u != *v).count();
    let gaps = |rows: &[Observation]| {
        let channel = |i: usize| spacing(rows.iter().map(|o| o.channels[i]).collect());
        json!({"left": channel(0), "right": channel(1), "rms": spacing(rms(rows))})
    };
    Ok(json!({
        "manifest_sha256": pin, "pairs": first.len(), "different_channels": changed,
        "max_abs_channel": max_diff, "changed_rms_midranks": moved,
        "max_abs_rms": x.iter().zip(&y).map(|(u,v)| (u-v).abs()).fold(0.0, f64::max),
        "first": gaps(&first), "second": gaps(&second),
    }))
}

fn run() -> Result<Value, String> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "compare") {
        let [_, path, pin, google, torch, private, extra @ ..] = args.as_slice() else {
            return Err("usage: odaq compare MANIFEST SHA256 GOOGLE TORCH PRIVATE_LOCATOR [--installed RECEIPT SHA256 WHEEL_SHA256 DEVICE] [DIR REGISTRATION_SHA256 DEVICE]".into());
        };
        let raw = read_pinned(Path::new(path), pin).map_err(|_| "cannot verify manifest")?;
        let manifest = serde_json::from_slice(&raw).map_err(|_| "invalid manifest")?;
        let read = |file: &str| fs::read(file).map_err(|_| "cannot read predictions");
        let scores = |raw: &[u8]| serde_json::from_slice::<Scores>(raw).map_err(|_| "invalid prediction data");
        let torch_bytes = read(torch)?;
        let torch = scores(&torch_bytes)?;
        // Read the predictions once so the exact bytes we check are the ones we compare.
        let extra = if extra.first().is_some_and(|flag| flag == "--installed") {
            let [_, path, digest, wheel, device, rest @ ..] = extra else {
                return Err("expected installed receipt, digest, wheel digest and device".into());
            };
            let raw = read_pinned(Path::new(path), digest).map_err(|_| "cannot verify installed replay")?;
            let session: Value = serde_json::from_slice(&raw).map_err(|_| "invalid installed replay")?;
            if wheel.len() != 64 || !wheel.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                || !matches!(device.as_str(), "cpu" | "cuda")
                || torch.device.as_ref() != Some(device)
                || session != json!({
                    "schema":"installed-odaq-v1", "qualification":"UNMEASURED",
                    "manifest_sha256":pin, "wheel_sha256":wheel, "device":device,
                    "channels":420, "predictions_sha256":format!("{:x}", Sha256::digest(&torch_bytes)),
                })
            {
                return Err("installed replay mismatch".into());
            }
            rest
        } else {
            extra
        };
        let budget = match extra {
            [] => None,
            [dir, hash, device] => {
                let registration = budgets::check(Path::new(dir), hash)?;
                if registration.manifest_sha256 != *pin {
                    return Err("manifest does not match registration".into());
                }
                let selected = match device.as_str() {
                    "cpu" => registration.cpu,
                    "cuda" => registration.cuda,
                    _ => return Err("expected cpu or cuda".into()),
                };
                Some(DeviceBudget {
                    registration_sha256: hash,
                    device,
                    selected,
                })
            }
            _ => return Err("expected DIR REGISTRATION_SHA256 DEVICE".into()),
        };
        return compare(&manifest, pin, scores(&read(google)?)?, torch, budget, private);
    }
    if let [mode, path, pin, first, second] = args.as_slice()
        && mode == "variation"
    {
        let raw = read_pinned(Path::new(path), pin).map_err(|_| "cannot verify manifest")?;
        let manifest = serde_json::from_slice(&raw).map_err(|_| "invalid manifest")?;
        let load = |file: &str| {
            let bytes = fs::read(file).map_err(|_| "cannot read reference scores")?;
            serde_json::from_slice(&bytes).map_err(|_| "invalid reference data")
        };
        return variation(&manifest, pin, load(first)?, load(second)?);
    }
    let [path, pin, scores] = args.as_slice() else {
        return Err("usage: odaq STAGE/manifest.json MANIFEST_SHA256 SCORES.json".into());
    };
    let manifest = read_pinned(Path::new(path), pin)?;
    let rows = fs::read(scores).map_err(|e| format!("{scores}: {e}"))?;
    evaluate(
        serde_json::from_slice(&manifest).map_err(|e| format!("{path}: {e}"))?,
        pin,
        serde_json::from_slice(&rows).map_err(|e| format!("{scores}: {e}"))?,
    )
}

fn main() -> ExitCode {
    match run() {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("ODAQ comparison failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use verifyzimtohrli::odaq::Pair;

    #[test]
    fn ranks_ties_on_both_axes_and_rejects_zero_variance() {
        let rho = spearman(&[1., 1., 2., 3.], &[4., 3., 3., 1.]).unwrap();
        assert!((rho + 5.0 / 6.0).abs() < 1e-15);
        assert!(spearman(&[0., 0.], &[1., 2.]).is_err());
        assert!(spearman(&[1., 2.], &[0., 0.]).is_err());
    }

    #[test]
    fn reference_spread_detects_a_split_tie_and_joins_by_trial() {
        let (manifest, a) = control();
        let (_, mut b) = control();
        b.rows.reverse();
        let pin = "a".repeat(64);
        b.rows[1].distances = [2., 2.];
        let report = variation(&manifest, &pin, a, b).unwrap();
        assert_eq!(report["different_channels"], 2);
        assert_eq!(report["max_abs_channel"], 0.5);
        assert_eq!(report["changed_rms_midranks"], 105);
        assert_eq!(report["first"]["rms"]["adjacent_ties"], 208);
        assert_eq!(report["second"]["rms"]["adjacent_ties"], 207);
        assert_eq!(report["second"]["left"]["min_positive_gap"], 0.5);
        assert_eq!(spacing(vec![1., 1.])["min_positive_gap"], Value::Null);
        let (_, a) = control();
        let (_, mut b) = control();
        b.profile = "torch".into();
        assert!(variation(&manifest, &pin, a, b).is_err());
    }

    fn control() -> (Manifest, Scores) {
        let mut pairs = Vec::new();
        let mut rows = Vec::new();
        for i in 0..210 {
            let id = format!("trial{}/file{}.wav", i / 7, i % 7);
            pairs.push(Pair {
                id: id.clone(), reference_sha256: "a".repeat(64),
                estimate_sha256: format!("{i:064x}"), channels: 2,
                samples_per_channel: 48000, ratings: 42,
                mos: if i % 2 == 0 { 10. } else { 90. },
            });
            // The arithmetic mean reverses this ranking.
            rows.push(Row { id, distances: if i % 2 == 0 { [0., 4.] } else { [2.5, 2.5] } });
        }
        rows.reverse();
        (
            Manifest { version: VERSION.into(), sample_rate: 48000, pairs },
            Scores {
                version: VERSION.into(), manifest_sha256: "a".repeat(64),
                profile: "google".into(), device: None, rows,
            },
        )
    }

    // The independent predictions are frozen in docs/publication/predictions.md.
    #[test]
    fn c4_3_distinguishes_paper_l2_from_the_study_reduction() {
        let (manifest, mut scores) = control();
        // control() reverses the score rows. The reader restores manifest order.
        for (row, channels) in scores
            .rows
            .iter_mut()
            .rev()
            .zip([[3., 4.], [4., 3.], [3., 3.]])
        {
            row.distances = channels;
        }
        let rows = validated(&manifest, &"a".repeat(64), &scores).unwrap();
        let paper_l2 = 5.0; // 3² + 4² = 25
        let study_rms = 12.5_f64.sqrt();
        let arithmetic_mean = 3.5;
        assert_eq!(rows[0].channels, [3., 4.]);
        assert_eq!(rows[1].channels, [4., 3.]);
        for row in &rows[..2] {
            assert_eq!(row.rms, study_rms);
            assert_ne!(row.rms, paper_l2);
            assert_ne!(row.rms, arithmetic_mean);
        }
        assert_eq!(rows[2].rms, 3.0); // Duplicating mono preserves RMS.
    }

    #[test]
    fn stereo_rounding_can_change_a_tie_before_ranking() {
        let (manifest, mut scores) = control();
        let unit = 1.0 / f64::from(1_u32 << 28);
        let pairs = [[1., 6. * unit], [1., 7. * unit], [1., 1.]];
        for (row, pair) in scores.rows.iter_mut().rev().zip(pairs) {
            row.distances = pair;
        }
        let rows = validated(&manifest, &"a".repeat(64), &scores).unwrap();
        let rms = [rows[0].rms, rows[1].rms, rows[2].rms];
        let l2 = pairs.map(|[a, b]| (a * a + b * b).sqrt());
        assert_eq!(l2[0], l2[1]);
        assert_eq!(rms[0].next_up(), rms[1]);
        assert_eq!(centered_ranks(&l2), [-0.5, -0.5, 1.]);
        assert_eq!(centered_ranks(&rms), [-1., 0., 1.]);
    }

    // For these triples, use integer pairwise differences independently of
    // the reader's centered floating-point ranks. The common factor n cancels.
    fn positive_correlation_squared(x: [i64; 3], y: [i64; 3]) -> (i64, i64) {
        let (mut xx, mut xy, mut yy) = (0, 0, 0);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let (dx, dy) = (x[i] - x[j], y[i] - y[j]);
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
        assert!(xy > 0);
        (xy * xy, xx * yy)
    }

    #[test]
    fn e1_e2_ties_distinguish_midrank_correlation_from_equation_two() {
        let x = [1., 1., 2.];
        let y = [1., 2., 3.];
        assert_eq!(centered_ranks(&x), [-0.5, -0.5, 1.0]);
        assert_eq!(centered_ranks(&y), [-1.0, 0.0, 1.0]);
        // The average ranks differ by (1/2, -1/2, 0). The shortcut gives 7/8.
        let shortcut = 1.0 - 6.0 * 0.5 / (3.0 * (9.0 - 1.0));
        assert_eq!(shortcut, 7.0 / 8.0);
        // Twice the independently assigned midranks give rho² = 3/4 exactly.
        let (num, den) = positive_correlation_squared([3, 3, 6], [2, 4, 6]);
        assert_eq!(4 * num, 3 * den);

        // Keep the exact reader operation order as a separate regression.
        let observed = spearman(&x, &y).unwrap();
        assert_eq!(observed, 1.5 / 3.0_f64.sqrt());
        assert_ne!(observed, shortcut);
        // The two adjacent binary64 values bracketing the positive root
        // include both operation orders and exclude the no-ties shortcut.
        let lower = 3.0_f64.sqrt() / 2.0;
        let upper = lower.next_up();
        assert!(lower * lower < 0.75 && upper * upper > 0.75);
        assert!((lower..=upper).contains(&observed));
        assert!(!(lower..=upper).contains(&shortcut));
    }

    #[test]
    fn e1_e2_unequal_gaps_preserve_ranks_but_change_pearson() {
        let (num, den) = positive_correlation_squared([1, 2, 3], [1, 4, 9]);
        assert_eq!(49 * num, 48 * den);
        let x = [1., 2., 3.];
        assert_eq!(spearman(&x, &[1., 4., 9.]).unwrap(), 1.0);
        // Swapping the last two observations gives squared rank gaps 0, 1, 1.
        assert_eq!(spearman(&x, &[1., 9., 4.]).unwrap(), 0.5);
    }

    #[test]
    fn joins_by_id_and_uses_stereo_rms() {
        let (manifest, scores) = control();
        let report = evaluate(manifest, &"a".repeat(64), scores).unwrap();
        assert_eq!(report["spearman_signed"], -1.0);
        assert_eq!(report["spearman_abs"], 1.0);
    }

    #[test]
    fn ranks_the_whole_study_once() {
        let (mut manifest, mut scores) = control();
        scores.rows.reverse();
        for (i, (pair, row)) in manifest.pairs.iter_mut().zip(&mut scores.rows).enumerate() {
            row.distances = [i as f64; 2];
            pair.mos = (7 * (i / 7) + 6 - i % 7) as f64 / 3.0;
        }
        // Inside every trial the ranking reverses, but across trials it increases.
        // Squared rank displacements sum to 112 per trial, with no ties.
        let expected = 1.0 - 6.0 * 30.0 * 112.0 / (210.0 * (210.0 * 210.0 - 1.0));
        let report = evaluate(manifest, &"a".repeat(64), scores).unwrap();
        assert!((report["spearman_signed"].as_f64().unwrap() - expected).abs() < 1e-15);
    }

    #[test]
    fn rejects_bad_keys_incomplete_trials_and_stale_or_invalid_scores() {
        for fault in 0..9 {
            let (mut manifest, mut scores) = control();
            match fault {
                0 => { scores.rows.pop(); }
                1 => scores.rows[0].id = scores.rows[1].id.clone(),
                2 => scores.rows[0].distances[0] = f64::NAN,
                3 => scores.manifest_sha256 = "b".repeat(64),
                4 => manifest.pairs[0].id = manifest.pairs[1].id.clone(),
                5 => scores.rows[0].id = "unknown/file.wav".into(),
                8 => manifest.pairs[0].ratings = 26,
                _ => {
                    let id = if fault == 6 { "extra/name.wav" } else { "trial0/reference.wav" };
                    manifest.pairs[0].id = id.into();
                    scores.rows[209].id = id.into();
                }
            }
            assert!(evaluate(manifest, &"a".repeat(64), scores).is_err(), "fault {fault}");
        }
        assert!(serde_json::from_str::<Row>(r#"{"id":"bad","distances":[1]}"#).is_err());
    }
}
