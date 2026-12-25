//! Run from the repository root on a staged Linux worker.

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, ExitStatus};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug)]
struct Failure(u8, String);

impl<T: std::fmt::Display> From<T> for Failure {
    fn from(error: T) -> Self {
        Self(1, error.to_string())
    }
}

type Result<T = ()> = std::result::Result<T, Failure>;

fn main() -> ExitCode {
    match run_in_scratch() {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure(code, message)) => {
            eprintln!("{message}");
            ExitCode::from(code)
        }
    }
}

struct ScratchDir(Option<PathBuf>);

impl ScratchDir {
    fn create(path: PathBuf) -> Result<Self> {
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(Some(path)))
    }

    fn path(&self) -> &Path {
        self.0.as_deref().expect("scratch dir already removed")
    }

    fn remove(mut self) -> Result {
        if let Some(path) = self.0.take() {
            fs::remove_dir_all(path)?;
        }
        Ok(())
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

fn run_in_scratch() -> Result {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch =
        ScratchDir::create(env::temp_dir().join(format!("lean-{}-{nonce}", process::id())))?;
    let result = check(scratch.path());
    scratch.remove()?;
    result
}

fn status_of(cmd: &mut Command) -> Result<ExitStatus> {
    cmd.status().map_err(|error| {
        let code = match error.kind() {
            io::ErrorKind::NotFound => 127,
            io::ErrorKind::PermissionDenied => 126,
            _ => 1,
        };
        Failure(code, format!("{cmd:?}: {error}"))
    })
}

fn require_success(status: ExitStatus, command: &str) -> Result {
    if status.success() {
        return Ok(());
    }
    let code = status
        .code()
        .unwrap_or_else(|| status.signal().map_or(1, |signal| 128 + signal));
    Err(Failure(code as u8, format!("{command}: {status}")))
}

fn run(cmd: &mut Command) -> Result {
    require_success(status_of(cmd)?, &format!("{cmd:?}"))
}

// Merge both streams into a per-sandbox log so concurrent workers never interleave output.
fn run_logged(cmd: &mut Command, log_path: &Path, desc: &str) -> Result<(ExitStatus, String)> {
    let file = File::create(log_path)?;
    cmd.stdout(file.try_clone()?).stderr(file);
    let started = Instant::now();
    let status = status_of(cmd)?;
    eprintln!("{desc} took {:.1}s", started.elapsed().as_secs_f64());
    let output = fs::read_to_string(log_path)?;
    if status.success() {
        Ok((status, output))
    } else {
        Ok((status, format!("=== {desc} ({status}) ===\n{output}")))
    }
}

fn emit_log(io_lock: &Mutex<()>, text: &str) {
    let _guard = io_lock.lock().unwrap_or_else(|e| e.into_inner());
    let _ = io::stdout().write_all(text.as_bytes());
    if !text.is_empty() && !text.ends_with('\n') {
        let _ = io::stdout().write_all(b"\n");
    }
    let _ = io::stdout().flush();
}

fn sandbox_label(sandbox: &Path) -> &str {
    sandbox
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<sandbox>")
}

fn with_sandbox<F>(sandbox: &str, f: F) -> Result
where
    F: FnOnce() -> Result,
{
    f().map_err(|Failure(code, message)| Failure(code, format!("{sandbox}: {message}")))
}

fn run_lake_ok(
    sandbox: &Path,
    tmp: &Path,
    args: &[&str],
    log_name: &str,
    io_lock: &Mutex<()>,
) -> Result<String> {
    let log_path = sandbox.join(log_name);
    let desc = format!("lake {}", args.join(" "));
    let log_desc = format!("[{}] {desc}", sandbox_label(sandbox));
    let mut cmd = Command::new("lake");
    cmd.current_dir(sandbox).env("TMPDIR", tmp).args(args);
    let (status, output) = run_logged(&mut cmd, &log_path, &log_desc)?;
    if !status.success() {
        emit_log(io_lock, &output);
    }
    require_success(status, &desc)?;
    Ok(output)
}

fn replay(sandbox: &Path, tmp: &Path, check_kernels: &Path, io_lock: &Mutex<()>) -> Result {
    run_lake_ok(sandbox, tmp, &["check"], "check.log", io_lock)?;
    compare_and_audit(sandbox, tmp, check_kernels, io_lock)
}

fn compare_and_audit(sandbox: &Path, tmp: &Path, check_kernels: &Path, io_lock: &Mutex<()>) -> Result {
    let paranoid_log = run_lake_ok(
        sandbox,
        tmp,
        &["comparator", "--paranoid"],
        "paranoid.log",
        io_lock,
    )?;
    let kernel_log = sandbox.join("kernels.log");
    let mut cmd = Command::new(check_kernels);
    cmd.current_dir(sandbox).arg("paranoid.log");
    let log_desc = format!("[{}] check_kernels", sandbox_label(sandbox));
    let (status, kernel_out) = run_logged(&mut cmd, &kernel_log, &log_desc)?;
    if !status.success() {
        emit_log(io_lock, &paranoid_log);
        emit_log(io_lock, &kernel_out);
    }
    require_success(status, "check_kernels")?;
    if sandbox_label(sandbox).starts_with("weaker-") {
        eprintln!("[{}] matching challenge accepted by six kernels", sandbox_label(sandbox));
    } else {
        emit_log(io_lock, &paranoid_log);
    }
    Ok(())
}

fn reject(
    sandbox: &Path,
    tmp: &Path,
    action: &str,
    expected: &str,
    io_lock: &Mutex<()>,
) -> Result {
    let started = Instant::now();
    let path = sandbox.join("rejection.log");
    let log = File::create(&path)?;
    let status = status_of(
        Command::new("lake")
            .current_dir(sandbox)
            .env("TMPDIR", tmp)
            .arg(action)
            .stdout(log.try_clone()?)
            .stderr(log),
    )?;
    eprintln!("[{}] reject {action} took {:.1}s", sandbox_label(sandbox), started.elapsed().as_secs_f64());
    let output = fs::read_to_string(path)?;
    emit_log(io_lock, &rejection_block(sandbox, action, status, &output));
    require_rejection(status, action, &output, expected)
}

// Progress lines from other workers interleave on stderr, so each block names its sandbox.
fn rejection_block(sandbox: &Path, action: &str, status: ExitStatus, output: &str) -> String {
    format!(
        "=== [{}] lake {action} (expected rejection, {status}) ===\n{output}",
        sandbox_label(sandbox)
    )
}

fn require_rejection(status: ExitStatus, action: &str, output: &str, expected: &str) -> Result {
    if status.code() != Some(1) || !output.contains(expected) {
        return Err(
            format!("lake {action}: expected exit 1 and {expected:?}, got {status}").into(),
        );
    }
    // For the fourth axiom, require a kernel-accepted export before policy rejection.
    if action == "check"
        && !output
            .split('\n')
            .any(|s| s == "Lean default kernel accepts the solution")
    {
        return Err("missing default kernel acceptance".into());
    }
    Ok(())
}

fn statement_mismatch(name: &str) -> String {
    format!("theorem statement do not match: 'VerifyZimtohrli.{name}'")
}

const TOTAL_PHASES: u64 = WEAKENINGS.len() as u64 + 4;

fn progress(io_lock: &Mutex<()>, start: Instant, done: u64, phase: &str) {
    let clock = |s: u64| format!("{}m{:02}s", s / 60, s % 60);
    let elapsed = start.elapsed().as_secs();
    let eta = (elapsed * (TOTAL_PHASES - done))
        .checked_div(done)
        .map(clock)
        .unwrap_or("unknown".into());
    let _guard = io_lock.lock().unwrap_or_else(|e| e.into_inner());
    eprintln!(
        "Lean {done}/{TOTAL_PHASES} complete | {phase} | elapsed {} | ETA {eta}",
        clock(elapsed)
    );
}

fn replace_once(source: &str, old: &str, new: &str) -> Result<String> {
    let (before, after) = source
        .split_once(old)
        .ok_or_else(|| format!("missing {old:?}"))?;
    if after.contains(old) {
        return Err(format!("ambiguous mutation of {old:?}").into());
    }
    Ok(format!("{before}{new}{after}"))
}

const SOURCE: &str = "VerifyZimtohrli.lean";
const THEOREM: &str = "\ntheorem diagonal_priority (d r e : Nat)";

const STAGE_FILES: [&str; 7] = [
    "lean-toolchain",
    "lakefile.toml",
    "lake-manifest.json",
    "comparator.json",
    "Challenge.lean",
    "PaperChannels.lean",
    SOURCE,
];

// Each extra hypothesis narrows the claim while leaving the proof valid.
const WEAKENINGS: &[(&str, &str, &str)] = &[
    ("nsim_rounding_threshold", "(_nonempty : 0 < low + same)", " (_no_tie : low ≠ same)"),
    ("polarity_energy", "(signal : X)", " (_mono : re signal = im signal)"),
    ("diagonal_priority", THEOREM, " (_same : r = e)"),
    // `a` and `b` are fixed throughout the induction on the first route.
    (
        "route_unique",
        "\ntheorem route_unique {c : Grid} {a b i j x y : Nat} {ps : List (Nat × Nat)}\n    (p : Route c a b i j ps x y)",
        " (_square : a = b)",
    ),
    (
        "runWalk_spec",
        "\ntheorem runWalk_spec (c : Grid) (a b : Nat)",
        " (_square : a = b)",
    ),
    // The bundle below assumes this bound, which the lemma alone must not.
    (
        "forward_walk_incomplete_endpoint",
        "\ntheorem forward_walk_incomplete_endpoint (diagWeight axialWeight : Nat)",
        " (_near : axialWeight < 2 * diagWeight)",
    ),
    (
        "forward_walk_incomplete_and_suboptimal",
        "\ntheorem forward_walk_incomplete_and_suboptimal (diagWeight axialWeight : Nat)",
        " (_unit : diagWeight = axialWeight)",
    ),
    (
        "axial_priority",
        "\ntheorem axial_priority (d r : Nat)",
        " (_zero : r = 0)",
    ),
    (
        "choose_spec",
        "\ntheorem choose_spec (d r e : Nat)",
        " (_same : r = e)",
    ),
    (
        "preferred_unique",
        "\ntheorem preferred_unique {d r e : Nat} {m n : Move}",
        " (_same : r = e)",
    ),
    (
        "interior_step",
        "\ntheorem interior_step (c : Grid) {a b i j : Nat}",
        " (_square : a = b)",
    ),
    (
        "step_unique",
        "\ntheorem step_unique {c : Grid} {a b i j k l u v : Nat}",
        " (_square : a = b)",
    ),
    (
        "step_bounds",
        "\ntheorem step_bounds {c : Grid} {a b i j k l : Nat}",
        " (_square : a = b)",
    ),
    (
        "walk_bounds",
        "\ntheorem walk_bounds {c : Grid} {a b i j x y n : Nat}",
        " (_square : a = b)",
    ),
    (
        "walk_exists",
        "\ntheorem walk_exists (c : Grid) (a b fuel : Nat)",
        " (_square : a = b)",
    ),
    (
        "from_origin",
        "\ntheorem from_origin (c : Grid) (a b : Nat)",
        " (_square : a = b)",
    ),
    (
        "route_walk",
        "\ntheorem route_walk {c : Grid} {a b i j x y : Nat} {ps : List (Nat × Nat)}",
        " (_square : a = b)",
    ),
    (
        "runWalk_route",
        "\ntheorem runWalk_route (c : Grid) (a b fuel : Nat)",
        " (_square : a = b)",
    ),
    (
        "zero_fuel_rejected",
        "\ntheorem zero_fuel_rejected (c : Grid) {a b i j : Nat}",
        " (_square : a = b)",
    ),
    (
        "fuel_required",
        "\ntheorem fuel_required",
        " (_false : False)",
    ),
    (
        "tie_mutation",
        "\ntheorem tie_mutation",
        " (_false : False)",
    ),
    (
        "forced_tail_rejected",
        "\ntheorem forced_tail_rejected (c : Grid)",
        " (_zero : c 0 0 = 0)",
    ),
    (
        "jasa_and_unit_interval_claims",
        "(hf : f1 < f2)",
        " (_zero_f1 : f1 = 0)",
    ),
    (
        "metric_rank_prefix_bound",
        "\ntheorem metric_rank_prefix_bound (counts : List Nat)",
        " (_single_rank : counts.length = 1)",
    ),
    (
        "metric_state_checked_addition_contract",
        "\ntheorem metric_state_checked_addition_contract (cur inc s1 t1 s2 t2 : Nat)",
        " (_same_inc : cur = inc)",
    ),
    (
        "mutual_zero_substitution",
        "(ba : d b a = 0)",
        " (_sym : ∀ x y, d x y = d y x)",
    ),
    (
        "ranking_cycle_obstruction",
        "(lt : S → S → Prop)",
        " (_total : ∀ x y, x = y ∨ lt x y ∨ lt y x)",
    ),
    (
        "backward_minimum",
        "\ntheorem backward_minimum (g : Grid) (d w s : Nat)",
        " (_unit : d = w)",
    ),
    (
        "transpose_law",
        "\ntheorem transpose_law (g : Grid) (a b : Nat)",
        " (_square : a = b)",
    ),
    (
        "stability_gap",
        "\ntheorem stability_gap (g other : Grid) (a b eps : Nat)",
        " (_equal_grids : g = other)",
    ),
    (
        "rolling_refinement",
        "\ntheorem rolling_refinement (g : Grid) (d w s : Nat)",
        " (_free : w = 0)",
    ),
    (
        "triangle_violation",
        "\ntheorem triangle_violation {R : Type} [OfNat R 0] [OfNat R 1] [Add R] [LT R]\n    (score : Nat → Nat → Nat → Nat → Nat → R) (finish : R → R)",
        " (_constant : ∀ z, finish z = 0)",
    ),
    (
        "resonator_bounds",
        "\ntheorem resonator_bounds (u v : Nat → Int) (n : Nat)",
        " (_same_input : u = v)",
    ),
    (
        "causal_suffix",
        "\ntheorem causal_suffix {R P : Type} [OfNat R 0] [Sub R] [Div R]\n    (start : Nat) (evaluate : (Fin (start + 32) → R) → P → R) (peak : (Nat → R) → P)\n    (x : R → Nat → R) (near : R → Prop)",
        " (_origin : start = 0)",
    ),
    (
        "product_and_step",
        "\ntheorem product_and_step (m k n l count : Nat)",
        " (_one_product : count = 1)",
    ),
    (
        "finite_candidates",
        "\ntheorem finite_candidates (p r e x d w cap : Nat)",
        " (_zero_local : x = 0)",
    ),
];

// Each group shares one sandbox and one six-kernel run. No proof in a group's module uses
// another weakened theorem, so every proof still fits. We reject each member alone.
const GROUPS: &[&[&str]] = &[
    &[
        "nsim_rounding_threshold",
        "polarity_energy",
        "mutual_zero_substitution",
        "ranking_cycle_obstruction",
        "diagonal_priority",
        "forward_walk_incomplete_and_suboptimal",
        "jasa_and_unit_interval_claims",
        "metric_rank_prefix_bound",
        "metric_state_checked_addition_contract",
        "axial_priority",
        "from_origin",
        "route_unique",
        "runWalk_spec",
        "zero_fuel_rejected",
        "fuel_required",
        "tie_mutation",
        "forced_tail_rejected",
    ],
    &["route_walk", "runWalk_route"],
    &["walk_bounds", "walk_exists"],
    &["interior_step", "step_unique", "step_bounds"],
    &["choose_spec", "preferred_unique"],
    &["forward_walk_incomplete_endpoint"],
    // These come after the alignment extensions and need only their own definitions.
    &[
        "backward_minimum",
        "transpose_law",
        "stability_gap",
        "rolling_refinement",
        "triangle_violation",
        "resonator_bounds",
        "causal_suffix",
        "product_and_step",
        "finite_candidates",
    ],
];

fn weaker(source: &str, anchor: &str, hypothesis: &str) -> Result<String> {
    replace_once(source, anchor, &format!("{anchor}{hypothesis}"))
}

// Another proof that names a member would rest on its weakened form. The kernels would
// still accept it, but we could no longer say each weakening stands on its own.
// Identifiers inside comments also count, which errs towards refusing the group.
// An attribute such as `@[simp]` lets a tactic use a member without naming it. Our models
// have none, so we refuse one anywhere in the module.
fn require_independent(module: &str, names: &[&str]) -> Result {
    if module.contains("@[") {
        return Err("an attribute in the group's module could expose a member to a tactic".into());
    }
    let ident = |c: char| c.is_alphanumeric() || matches!(c, '_' | '\'' | '!' | '?');
    for &name in names {
        let own = [format!("theorem {name}"), format!("#print axioms {name}")];
        for (at, _) in module.match_indices(name) {
            let (before, after) = (&module[..at], &module[at + name.len()..]);
            if before.ends_with(ident) || after.starts_with(ident) {
                continue;
            }
            if !own.iter().any(|own| module[..at + name.len()].ends_with(own.as_str())) {
                return Err(format!("another declaration in the group's module uses {name}").into());
            }
        }
    }
    Ok(())
}

// Weaken every listed theorem except `kept`.
fn weaken_group(source: &str, names: &[&str], kept: Option<&str>) -> Result<String> {
    let mut changed = source.to_owned();
    for &name in names.iter().filter(|&&name| Some(name) != kept) {
        let &(_, anchor, hypothesis) = WEAKENINGS
            .iter()
            .find(|(known, _, _)| *known == name)
            .ok_or_else(|| format!("no weakening for {name}"))?;
        changed = weaker(&changed, anchor, hypothesis)?;
    }
    Ok(changed)
}

fn changed_selector(source: &str) -> Result<String> {
    // Keep the diagonal theorem and exhibit the new winner on (3, 2, 1).
    let (prefix, _) = source
        .split_once("\ntheorem axial_priority ")
        .ok_or("missing axial_priority")?;
    let mut changed = replace_once(
        prefix,
        "if estimate < reference then .estimate else .reference",
        ".reference",
    )?;
    changed.push_str("\nexample : choose 3 2 1 = .reference := by decide\nend VerifyZimtohrli\n");
    Ok(changed)
}

// Keep the provable mutations of one group per clean sandbox. The original and restored
// runs check the full modules. For each negative control we trim both files
// independently to avoid compiling unrelated proofs once per group. The new
// statements use only Move through pathCost and their own definitions.
fn control_module(source: &str, names: &[&str]) -> Result<String> {
    let (original, additions) = source
        .split_once("\ndef adjacentCell ")
        .ok_or("missing alignment extensions")?;
    let anchors: Vec<_> = names.iter().map(|name| format!("\ntheorem {name} ")).collect();
    let in_original = anchors.iter().filter(|anchor| original.contains(*anchor)).count();
    if in_original > 0 {
        if in_original != names.len() {
            return Err(format!("group spans both theorem families: {names:?}").into());
        }
        // Later theorems call earlier ones by position, so a weakened control stops
        // at the first theorem after its targets and the selector theorem.
        let mut last = 0;
        for needle in anchors.iter().map(String::as_str).chain([THEOREM]) {
            let at = original.find(needle).ok_or_else(|| format!("missing {needle:?}"))?;
            last = last.max(at + needle.len());
        }
        let end = original[last..]
            .find("\ntheorem ")
            .map_or(original.len(), |at| last + at);
        return Ok(format!("{}\nend VerifyZimtohrli\n", &original[..end]));
    }
    let start = source.find("\ninductive Move ").ok_or("missing Move")?;
    let stop = source
        .find("\n-- Endpoint incompleteness")
        .ok_or("missing path boundary")?;
    let (definitions, _) = additions
        .split_once("\ntheorem backward_minimum ")
        .ok_or("missing first extended theorem")?;
    let core = source.get(start..stop).ok_or("reversed core delimiters")?;
    let mut module = format!("import Std\nnamespace VerifyZimtohrli\n{core}\ndef adjacentCell {definitions}\n");
    for anchor in &anchors {
        let (_, rest) = additions
            .split_once(anchor.as_str())
            .ok_or("missing mutation target")?;
        let end = ["\ntheorem ", "\nset_option ", "\n#print ", "\nend VerifyZimtohrli"]
            .iter()
            .filter_map(|needle| rest.find(needle))
            .min()
            .ok_or("unterminated mutation target")?;
        let proof = &rest[..end];
        module.push_str(&format!("set_option exponentiation.threshold 1024 in{anchor}{proof}\n"));
    }
    module.push_str("end VerifyZimtohrli\n");
    Ok(module)
}

fn control_config(config: &str, changed: &str) -> Result<String> {
    let (head, fields) = config
        .split_once("\"theorem_names\": [")
        .ok_or("missing theorem inventory")?;
    let (_, tail) = fields
        .split_once(']')
        .ok_or("unterminated theorem inventory")?;
    let mut targets = Vec::new();
    for &(name, _, _) in WEAKENINGS {
        let key = format!("\"VerifyZimtohrli.{name}\"");
        if !config.contains(&key) {
            return Err(format!("missing {key}").into());
        }
        if changed.contains(&format!("theorem {name} ")) {
            targets.push(key);
        }
    }
    if !targets.iter().any(|k| k == "\"VerifyZimtohrli.diagonal_priority\"") {
        return Err("missing selector target".into());
    }
    Ok(format!(
        "{head}\"theorem_names\": [{}]{tail}",
        targets.join(", ")
    ))
}

// The trimmed challenge decides which theorems we compare. The solution can
// hold more: the changed selector keeps every theorem before the axial one.
fn control_challenge(challenge: &str, config: &str, names: &[&str]) -> Result<(String, String)> {
    let independent = control_module(challenge, names)?;
    let selected = control_config(config, &independent)?;
    Ok((independent, selected))
}

fn write_control(
    sandbox: &Path,
    check_axioms: &Path,
    names: &[&str],
    altered: &str,
) -> Result {
    let challenge = sandbox.join("Challenge.lean");
    let config = sandbox.join("comparator.json");
    let (independent, selected) = control_challenge(
        &fs::read_to_string(&challenge)?,
        &fs::read_to_string(&config)?,
        names,
    )?;
    for name in names {
        if !selected.contains(&format!("\"VerifyZimtohrli.{name}\"")) {
            return Err(format!("missing control for {name}").into());
        }
    }
    fs::write(challenge, independent)?;
    fs::write(&config, selected)?;
    run(Command::new(check_axioms).arg("--check-config").arg(config))?;
    fs::write(sandbox.join(SOURCE), altered)?;
    Ok(())
}

fn extra_axiom(source: &str) -> Result<String> {
    let changed = replace_once(source, THEOREM, &format!("\naxiom fourth : False{THEOREM}"))?;
    replace_once(
        &changed,
        "\n  simp [choose, Nat.not_lt.mpr hr, Nat.not_lt.mpr he]\n",
        "\n  exact False.elim fourth\n",
    )
}

fn worker_count(task_count: usize, available: usize, override_jobs: Option<&str>) -> Result<usize> {
    let requested = match override_jobs.filter(|s| !s.trim().is_empty()) {
        Some(raw) => raw
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("invalid CHECK_STATEMENT_JOBS={raw:?}"))?,
        None => available.clamp(1, 4),
    };
    Ok(requested.min(task_count.max(1)))
}

fn run_tasks<T, F>(tasks: &[T], workers: usize, run_one: F) -> Result
where
    T: Sync,
    F: Fn(&T) -> Result + Sync,
{
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<Failure>> = Mutex::new(None);
    let pool_size = workers.max(1).min(tasks.len().max(1));

    thread::scope(|scope| {
        for _ in 0..pool_size {
            scope.spawn(|| {
                while !failed.load(Ordering::Acquire) {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(task) = tasks.get(idx) else {
                        break;
                    };
                    if let Err(err) = run_one(task) {
                        failed.store(true, Ordering::Release);
                        let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if slot.is_none() {
                            *slot = Some(err);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

fn stage_sandbox(root: &Path, work: &Path, slug: &str) -> Result<(PathBuf, PathBuf)> {
    let started = Instant::now();
    let sandbox = work.join(slug);
    let tmp = work.join(format!("{slug}.tmp"));
    fs::DirBuilder::new().mode(0o700).create(&sandbox)?;
    fs::DirBuilder::new().mode(0o700).create(&tmp)?;
    // Stage only the model and the independent challenge. Never copy a Lake cache.
    for file in STAGE_FILES {
        fs::copy(root.join(file), sandbox.join(file))?;
    }
    eprintln!("[{slug}] staged in {}ms", started.elapsed().as_millis());
    Ok((sandbox, tmp))
}

enum Task {
    ExtraAxiomThenRestore,
    Original,
    Weaker {
        slug: String,
        names: &'static [&'static str],
    },
    ChangedSelector,
}

impl Task {
    fn sandbox_name(&self) -> &str {
        match self {
            Task::ExtraAxiomThenRestore => "extra-axiom-restore",
            Task::Original => "original",
            Task::Weaker { slug, .. } => slug.as_str(),
            Task::ChangedSelector => "changed-selector",
        }
    }
}

fn groups_cover_weakenings(groups: &[&[&str]]) -> bool {
    let mut grouped = groups.concat();
    let mut wanted: Vec<_> = WEAKENINGS.iter().map(|&(name, _, _)| name).collect();
    grouped.sort();
    wanted.sort();
    grouped == wanted
}

fn check(work: &Path) -> Result {
    // The phase count alone would accept one theorem twice in place of another.
    if !groups_cover_weakenings(GROUPS) {
        return Err("GROUPS must hold every weakened theorem exactly once".into());
    }
    let bwrap = env::var_os("COMPARATOR_BWRAP")
        .filter(|s| !s.is_empty())
        .ok_or("COMPARATOR_BWRAP is unset or empty")?;
    run(Command::new(bwrap).args(["--unshare-user", "--ro-bind", "/", "/", "/usr/bin/true"]))?;

    let root = env::current_dir()?;
    let check_axioms = env::current_exe()?.with_file_name("check_axioms");
    let check_kernels = env::current_exe()?.with_file_name("check_kernels");

    // Stage the initial original sandbox first so we validate comparator.json before fanning out.
    let (original_sandbox, original_tmp) = stage_sandbox(&root, work, "original")
        .map_err(|Failure(code, message)| Failure(code, format!("original: {message}")))?;
    // The axiom checker also reads both repository configs relative to the root.
    run(Command::new(&check_axioms)
        .arg("--check-config")
        .arg(original_sandbox.join("comparator.json")))?;

    let source = fs::read_to_string(original_sandbox.join(SOURCE))?;

    // Longest first: these three run `lake check` on the whole model, and the extra axiom
    // runs it twice in one sandbox. The short weakenings then fill the idle workers.
    let mut tasks = Vec::with_capacity(GROUPS.len() + 3);
    tasks.push(Task::ExtraAxiomThenRestore);
    tasks.push(Task::Original);
    tasks.push(Task::ChangedSelector);
    for &names in GROUPS {
        tasks.push(Task::Weaker {
            slug: format!("weaker-{}", names[0]),
            names,
        });
    }

    let available = thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1);
    let override_jobs = env::var("CHECK_STATEMENT_JOBS").ok();
    let workers = worker_count(tasks.len(), available, override_jobs.as_deref())?;

    let start = Instant::now();
    let io_lock = Mutex::new(());
    let done = AtomicU64::new(0);
    progress(
        &io_lock,
        start,
        0,
        &format!("starting {workers} clean sandboxes"),
    );

    run_tasks(&tasks, workers, |task| {
        let sandbox_name = task.sandbox_name();
        with_sandbox(sandbox_name, || match task {
            Task::Original => {
                replay(&original_sandbox, &original_tmp, &check_kernels, &io_lock)?;
                let n = done.fetch_add(1, Ordering::AcqRel) + 1;
                progress(&io_lock, start, n, "original statement");
                Ok(())
            }
            Task::Weaker { slug, names } => {
                let (sandbox, tmp) = stage_sandbox(&root, work, slug)?;
                let module = control_module(&source, names)?;
                require_independent(&module, names)?;
                let changed = weaken_group(&module, names, None)?;
                write_control(&sandbox, &check_axioms, names, &changed)?;

                // Check the selected proofs and their dependencies, including the
                // weakened targets, without exporting all of Std for every group.
                // Only the challenge changes between acceptance and each rejection.
                let challenge = sandbox.join("Challenge.lean");
                let original = fs::read_to_string(&challenge)?;
                require_independent(&original, names)?;
                fs::write(&challenge, weaken_group(&original, names, None)?)?;
                compare_and_audit(&sandbox, &tmp, &check_kernels, &io_lock)?;
                // Restore one statement at a time. The others still match, so only
                // the named theorem can cause its rejection.
                for &name in *names {
                    let restored = weaken_group(&original, names, Some(name))?;
                    fs::write(&challenge, &restored)?;
                    if fs::read_to_string(&challenge)? != restored
                        || fs::read_to_string(sandbox.join(SOURCE))? != changed
                    {
                        return Err("control sources changed before comparison".into());
                    }
                    reject(
                        &sandbox,
                        &tmp,
                        "comparator",
                        &statement_mismatch(name),
                        &io_lock,
                    )?;
                    let n = done.fetch_add(1, Ordering::AcqRel) + 1;
                    progress(&io_lock, start, n, &format!("weaker {name}"));
                }
                Ok(())
            }
            Task::ChangedSelector => {
                let (sandbox, tmp) = stage_sandbox(&root, work, sandbox_name)?;
                let changed = changed_selector(&source)?;
                write_control(&sandbox, &check_axioms, &["diagonal_priority"], &changed)?;
                run_lake_ok(&sandbox, &tmp, &["check"], "check.log", &io_lock)?;
                reject(
                    &sandbox,
                    &tmp,
                    "comparator",
                    "Const does not match between challenge and target 'VerifyZimtohrli.choose'",
                    &io_lock,
                )?;
                let n = done.fetch_add(1, Ordering::AcqRel) + 1;
                progress(&io_lock, start, n, "changed selector");
                Ok(())
            }
            Task::ExtraAxiomThenRestore => {
                let (sandbox, tmp) = stage_sandbox(&root, work, sandbox_name)?;
                let target = sandbox.join(SOURCE);
                fs::write(&target, extra_axiom(&source)?)?;
                reject(
                    &sandbox,
                    &tmp,
                    "check",
                    "Axiom 'VerifyZimtohrli.fourth' is not permitted",
                    &io_lock,
                )?;
                reject(
                    &sandbox,
                    &tmp,
                    "comparator",
                    "VerifyZimtohrli.fourth",
                    &io_lock,
                )?;
                let n = done.fetch_add(1, Ordering::AcqRel) + 1;
                progress(&io_lock, start, n, "extra axiom");

                fs::write(&target, &source)?;
                replay(&sandbox, &tmp, &check_kernels, &io_lock)?;
                let n = done.fetch_add(1, Ordering::AcqRel) + 1;
                progress(&io_lock, start, n, "restore and recheck");
                Ok(())
            }
        })
    })?;

    let finished = done.load(Ordering::Acquire);
    if finished != TOTAL_PHASES {
        return Err(format!("expected {TOTAL_PHASES} completed Lean phases, got {finished}").into());
    }
    progress(&io_lock, start, TOTAL_PHASES, "verified");
    println!(
        "Rejected {} weaker claims, changed selector and fourth axiom, then rechecked the original.",
        WEAKENINGS.len()
    );
    Ok(())
}

#[test]
fn independent_mutations() {
    let original = include_str!("../VerifyZimtohrli.lean");
    let changed = changed_selector(original).unwrap();
    let config = include_str!("../comparator.json");
    let (selector_challenge, selector) = control_challenge(
        include_str!("../Challenge.lean"),
        config,
        &["diagonal_priority"],
    )
    .unwrap();
    for &(name, _, _) in WEAKENINGS {
        if selector.contains(&format!("\"VerifyZimtohrli.{name}\"")) {
            let declaration = format!("theorem {name} ");
            assert!(selector_challenge.contains(&declaration), "challenge lacks {name}");
            assert!(changed.contains(&declaration), "changed selector lacks {name}");
        }
    }
    for &names in GROUPS {
        let module = control_module(original, names).unwrap();
        let challenge = control_module(include_str!("../Challenge.lean"), names).unwrap();
        let weak = weaken_group(&module, names, None).unwrap();
        let matched = weaken_group(&challenge, names, None).unwrap();
        assert_eq!(
            control_config(config, &challenge).unwrap(),
            control_config(config, &weak).unwrap()
        );
        let strip = |text: &str| {
            WEAKENINGS.iter().fold(text.to_owned(), |text, w| text.replace(w.2, ""))
        };
        assert_eq!(strip(&challenge), challenge);
        assert_eq!(strip(&matched), challenge);
        assert_eq!(strip(&weak), module);
        for &name in names {
            let &(_, anchor, hypothesis) = WEAKENINGS.iter().find(|w| w.0 == name).unwrap();
            // Each rejection differs from the accepted challenge in this statement alone.
            let restored = weaken_group(&challenge, names, Some(name)).unwrap();
            assert_ne!(restored, matched);
            assert_eq!(weaker(&restored, anchor, hypothesis).unwrap(), matched);
            assert_eq!(restored.matches(&format!("{anchor}{hypothesis}")).count(), 0);
            assert!(weak.contains(&format!("{anchor}{hypothesis}")));
            assert!(weaker(&original.repeat(2), anchor, hypothesis).is_err());
            assert!(module.contains(&format!("theorem {name} ")));
        }
    }
    assert!(control_module(original, &["diagonal_priority", "transpose_law"]).is_err());
    assert!(changed.contains("if reference < diagonal then\n    .reference\n"));
    assert!(changed.contains("example : choose 3 2 1 = .reference := by decide"));
    assert!(!changed.contains("theorem axial_priority"));
    let axiom = extra_axiom(original).unwrap();
    assert!(axiom.contains("axiom fourth : False\ntheorem diagonal_priority"));
    assert!(axiom.contains("choose d r e = .diagonal := by\n  exact False.elim fourth\n"));
    assert!(extra_axiom(&original.replace("  simp [choose,", "  simp only [choose,")).is_err());
}

#[test]
fn every_weakening_runs_in_exactly_one_group() {
    assert!(groups_cover_weakenings(GROUPS));
    // Planted mistakes: a dropped group and a repeated theorem must fail.
    assert!(!groups_cover_weakenings(&GROUPS[1..]));
    assert!(!groups_cover_weakenings(&[GROUPS, &[&["transpose_law"]]].concat()));
    // The same number of names, with one theorem replaced by a second copy of another.
    let swapped: Vec<_> = GROUPS[0]
        .iter()
        .map(|&name| if name == "tie_mutation" { "fuel_required" } else { name })
        .collect();
    assert_ne!(swapped, GROUPS[0]);
    assert!(!groups_cover_weakenings(&[&[swapped.as_slice()], &GROUPS[1..]].concat()));
}

// Comparator stops at its first mismatch, in the order of the configuration. If a second
// statement also differed, or Lake reused the challenge of the previous member, the log
// would name another theorem. If Lake reused the accepted challenge, it would exit 0.
#[test]
fn a_member_is_rejected_only_under_its_own_name() {
    let judge = |code: i32, named: &str, wanted: &str| {
        let output = format!("error: Challenge and solution {}\n", statement_mismatch(named));
        require_rejection(ExitStatus::from_raw(code << 8), "comparator", &output, &statement_mismatch(wanted))
    };
    for names in GROUPS {
        for wanted in *names {
            judge(1, wanted, wanted).unwrap();
            assert!(judge(0, wanted, wanted).is_err());
            for other in names.iter().filter(|other| *other != wanted) {
                assert!(judge(1, other, wanted).is_err(), "{other} passed for {wanted}");
            }
        }
    }
    let failed_build = "error: Lean exited with code 1";
    let wanted = statement_mismatch("transpose_law");
    assert!(require_rejection(ExitStatus::from_raw(1 << 8), "comparator", failed_build, &wanted).is_err());
}

// One theorem's declarations must not reach another's proof.
#[test]
fn no_proof_in_a_group_uses_another_member() {
    let sources = [include_str!("../VerifyZimtohrli.lean"), include_str!("../Challenge.lean")];
    for source in sources {
        for names in GROUPS {
            require_independent(&control_module(source, names).unwrap(), names).unwrap();
        }
        // Planted mistakes: each second proof calls the first theorem.
        for planted in [
            ["choose_spec", "interior_step"],
            ["step_bounds", "walk_bounds"],
            ["forward_walk_incomplete_endpoint", "forward_walk_incomplete_and_suboptimal"],
        ] {
            let module = control_module(source, &planted).unwrap();
            assert!(require_independent(&module, &planted).is_err(), "{planted:?}");
        }
        // A tactic could also pick up a member through an attribute.
        let names = GROUPS[1];
        let module = control_module(source, names).unwrap();
        let tagged = format!("{module}\nattribute [simp] {}\n", names[0]);
        assert!(require_independent(&tagged, names).is_err());
        let anchor = format!("\ntheorem {} ", names[0]);
        for attribute in ["@[simp]", "@[simp, grind]", "@[simp]\n"] {
            let tagged = replace_once(&module, &anchor, &format!("\n{attribute}{anchor}")).unwrap();
            assert!(require_independent(&tagged, names).is_err(), "{attribute}");
        }
        let longer = format!("{module}\n-- {}_other\n", names[0]);
        require_independent(&longer, names).unwrap();
    }
}

#[test]
fn command_failures_keep_their_status() {
    for (raw, expected) in [(2 << 8, 2), (42 << 8, 42), (9, 137)] {
        let failure = require_success(ExitStatus::from_raw(raw), "lake").unwrap_err();
        assert_eq!(failure.0, expected);
    }
}

#[test]
fn rejection_needs_exit_one_and_the_expected_evidence() {
    let expected = "Axiom 'VerifyZimtohrli.fourth' is not permitted";
    let output = format!("Lean default kernel accepts the solution\nerror: {expected}\n");
    require_rejection(ExitStatus::from_raw(1 << 8), "check", &output, expected).unwrap();
    for raw in [0, 2 << 8, 9] {
        assert!(require_rejection(ExitStatus::from_raw(raw), "check", &output, expected).is_err());
    }
    assert!(require_rejection(ExitStatus::from_raw(1 << 8), "check", expected, expected).is_err());
    assert!(
        require_rejection(
            ExitStatus::from_raw(1 << 8),
            "comparator",
            "sandbox failed",
            expected
        )
        .is_err()
    );
}

#[test]
fn parallel_scheduler_caps_workers_and_propagates_first_failure() {
    assert_eq!(worker_count(8, 16, None).unwrap(), 4);
    assert_eq!(worker_count(8, 2, None).unwrap(), 2);
    assert_eq!(worker_count(2, 8, None).unwrap(), 2);
    assert_eq!(worker_count(8, 2, Some("6")).unwrap(), 6);
    assert!(worker_count(8, 4, Some("0")).is_err());
    assert!(worker_count(8, 4, Some("bad")).is_err());

    let items = [1u32, 2, 3, 4, 5, 6];
    let seen = Mutex::new(Vec::new());
    run_tasks(&items, 3, |&x| {
        seen.lock().unwrap().push(x);
        Ok(())
    })
    .unwrap();
    let mut got = seen.into_inner().unwrap();
    got.sort_unstable();
    assert_eq!(got, items);

    let err = run_tasks(&items, 2, |&x| {
        if x == 2 {
            Err(Failure(42, "planted failure".into()))
        } else {
            Ok(())
        }
    })
    .unwrap_err();
    assert_eq!(err.0, 42);
    assert_eq!(err.1, "planted failure");
}

#[test]
fn sandbox_failure_messages_include_sandbox_name() {
    with_sandbox("extra-axiom-restore", || Ok(())).unwrap();
    let err = with_sandbox("extra-axiom-restore", || {
        Err(Failure(7, "lake comparator: exit status: 1".into()))
    })
    .unwrap_err();
    assert_eq!(err.0, 7);
    assert_eq!(err.1, "extra-axiom-restore: lake comparator: exit status: 1");
    assert_eq!(
        sandbox_label(Path::new("/tmp/lean-123/extra-axiom-restore")),
        "extra-axiom-restore"
    );
}

#[test]
fn scratch_dir_removes_temp_directory_on_panic() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = env::temp_dir().join(format!("lean-scratch-guard-{}-{nonce}", process::id()));
    let path_for_closure = path.clone();
    let result = std::panic::catch_unwind(move || {
        let scratch = ScratchDir::create(path_for_closure).unwrap();
        assert!(scratch.path().is_dir());
        panic!("planted worker panic");
    });
    assert!(result.is_err());
    assert!(!path.exists(), "scratch dir was not removed on panic");
}

// Everything besides STAGE_FILES that can change this replay's verdict. ci.yml skips the
// replay on a pull request that changes none of these files.
#[cfg(test)]
const OTHER_INPUTS: [&str; 17] = [
    ".cargo",
    ":(glob)**/.gitattributes",
    ".github/stage-bubblewrap.rs",
    ".github/workflows/ci.yml",
    "Cargo.lock",
    "Cargo.toml",
    "build.rs",
    "extraction.toml",
    "extraction/comparator.json",
    "rust-toolchain",
    "rust-toolchain.toml",
    "scripts/check_axioms.rs",
    "scripts/check_kernels.rs",
    "scripts/check_statement.rs",
    "scripts/toolchains.rs",
    "src/json.rs",
    "src/lib.rs",
];
// Not checked to be files: the pathspec matches .gitattributes at any depth, and the others
// are absent today. Adding one can change the build, so it must replay.
#[cfg(test)]
const ADDABLE: [&str; 4] = [".cargo", ":(glob)**/.gitattributes", "build.rs", "rust-toolchain"];

// The source modules a replay binary imports from our library are inputs too.
#[test]
fn replay_binaries_import_only_listed_modules() {
    for source in [include_str!("check_statement.rs"), include_str!("check_axioms.rs"), include_str!("check_kernels.rs"), include_str!("toolchains.rs"), include_str!("../.github/stage-bubblewrap.rs")] {
        for rest in source.split("\nuse verifyzimtohrli::").skip(1) {
            let module = rest.split(':').next().unwrap();
            assert!(OTHER_INPUTS.contains(&format!("src/{module}.rs").as_str()), "{module}");
        }
    }
}

// Run the workflow's own command in a scratch repository, with the replay replaced by `echo`.
#[test]
fn only_unrelated_pull_requests_skip_the_replay() {
    let workflow = include_str!("../.github/workflows/ci.yml");
    let line = |prefix: &str| {
        workflow
            .lines()
            .find_map(|l| l.trim_start().strip_prefix(prefix))
            .unwrap()
    };
    let mut listed: Vec<_> = line("REPLAY_INPUTS: ").split(' ').collect();
    let mut wanted = [&STAGE_FILES[..], &OTHER_INPUTS[..]].concat();
    listed.sort_unstable();
    wanted.sort_unstable();
    assert_eq!(listed, wanted);
    for path in listed.iter().filter(|path| !ADDABLE.contains(path)) {
        assert!(Path::new(env!("CARGO_MANIFEST_DIR")).join(path).is_file(), "{path}");
    }

    // The decision step writes its answer, and the replay step reads it.
    let decide = line("run: test \"$GITHUB_EVENT_NAME\"");
    let decide = format!("test \"$GITHUB_EVENT_NAME\"{decide}");
    // A skipped step is recorded as skipped, never as a passed replay.
    assert!(workflow.contains("      - name: Replay the model and reject a weaker theorem in a clean sandbox\n        if: steps.inputs.outputs.replay != 'false'\n        run: target/debug/check_statement\n"));
    assert!(workflow.contains("\n          fetch-depth: 2\n"));
    let command = decide;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let repo = std::env::temp_dir().join(format!("skip-{}-{nonce}", process::id()));
    fs::create_dir(&repo).unwrap();
    let git = |args: &[&str]| {
        let status = Command::new("git")
            .current_dir(&repo)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "{args:?}");
    };
    let commit = |path: &str, text: &str| {
        fs::write(repo.join(path), text).unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-qm", path]);
    };
    let ran_on = |event: &str, base: &str| {
        let output = Command::new("bash")
            .current_dir(&repo)
            .args(["--noprofile", "--norc", "-eo", "pipefail", "-c", command.as_str()])
            .env("GITHUB_EVENT_NAME", event)
            .env("GITHUB_BASE_REF", base)
            .env("GITHUB_OUTPUT", "/dev/stdout")
            .env("REPLAY_INPUTS", listed.join(" "))
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        match String::from_utf8_lossy(&output.stdout).trim() {
            "replay=true" => true,
            "replay=false" => false,
            other => panic!("unexpected decision {other:?}"),
        }
    };
    let ran = |event: &str| ran_on(event, "main");
    git(&["init", "-q"]);
    commit("Challenge.lean", "theorem");
    // Without a parent commit we cannot compare, so we replay.
    assert!(ran("pull_request"));
    commit("unrelated.md", "words");
    assert!(!ran("pull_request"));
    // A stacked pull request can be retargeted without a new run.
    assert!(ran_on("pull_request", "stacked-base"));
    for event in ["push", "workflow_dispatch"] {
        assert!(ran(event), "{event}");
    }
    commit("Challenge.lean", "weaker theorem");
    assert!(ran("pull_request"));
    git(&["mv", "Challenge.lean", "moved.md"]);
    git(&["commit", "-qm", "move an input away"]);
    assert!(ran("pull_request"));
    for dir in [".cargo", "src"] {
        fs::create_dir(repo.join(dir)).unwrap();
    }
    for path in [".cargo/config.toml", ".gitattributes", "src/.gitattributes", "build.rs", "rust-toolchain"] {
        commit(path, "added");
        assert!(ran("pull_request"), "{path}");
    }
    commit("unrelated.md", "more words");
    assert!(!ran("pull_request"));
    fs::remove_dir_all(repo).unwrap();
}
