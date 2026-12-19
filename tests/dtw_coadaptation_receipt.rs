#![forbid(unsafe_code)]
//! Offline executable receipt invariants and planted-mistake negative controls
//! for the held-out multi-variant DTW evaluation (Part A) and 2x2 differentiable
//! co-adaptation factorial (Part B) tracked in `verifyzimtohrli#368`.
//!
//! Authority:
//! - Measured receipt comment:
//!   https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7857019069
//! - Part A (Modal NVIDIA L4, `ap-WwwkckBBMdWgr6yyNMJGyf`, `torchzimtohrli==0.9.3`,
//!   script SHA-256 `e9bdc57cd4fb45df0958ad9911b56abc770aaa217bacdd878bad3644012ae21c`).
//! - Part B (Modal NVIDIA H100/H200, `ap-B2cp2qSZedG3fFSQx4RzwO`, `torchzimtohrli==0.9.3`,
//!   script SHA-256 `6a29ee9fe2c18dfc604e55bd3e2f37902b416e1c2be37f710ac1452b018e700c`).

const ALGEBRAIC_TOL: f64 = 1e-12;
const PUBLISHED_DTW_POWER: f64 = 0.32264;
const PUBLISHED_DTW_DISCOUNT: f64 = 0.90395;
const DP_CONSENSUS_POWER: f64 = 0.20;
const DP_CONSENSUS_DISCOUNT: f64 = 0.80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpectedSign {
    Positive,
    Negative,
}

#[derive(Clone, Copy, Debug)]
struct PartAContrast {
    label: &'static str,
    baseline: f64,
    variant: f64,
    ci95_lo: f64,
    ci95_hi: f64,
    expected_sign: ExpectedSign,
}

#[derive(Clone, Copy, Debug)]
struct MacroFactorialRow {
    label: &'static str,
    fg_frozen: f64,
    dp_frozen: f64,
    fg_refit: f64,
    dp_refit: f64,
    recorded_did: f64,
    expect_reversal: bool,
}

#[derive(Clone, Copy, Debug)]
struct CorpusDidRow {
    label: &'static str,
    fg_frozen: f64,
    dp_frozen: f64,
    fg_refit: f64,
    dp_refit: f64,
    recorded_did: f64,
    did_ci95_lo: f64,
    did_ci95_hi: f64,
    require_did_ci_positive: bool,
}

#[derive(Clone, Copy, Debug)]
struct DtwFoldParams {
    power: f64,
    discount: f64,
}

const PART_A_SIGNIFICANT_ROWS: [PartAContrast; 11] = [
    PartAContrast {
        label: "NISQA_TEST_FOR min_trunc v4 P.1401 OOF r",
        baseline: 0.6859925400048252,
        variant: 0.713834292440694,
        ci95_lo: 0.01062196740406133,
        ci95_hi: 0.0466857799669771,
        expected_sign: ExpectedSign::Positive,
    },
    PartAContrast {
        label: "NISQA_TEST_FOR min_trunc v4 P.1401 OOF RMSE (lower is better)",
        baseline: 0.6304732886767132,
        variant: 0.6065928515665698,
        ci95_lo: -0.03934649998177239,
        ci95_hi: -0.008983655964026392,
        expected_sign: ExpectedSign::Negative,
    },
    PartAContrast {
        label: "NISQA_TEST_FOR native_unequal Sakoe-Chiba w=32 |rho|",
        baseline: 0.6402366746589254,
        variant: 0.6719022294580258,
        ci95_lo: 0.0031760858583914906,
        ci95_hi: 0.061671487324503345,
        expected_sign: ExpectedSign::Positive,
    },
    PartAContrast {
        label: "NISQA_TEST_FOR native_unequal Sakoe-Chiba w=32 P.1401 OOF r",
        baseline: 0.6944630248024474,
        variant: 0.7246677971977351,
        ci95_lo: 0.011374823108758194,
        ci95_hi: 0.051009613078850415,
        expected_sign: ExpectedSign::Positive,
    },
    PartAContrast {
        label: "NISQA_TEST_P501 native_unequal v2_greedy_completed |rho|",
        baseline: 0.7006939209533152,
        variant: 0.7096858523504794,
        ci95_lo: 0.0032533635101338445,
        ci95_hi: 0.01709327997509085,
        expected_sign: ExpectedSign::Positive,
    },
    PartAContrast {
        label: "NISQA_TEST_P501 native_unequal v2_greedy_completed P.1401 OOF r",
        baseline: 0.7546393511910829,
        variant: 0.7606664432088621,
        ci95_lo: 0.0019916314131801396,
        ci95_hi: 0.011351093338540496,
        expected_sign: ExpectedSign::Positive,
    },
    PartAContrast {
        label: "NISQA_TEST_FOR min_trunc equal-len (160) Sakoe-Chiba w=0 |rho|",
        baseline: 0.6638129999229174,
        variant: 0.7078910187089426,
        ci95_lo: 0.01694814180703638,
        ci95_hi: 0.07667036967725759,
        expected_sign: ExpectedSign::Positive,
    },
    PartAContrast {
        label: "NISQA_TEST_FOR min_trunc len-mismatch (80) Sakoe-Chiba w=0 |rho| collapse",
        baseline: 0.6365975316371699,
        variant: 0.04820985891667765,
        ci95_lo: -0.8214269703500603,
        ci95_hi: -0.3277677405269345,
        expected_sign: ExpectedSign::Negative,
    },
    PartAContrast {
        label: "ODAQ with anchors v6a Dinkelbach P.1401 OOF r",
        baseline: 0.7422215131898721,
        variant: 0.8164568888040267,
        ci95_lo: 0.0024603884125184577,
        ci95_hi: 0.15381330351575545,
        expected_sign: ExpectedSign::Positive,
    },
    PartAContrast {
        label: "NISQA_TEST_FOR min_trunc v6a Dinkelbach |rho| degradation",
        baseline: 0.6392075604045403,
        variant: 0.4960539046432448,
        ci95_lo: -0.1984055054838533,
        ci95_hi: -0.09396532263125493,
        expected_sign: ExpectedSign::Negative,
    },
    PartAContrast {
        label: "EARS-EMO-OpenACE v6a Dinkelbach |rho| degradation",
        baseline: 0.7436884405078811,
        variant: 0.6782694666942638,
        ci95_lo: -0.1042358202395327,
        ci95_hi: -0.022502588827506175,
        expected_sign: ExpectedSign::Negative,
    },
];

const FG_FROZEN_MACRO: f64 = 0.7301027881507277;
const DP_FROZEN_MACRO: f64 = 0.7277301869035101;

const PART_B_MACRO_ROWS: [MacroFactorialRow; 8] = [
    MacroFactorialRow {
        label: "4-Fold Multi-Domain Tier 1 (lambda=0.01)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7390035380869368,
        dp_refit: 0.7472290737459294,
        recorded_did: 0.0105981369062102,
        expect_reversal: true,
    },
    MacroFactorialRow {
        label: "4-Fold Multi-Domain Tier 2 (lambda=0.01)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7529773774800521,
        dp_refit: 0.7670243201484759,
        recorded_did: 0.0164195439156414,
        expect_reversal: true,
    },
    MacroFactorialRow {
        label: "4-Fold Multi-Domain Tier 3 (lambda=0.01)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7506772791057854,
        dp_refit: 0.7681369146129686,
        recorded_did: 0.0198322367544008,
        expect_reversal: true,
    },
    MacroFactorialRow {
        label: "4-Fold Multi-Domain Tier 2 (lambda=0.05)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7482461990209182,
        dp_refit: 0.7601720559202707,
        recorded_did: 0.0142984581465701,
        expect_reversal: true,
    },
    MacroFactorialRow {
        label: "4-Fold Multi-Domain Tier 2 (lambda=0.002 overfit control)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7428884062245014,
        dp_refit: 0.7387381555430261,
        recorded_did: -0.0017776494342577,
        expect_reversal: false,
    },
    MacroFactorialRow {
        label: "Strict LOCO Tier 1 (lambda=0.01)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7329693448819565,
        dp_refit: 0.7396371373659731,
        recorded_did: 0.0090403937312342,
        expect_reversal: true,
    },
    MacroFactorialRow {
        label: "Strict LOCO Tier 2 (lambda=0.01)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.737622996742276,
        dp_refit: 0.7408194212058729,
        recorded_did: 0.0055690257108145,
        expect_reversal: true,
    },
    MacroFactorialRow {
        label: "Strict LOCO Tier 3 (lambda=0.01)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7369837201750928,
        dp_refit: 0.7427672202492936,
        recorded_did: 0.0081561013214184,
        expect_reversal: true,
    },
];

const PART_B_SIGNIFICANT_CORPUS_DID_ROWS: [CorpusDidRow; 7] = [
    CorpusDidRow {
        label: "4-Fold CV ODAQ all Tier 2",
        fg_frozen: 0.8368790790475391,
        dp_frozen: 0.8211880948432804,
        fg_refit: 0.8298213874542035,
        dp_refit: 0.8296270142348882,
        recorded_did: 0.0154966109849434,
        did_ci95_lo: 0.0026947022805755448,
        did_ci95_hi: 0.02709876086698376,
        require_did_ci_positive: true,
    },
    CorpusDidRow {
        label: "4-Fold CV NISQA_TEST_FOR Tier 1",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.6700293370043472,
        dp_refit: 0.7065652802675791,
        recorded_did: 0.0181420993693758,
        did_ci95_lo: 0.0019953066519038084,
        did_ci95_hi: 0.03629170956318941,
        require_did_ci_positive: true,
    },
    CorpusDidRow {
        label: "4-Fold CV NISQA_TEST_FOR Tier 3",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.6798651691927157,
        dp_refit: 0.7265715912449615,
        recorded_did: 0.0283125781583897,
        did_ci95_lo: 0.006461665210831096,
        did_ci95_hi: 0.0517268835479644,
        require_did_ci_positive: true,
    },
    CorpusDidRow {
        label: "4-Fold CV NISQA_TEST_P501 Tier 1",
        fg_frozen: 0.7006033506378548,
        dp_frozen: 0.7111241079909497,
        fg_refit: 0.7240555794550764,
        dp_refit: 0.7503477003687254,
        recorded_did: 0.0157713635605541,
        did_ci95_lo: 0.00036486753426069667,
        did_ci95_hi: 0.03719409513369134,
        require_did_ci_positive: true,
    },
    CorpusDidRow {
        label: "Strict LOCO NISQA_TEST_FOR Tier 1",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.6554242482039233,
        dp_refit: 0.6891545421460478,
        recorded_did: 0.0153364500482684,
        did_ci95_lo: 0.003460792103903537,
        did_ci95_hi: 0.029013795901046826,
        require_did_ci_positive: true,
    },
    CorpusDidRow {
        label: "Strict LOCO NISQA_TEST_FOR Tier 3",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.682290163431117,
        dp_refit: 0.7230423934371144,
        recorded_did: 0.0223583861121413,
        did_ci95_lo: 0.001850453254525941,
        did_ci95_hi: 0.04477549841348885,
        require_did_ci_positive: true,
    },
    CorpusDidRow {
        label: "Strict LOCO NISQA_TEST_P501 Tier 1",
        fg_frozen: 0.7006033506378548,
        dp_frozen: 0.7111241079909497,
        fg_refit: 0.7194618852421872,
        dp_refit: 0.7468083882123411,
        recorded_did: 0.016825745617059,
        did_ci95_lo: 0.003016904524134343,
        did_ci95_hi: 0.03597404210494323,
        require_did_ci_positive: true,
    },
];

const FG_TIER3_FOLD_PARAMS: [DtwFoldParams; 4] = [
    DtwFoldParams {
        power: PUBLISHED_DTW_POWER,
        discount: PUBLISHED_DTW_DISCOUNT,
    },
    DtwFoldParams {
        power: PUBLISHED_DTW_POWER,
        discount: PUBLISHED_DTW_DISCOUNT,
    },
    DtwFoldParams {
        power: PUBLISHED_DTW_POWER,
        discount: PUBLISHED_DTW_DISCOUNT,
    },
    DtwFoldParams {
        power: PUBLISHED_DTW_POWER,
        discount: PUBLISHED_DTW_DISCOUNT,
    },
];

const DP_TIER3_FOLD_PARAMS: [DtwFoldParams; 4] = [
    DtwFoldParams {
        power: 0.20,
        discount: 1.05,
    },
    DtwFoldParams {
        power: DP_CONSENSUS_POWER,
        discount: DP_CONSENSUS_DISCOUNT,
    },
    DtwFoldParams {
        power: DP_CONSENSUS_POWER,
        discount: DP_CONSENSUS_DISCOUNT,
    },
    DtwFoldParams {
        power: DP_CONSENSUS_POWER,
        discount: DP_CONSENSUS_DISCOUNT,
    },
];

fn compute_did(fg_frozen: f64, dp_frozen: f64, fg_refit: f64, dp_refit: f64) -> f64 {
    (dp_refit - fg_refit) - (dp_frozen - fg_frozen)
}

fn check_part_a_receipt(rows: &[PartAContrast]) -> Result<(), String> {
    for row in rows {
        if !(row.baseline.is_finite()
            && row.variant.is_finite()
            && row.ci95_lo.is_finite()
            && row.ci95_hi.is_finite())
        {
            return Err(format!("{}: non-finite receipt value", row.label));
        }
        if !(row.ci95_lo < row.ci95_hi) {
            return Err(format!(
                "{}: inverted 95% CI [{}, {}]",
                row.label, row.ci95_lo, row.ci95_hi
            ));
        }
        let delta = row.variant - row.baseline;
        match row.expected_sign {
            ExpectedSign::Positive => {
                if delta <= 0.0 {
                    return Err(format!("{}: expected positive delta, got {delta}", row.label));
                }
                if row.ci95_lo <= 0.0 {
                    return Err(format!(
                        "{}: expected 95% CI strictly > 0, got [{}, {}]",
                        row.label, row.ci95_lo, row.ci95_hi
                    ));
                }
            }
            ExpectedSign::Negative => {
                if delta >= 0.0 {
                    return Err(format!("{}: expected negative delta, got {delta}", row.label));
                }
                if row.ci95_hi >= 0.0 {
                    return Err(format!(
                        "{}: expected 95% CI strictly < 0, got [{}, {}]",
                        row.label, row.ci95_lo, row.ci95_hi
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_macro_coadaptation(rows: &[MacroFactorialRow]) -> Result<(), String> {
    for row in rows {
        let delta_frozen = row.dp_frozen - row.fg_frozen;
        let delta_refit = row.dp_refit - row.fg_refit;
        let did = compute_did(row.fg_frozen, row.dp_frozen, row.fg_refit, row.dp_refit);

        if delta_frozen >= 0.0 {
            return Err(format!(
                "{}: expected negative frozen delta (dp - fg), got {delta_frozen}",
                row.label
            ));
        }
        if (did - row.recorded_did).abs() > ALGEBRAIC_TOL {
            return Err(format!(
                "{}: DiD algebraic mismatch: computed {did}, recorded {}",
                row.label, row.recorded_did
            ));
        }
        if row.expect_reversal {
            if delta_refit <= 0.0 || did <= 0.0 {
                return Err(format!(
                    "{}: expected reversal (delta_refit > 0 and DiD > 0), got delta_refit={delta_refit}, did={did}",
                    row.label
                ));
            }
        } else if delta_refit >= 0.0 || did >= 0.0 {
            return Err(format!(
                "{}: expected overfit control to stay negative, got delta_refit={delta_refit}, did={did}",
                row.label
            ));
        }
    }
    Ok(())
}

fn check_per_corpus_did(rows: &[CorpusDidRow]) -> Result<(), String> {
    for row in rows {
        let did = compute_did(row.fg_frozen, row.dp_frozen, row.fg_refit, row.dp_refit);
        if (did - row.recorded_did).abs() > ALGEBRAIC_TOL {
            return Err(format!(
                "{}: DiD mismatch: computed {did}, recorded {}",
                row.label, row.recorded_did
            ));
        }
        if !(row.did_ci95_lo < row.did_ci95_hi) {
            return Err(format!(
                "{}: inverted DiD CI [{}, {}]",
                row.label, row.did_ci95_lo, row.did_ci95_hi
            ));
        }
        if row.require_did_ci_positive {
            if did <= 0.0 {
                return Err(format!("{}: expected positive DiD, got {did}", row.label));
            }
            if row.did_ci95_lo <= 0.0 {
                return Err(format!(
                    "{}: expected DiD 95% CI strictly > 0, got [{}, {}]",
                    row.label, row.did_ci95_lo, row.did_ci95_hi
                ));
            }
        }
    }
    Ok(())
}

fn check_tier3_fold_consensus(
    fg_folds: &[DtwFoldParams; 4],
    dp_folds: &[DtwFoldParams; 4],
) -> Result<(), String> {
    let fg_published_matches = fg_folds
        .iter()
        .filter(|f| {
            (f.power - PUBLISHED_DTW_POWER).abs() < 1e-12
                && (f.discount - PUBLISHED_DTW_DISCOUNT).abs() < 1e-12
        })
        .count();
    if fg_published_matches != 4 {
        return Err(format!(
            "expected forward_greedy to re-select published (0.32264, 0.90395) in 4/4 folds, got {fg_published_matches}/4"
        ));
    }

    let dp_published_matches = dp_folds
        .iter()
        .filter(|f| {
            (f.power - PUBLISHED_DTW_POWER).abs() < 1e-12
                && (f.discount - PUBLISHED_DTW_DISCOUNT).abs() < 1e-12
        })
        .count();
    if dp_published_matches != 0 {
        return Err(format!(
            "expected exact_dp to diverge from published (0.32264, 0.90395) in all 4 folds, got {dp_published_matches}/4 matches"
        ));
    }

    let dp_consensus_matches = dp_folds
        .iter()
        .filter(|f| {
            (f.power - DP_CONSENSUS_POWER).abs() < 1e-12
                && (f.discount - DP_CONSENSUS_DISCOUNT).abs() < 1e-12
        })
        .count();
    if dp_consensus_matches != 3 {
        return Err(format!(
            "expected exact_dp to select (0.20, 0.80) in 3/4 folds, got {dp_consensus_matches}/4"
        ));
    }

    if !dp_folds.iter().all(|f| f.power < PUBLISHED_DTW_POWER) {
        return Err("expected every exact_dp Tier 3 fold to lower DTW power below 0.32264".into());
    }
    Ok(())
}

#[test]
fn dtw_coadaptation_part_a_and_part_b_receipt_invariants() {
    check_part_a_receipt(&PART_A_SIGNIFICANT_ROWS).unwrap();
    check_macro_coadaptation(&PART_B_MACRO_ROWS).unwrap();
    check_per_corpus_did(&PART_B_SIGNIFICANT_CORPUS_DID_ROWS).unwrap();
    check_tier3_fold_consensus(&FG_TIER3_FOLD_PARAMS, &DP_TIER3_FOLD_PARAMS).unwrap();

    // Check ODAQ Tier 2 99% gap recovery and EARS Tier 2 (69%) / Tier 3 (76%) recovery.
    let odaq_t2 = PART_B_SIGNIFICANT_CORPUS_DID_ROWS[0];
    let odaq_recovery =
        1.0 - (odaq_t2.dp_refit - odaq_t2.fg_refit).abs() / (odaq_t2.dp_frozen - odaq_t2.fg_frozen).abs();
    assert!(
        odaq_recovery > 0.98 && odaq_recovery < 1.0,
        "unexpected ODAQ Tier 2 recovery fraction: {odaq_recovery}"
    );

    let ears_frozen_gap = (0.720993251128339_f64 - 0.7437072731599018_f64).abs();
    let ears_t2_recovery =
        1.0 - (0.7333214773407962_f64 - 0.7403968945362424_f64).abs() / ears_frozen_gap;
    let ears_t3_recovery =
        1.0 - (0.7338419354645169_f64 - 0.739333873889724_f64).abs() / ears_frozen_gap;
    assert!(
        (0.68..=0.70).contains(&ears_t2_recovery),
        "unexpected EARS Tier 2 recovery: {ears_t2_recovery}"
    );
    assert!(
        (0.75..=0.77).contains(&ears_t3_recovery),
        "unexpected EARS Tier 3 recovery: {ears_t3_recovery}"
    );

    // Check 4-Fold CV NISQA_TEST_FOR Tier 3 (+0.0467) and NISQA_TEST_P501 Tier 3 (+0.0300)
    // strictly positive refit leads.
    let for_t3 = PART_B_SIGNIFICANT_CORPUS_DID_ROWS[2];
    assert!((for_t3.dp_refit - for_t3.fg_refit - 0.0467064220522458).abs() < ALGEBRAIC_TOL);
    let p501_t3_delta = 0.7841547544965702_f64 - 0.7542024790962217_f64;
    assert!(p501_t3_delta > 0.0299 && p501_t3_delta < 0.0301);

    // Check honest zero-music LOCO and zero-VoIP LOFO domain-shift caveat: withholding an entire
    // acoustic domain degrades both aligners below Google's frozen baseline.
    let loco_odaq_fg_refit = 0.7984145626772498_f64;
    let loco_odaq_dp_refit = 0.7789881353328235_f64;
    assert!(loco_odaq_fg_refit < odaq_t2.fg_frozen);
    assert!(loco_odaq_dp_refit < odaq_t2.dp_frozen);

    let lofo_for_fg_refit = 0.5823211106330414_f64;
    let lofo_for_dp_refit = 0.6065940572580855_f64;
    assert!(lofo_for_fg_refit < for_t3.fg_frozen);
    assert!(lofo_for_dp_refit < for_t3.dp_frozen);

    let lofo_p501_fg_refit = 0.6546926181954147_f64;
    let lofo_p501_dp_refit = 0.6722736601690519_f64;
    assert!(lofo_p501_fg_refit < 0.7006033506378548_f64);
    assert!(lofo_p501_dp_refit < 0.7111241079909497_f64);

    // Check equal-length vs length-mismatched NISQA_TEST_FOR w=0 split directly from the table.
    let for_eq_w0 = PART_A_SIGNIFICANT_ROWS[6];
    let for_mm_w0 = PART_A_SIGNIFICANT_ROWS[7];
    assert!(for_eq_w0.variant > for_eq_w0.baseline && for_mm_w0.variant < 0.10);
}

#[test]
fn planted_mistake_negative_controls_fail() {
    // Control 1: Sign flip on a significant Part A contrast must fail.
    let mut part_a_sign_flip = PART_A_SIGNIFICANT_ROWS;
    part_a_sign_flip[0].variant = part_a_sign_flip[0].baseline - 0.0278;
    assert!(
        check_part_a_receipt(&part_a_sign_flip).is_err(),
        "Part A sign-flipped delta unexpectedly passed"
    );

    // Control 2: Widening a significant Part A 95% CI so it includes 0 must fail.
    let mut part_a_ci_zero = PART_A_SIGNIFICANT_ROWS;
    part_a_ci_zero[2].ci95_lo = -0.0005;
    assert!(
        check_part_a_receipt(&part_a_ci_zero).is_err(),
        "Part A 95% CI straddling zero unexpectedly passed"
    );

    // Control 3: Swapping fg_refit and dp_refit (sign flip of reversal) in Part B macro must fail.
    let mut macro_flipped = PART_B_MACRO_ROWS;
    std::mem::swap(&mut macro_flipped[1].fg_refit, &mut macro_flipped[1].dp_refit);
    macro_flipped[1].recorded_did = compute_did(
        macro_flipped[1].fg_frozen,
        macro_flipped[1].dp_frozen,
        macro_flipped[1].fg_refit,
        macro_flipped[1].dp_refit,
    );
    assert!(
        check_macro_coadaptation(&macro_flipped).is_err(),
        "Part B macro sign-flipped reversal unexpectedly passed"
    );

    // Control 4: Corrupting recorded DiD so it breaks algebraic identity must fail.
    let mut did_corrupted = PART_B_SIGNIFICANT_CORPUS_DID_ROWS;
    did_corrupted[0].recorded_did += 0.001;
    assert!(
        check_per_corpus_did(&did_corrupted).is_err(),
        "inconsistent DiD algebra unexpectedly passed"
    );

    // Control 5: Widening ODAQ Tier 2 DiD 95% CI to include 0 must fail.
    let mut did_ci_zero = PART_B_SIGNIFICANT_CORPUS_DID_ROWS;
    did_ci_zero[0].did_ci95_lo = -0.0001;
    assert!(
        check_per_corpus_did(&did_ci_zero).is_err(),
        "Part B DiD 95% CI including zero unexpectedly passed"
    );

    // Control 6: Mutating one exact_dp Tier 3 fold back to published (0.32264, 0.90395) must fail.
    let mut dp_folds_mutated = DP_TIER3_FOLD_PARAMS;
    dp_folds_mutated[1] = DtwFoldParams {
        power: PUBLISHED_DTW_POWER,
        discount: PUBLISHED_DTW_DISCOUNT,
    };
    assert!(
        check_tier3_fold_consensus(&FG_TIER3_FOLD_PARAMS, &dp_folds_mutated).is_err(),
        "mutated exact_dp fold consensus unexpectedly passed"
    );

    // Control 7: Mutating one forward_greedy Tier 3 fold away from published (0.32264, 0.90395) must fail.
    let mut fg_folds_mutated = FG_TIER3_FOLD_PARAMS;
    fg_folds_mutated[0] = DtwFoldParams {
        power: DP_CONSENSUS_POWER,
        discount: DP_CONSENSUS_DISCOUNT,
    };
    assert!(
        check_tier3_fold_consensus(&fg_folds_mutated, &DP_TIER3_FOLD_PARAMS).is_err(),
        "mutated forward_greedy fold consensus unexpectedly passed"
    );
}
