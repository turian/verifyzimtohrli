#![forbid(unsafe_code)]
//! Offline executable receipt invariants and planted-mistake negative controls
//! for the held-out multi-variant DTW evaluation (Part A) and 2x2 differentiable
//! co-adaptation factorial (Part B) tracked in `verifyzimtohrli#368`.
//!
//! Authority:
//! - Measured receipt comment:
//!   https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7857019069
//! - Contrary single-domain holdout & macro-LOFO addendum:
//!   https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7860709235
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
    did_boot_mean: f64,
    did_ci95_lo: f64,
    did_ci95_hi: f64,
    expected_did_sign: ExpectedSign,
}

#[derive(Clone, Copy, Debug)]
struct DomainShiftRow {
    label: &'static str,
    fg_frozen: f64,
    dp_frozen: f64,
    fg_refit: f64,
    dp_refit: f64,
}

#[derive(Clone, Copy, Debug)]
struct GapRecoveryRow {
    label: &'static str,
    fg_frozen: f64,
    dp_frozen: f64,
    fg_refit: f64,
    dp_refit: f64,
    min_recovery: f64,
    max_recovery: f64,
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

const PART_B_MACRO_ROWS: [MacroFactorialRow; 10] = [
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
    MacroFactorialRow {
        label: "Strict LOFO Tier 1 (lambda=0.01, fg beats dp)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.7045057496611229,
        dp_refit: 0.7004632827695862,
        recorded_did: -0.0016698656443191,
        expect_reversal: false,
    },
    MacroFactorialRow {
        label: "Strict LOFO Tier 3 (lambda=0.01, fg beats dp)",
        fg_frozen: FG_FROZEN_MACRO,
        dp_frozen: DP_FROZEN_MACRO,
        fg_refit: 0.6935348647959586,
        dp_refit: 0.6808440739019397,
        recorded_did: -0.0103181896468013,
        expect_reversal: false,
    },
];

const PART_B_SIGNIFICANT_CORPUS_DID_ROWS: [CorpusDidRow; 10] = [
    CorpusDidRow {
        label: "4-Fold CV ODAQ all Tier 2",
        fg_frozen: 0.8368790790475391,
        dp_frozen: 0.8211880948432804,
        fg_refit: 0.8298213874542035,
        dp_refit: 0.8296270142348882,
        recorded_did: 0.0154966109849434,
        did_boot_mean: 0.014650466703722744,
        did_ci95_lo: 0.0026947022805755448,
        did_ci95_hi: 0.02709876086698376,
        expected_did_sign: ExpectedSign::Positive,
    },
    CorpusDidRow {
        label: "4-Fold CV NISQA_TEST_FOR Tier 1",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.6700293370043472,
        dp_refit: 0.7065652802675791,
        recorded_did: 0.0181420993693758,
        did_boot_mean: 0.018209703631450143,
        did_ci95_lo: 0.0019953066519038084,
        did_ci95_hi: 0.03629170956318941,
        expected_did_sign: ExpectedSign::Positive,
    },
    CorpusDidRow {
        label: "4-Fold CV NISQA_TEST_FOR Tier 3",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.6798651691927157,
        dp_refit: 0.7265715912449615,
        recorded_did: 0.0283125781583897,
        did_boot_mean: 0.028345451831399315,
        did_ci95_lo: 0.006461665210831096,
        did_ci95_hi: 0.0517268835479644,
        expected_did_sign: ExpectedSign::Positive,
    },
    CorpusDidRow {
        label: "4-Fold CV NISQA_TEST_P501 Tier 1",
        fg_frozen: 0.7006033506378548,
        dp_frozen: 0.7111241079909497,
        fg_refit: 0.7240555794550764,
        dp_refit: 0.7503477003687254,
        recorded_did: 0.0157713635605541,
        did_boot_mean: 0.016057703909181185,
        did_ci95_lo: 0.00036486753426069667,
        did_ci95_hi: 0.03719409513369134,
        expected_did_sign: ExpectedSign::Positive,
    },
    CorpusDidRow {
        label: "Strict LOCO NISQA_TEST_FOR Tier 1",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.6554242482039233,
        dp_refit: 0.6891545421460478,
        recorded_did: 0.0153364500482684,
        did_boot_mean: 0.015347174406350982,
        did_ci95_lo: 0.003460792103903537,
        did_ci95_hi: 0.029013795901046826,
        expected_did_sign: ExpectedSign::Positive,
    },
    CorpusDidRow {
        label: "Strict LOCO NISQA_TEST_FOR Tier 3",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.682290163431117,
        dp_refit: 0.7230423934371144,
        recorded_did: 0.0223583861121413,
        did_boot_mean: 0.02239460417920196,
        did_ci95_lo: 0.001850453254525941,
        did_ci95_hi: 0.04477549841348885,
        expected_did_sign: ExpectedSign::Positive,
    },
    CorpusDidRow {
        label: "Strict LOCO NISQA_TEST_P501 Tier 1",
        fg_frozen: 0.7006033506378548,
        dp_frozen: 0.7111241079909497,
        fg_refit: 0.7194618852421872,
        dp_refit: 0.7468083882123411,
        recorded_did: 0.016825745617059,
        did_boot_mean: 0.017095876811290277,
        did_ci95_lo: 0.003016904524134343,
        did_ci95_hi: 0.03597404210494323,
        expected_did_sign: ExpectedSign::Positive,
    },
    // Contrary single-domain holdout DiDs (95% CIs strictly < 0).
    CorpusDidRow {
        label: "Strict LOCO ODAQ no anchors Tier 2 (contrary negative DiD)",
        fg_frozen: 0.7675690186847058,
        dp_frozen: 0.7758076143899366,
        fg_refit: 0.7553017959039351,
        dp_refit: 0.73901305748112,
        recorded_did: -0.0245273341280459,
        did_boot_mean: -0.024110402670722324,
        did_ci95_lo: -0.040665928129720294,
        did_ci95_hi: -0.009581962138333356,
        expected_did_sign: ExpectedSign::Negative,
    },
    CorpusDidRow {
        label: "Strict LOCO ODAQ no anchors Tier 3 (contrary negative DiD)",
        fg_frozen: 0.7675690186847058,
        dp_frozen: 0.7758076143899366,
        fg_refit: 0.7567311940366509,
        dp_refit: 0.74059890715075,
        recorded_did: -0.0243708825911317,
        did_boot_mean: -0.024240160421600404,
        did_ci95_lo: -0.043707023160642594,
        did_ci95_hi: -0.008016367840762463,
        expected_did_sign: ExpectedSign::Negative,
    },
    CorpusDidRow {
        label: "Strict LOFO NISQA_TEST_FOR Tier 3 (contrary negative DiD)",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.5882232176052593,
        dp_refit: 0.5694504547978316,
        recorded_did: -0.0371666067012838,
        did_boot_mean: -0.03712701339156221,
        did_ci95_lo: -0.06038589407399408,
        did_ci95_hi: -0.015150385745564864,
        expected_did_sign: ExpectedSign::Negative,
    },
];

const PART_B_GAP_RECOVERY_ROWS: [GapRecoveryRow; 3] = [
    GapRecoveryRow {
        label: "4-Fold CV ODAQ all Tier 2 (99% recovery)",
        fg_frozen: 0.8368790790475391,
        dp_frozen: 0.8211880948432804,
        fg_refit: 0.8298213874542035,
        dp_refit: 0.8296270142348882,
        min_recovery: 0.98,
        max_recovery: 1.0,
    },
    GapRecoveryRow {
        label: "4-Fold CV EARS Tier 2 (69% point-estimate recovery)",
        fg_frozen: 0.7437072731599018,
        dp_frozen: 0.720993251128339,
        fg_refit: 0.7403968945362424,
        dp_refit: 0.7333214773407962,
        min_recovery: 0.68,
        max_recovery: 0.70,
    },
    GapRecoveryRow {
        label: "4-Fold CV EARS Tier 3 (76% point-estimate recovery)",
        fg_frozen: 0.7437072731599018,
        dp_frozen: 0.720993251128339,
        fg_refit: 0.739333873889724,
        dp_refit: 0.7338419354645169,
        min_recovery: 0.75,
        max_recovery: 0.77,
    },
];

const PART_B_DOMAIN_SHIFT_ROWS: [DomainShiftRow; 4] = [
    DomainShiftRow {
        label: "Strict LOCO ODAQ all Tier 2 (zero music)",
        fg_frozen: 0.8368790790475391,
        dp_frozen: 0.8211880948432804,
        fg_refit: 0.7984145626772498,
        dp_refit: 0.7789881353328235,
    },
    DomainShiftRow {
        label: "Strict LOCO ODAQ all Tier 3 (zero music)",
        fg_frozen: 0.8368790790475391,
        dp_frozen: 0.8211880948432804,
        fg_refit: 0.7982026958681961,
        dp_refit: 0.7760662940504387,
    },
    DomainShiftRow {
        label: "Strict LOFO NISQA_TEST_FOR Tier 2 (zero VoIP)",
        fg_frozen: 0.6392214497576151,
        dp_frozen: 0.6576152936514712,
        fg_refit: 0.5823211106330414,
        dp_refit: 0.6065940572580855,
    },
    DomainShiftRow {
        label: "Strict LOFO NISQA_TEST_P501 Tier 2 (zero VoIP)",
        fg_frozen: 0.7006033506378548,
        dp_frozen: 0.7111241079909497,
        fg_refit: 0.6546926181954147,
        dp_refit: 0.6722736601690519,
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
                "{}: expected non-reversal row to stay negative, got delta_refit={delta_refit}, did={did}",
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
        if !(row.did_ci95_lo < row.did_boot_mean && row.did_boot_mean < row.did_ci95_hi) {
            return Err(format!(
                "{}: bootstrap mean {} outside 95% CI [{}, {}]",
                row.label, row.did_boot_mean, row.did_ci95_lo, row.did_ci95_hi
            ));
        }
        match row.expected_did_sign {
            ExpectedSign::Positive => {
                if did <= 0.0 || row.did_boot_mean <= 0.0 {
                    return Err(format!(
                        "{}: expected positive DiD (point={did}, boot={})",
                        row.label, row.did_boot_mean
                    ));
                }
                if row.did_ci95_lo <= 0.0 {
                    return Err(format!(
                        "{}: expected DiD 95% CI strictly > 0, got [{}, {}]",
                        row.label, row.did_ci95_lo, row.did_ci95_hi
                    ));
                }
            }
            ExpectedSign::Negative => {
                if did >= 0.0 || row.did_boot_mean >= 0.0 {
                    return Err(format!(
                        "{}: expected negative DiD (point={did}, boot={})",
                        row.label, row.did_boot_mean
                    ));
                }
                if row.did_ci95_hi >= 0.0 {
                    return Err(format!(
                        "{}: expected DiD 95% CI strictly < 0, got [{}, {}]",
                        row.label, row.did_ci95_lo, row.did_ci95_hi
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_gap_recovery(rows: &[GapRecoveryRow]) -> Result<(), String> {
    for row in rows {
        let frozen_gap = (row.dp_frozen - row.fg_frozen).abs();
        if frozen_gap <= 0.0 {
            return Err(format!("{}: zero frozen gap", row.label));
        }
        let recovery = 1.0 - (row.dp_refit - row.fg_refit).abs() / frozen_gap;
        if !(row.min_recovery..=row.max_recovery).contains(&recovery) {
            return Err(format!(
                "{}: recovery {recovery} outside [{}, {}]",
                row.label, row.min_recovery, row.max_recovery
            ));
        }
    }
    Ok(())
}

fn check_single_domain_holdout_degradation(rows: &[DomainShiftRow]) -> Result<(), String> {
    for row in rows {
        if !(row.fg_refit < row.fg_frozen && row.dp_refit < row.dp_frozen) {
            return Err(format!(
                "{}: expected both aligners to degrade below frozen baseline under domain holdout (fg {} -> {}, dp {} -> {})",
                row.label, row.fg_frozen, row.fg_refit, row.dp_frozen, row.dp_refit
            ));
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
    check_gap_recovery(&PART_B_GAP_RECOVERY_ROWS).unwrap();
    check_single_domain_holdout_degradation(&PART_B_DOMAIN_SHIFT_ROWS).unwrap();
    check_tier3_fold_consensus(&FG_TIER3_FOLD_PARAMS, &DP_TIER3_FOLD_PARAMS).unwrap();

    // Check 4-Fold CV NISQA_TEST_FOR Tier 3 (+0.0467) and NISQA_TEST_P501 Tier 3 (+0.0300) leads.
    let for_t3 = PART_B_SIGNIFICANT_CORPUS_DID_ROWS[2];
    assert!((for_t3.dp_refit - for_t3.fg_refit - 0.0467064220522458).abs() < ALGEBRAIC_TOL);
    let p501_t3_delta = 0.7841547544965702_f64 - 0.7542024790962217_f64;
    assert!(p501_t3_delta > 0.0299 && p501_t3_delta < 0.0301);

    // Check LOCO ODAQ all Tier 3 negative DiD (-0.0064).
    let loco_odaq_t3 = PART_B_DOMAIN_SHIFT_ROWS[1];
    let loco_odaq_t3_did = compute_did(
        loco_odaq_t3.fg_frozen,
        loco_odaq_t3.dp_frozen,
        loco_odaq_t3.fg_refit,
        loco_odaq_t3.dp_refit,
    );
    assert!((loco_odaq_t3_did - (-0.0064454176134987)).abs() < ALGEBRAIC_TOL);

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

    // Control 4: Flipping the lambda=0.002 overfit control (expect_reversal=false) positive must fail.
    let mut overfit_flipped = PART_B_MACRO_ROWS;
    overfit_flipped[4].dp_refit = overfit_flipped[4].fg_refit + 0.005;
    overfit_flipped[4].recorded_did = compute_did(
        overfit_flipped[4].fg_frozen,
        overfit_flipped[4].dp_frozen,
        overfit_flipped[4].fg_refit,
        overfit_flipped[4].dp_refit,
    );
    assert!(
        check_macro_coadaptation(&overfit_flipped).is_err(),
        "mutated lambda=0.002 expect_reversal=false branch unexpectedly passed"
    );

    // Control 5: Corrupting recorded DiD so it breaks algebraic identity must fail.
    let mut did_corrupted = PART_B_SIGNIFICANT_CORPUS_DID_ROWS;
    did_corrupted[0].recorded_did += 0.001;
    assert!(
        check_per_corpus_did(&did_corrupted).is_err(),
        "inconsistent DiD algebra unexpectedly passed"
    );

    // Control 6: Widening a positive Part B DiD 95% CI (ODAQ Tier 2) to include 0 must fail.
    let mut did_pos_ci_zero = PART_B_SIGNIFICANT_CORPUS_DID_ROWS;
    did_pos_ci_zero[0].did_ci95_lo = -0.0001;
    assert!(
        check_per_corpus_did(&did_pos_ci_zero).is_err(),
        "positive Part B DiD 95% CI including zero unexpectedly passed"
    );

    // Control 7: Widening a contrary negative single-domain holdout DiD 95% CI across 0 must fail.
    let mut did_neg_ci_zero = PART_B_SIGNIFICANT_CORPUS_DID_ROWS;
    did_neg_ci_zero[7].did_ci95_hi = 0.0005;
    assert!(
        check_per_corpus_did(&did_neg_ci_zero).is_err(),
        "contrary negative single-domain holdout DiD CI straddling zero unexpectedly passed"
    );

    // Control 8: Corrupting pinned bootstrap mean outside the 95% CI must fail.
    let mut boot_mean_out = PART_B_SIGNIFICANT_CORPUS_DID_ROWS;
    boot_mean_out[0].did_boot_mean = 0.05;
    assert!(
        check_per_corpus_did(&boot_mean_out).is_err(),
        "bootstrap mean outside 95% CI unexpectedly passed"
    );

    // Control 9: Mutating one exact_dp Tier 3 fold back to published (0.32264, 0.90395) must fail.
    let mut dp_folds_published = DP_TIER3_FOLD_PARAMS;
    dp_folds_published[1] = DtwFoldParams {
        power: PUBLISHED_DTW_POWER,
        discount: PUBLISHED_DTW_DISCOUNT,
    };
    assert!(
        check_tier3_fold_consensus(&FG_TIER3_FOLD_PARAMS, &dp_folds_published).is_err(),
        "mutated exact_dp published fold consensus unexpectedly passed"
    );

    // Control 10: Mutating fold 0 of exact_dp above PUBLISHED_DTW_POWER (while preserving 3/4
    // (0.20, 0.80) and 0/4 published) must fail the power < 0.32264 check.
    let mut dp_folds_high_power = DP_TIER3_FOLD_PARAMS;
    dp_folds_high_power[0] = DtwFoldParams {
        power: 0.50,
        discount: 1.05,
    };
    assert!(
        check_tier3_fold_consensus(&FG_TIER3_FOLD_PARAMS, &dp_folds_high_power).is_err(),
        "exact_dp fold with power >= 0.32264 unexpectedly passed"
    );

    // Control 11: Mutating one forward_greedy Tier 3 fold away from published (0.32264, 0.90395) must fail.
    let mut fg_folds_mutated = FG_TIER3_FOLD_PARAMS;
    fg_folds_mutated[0] = DtwFoldParams {
        power: DP_CONSENSUS_POWER,
        discount: DP_CONSENSUS_DISCOUNT,
    };
    assert!(
        check_tier3_fold_consensus(&fg_folds_mutated, &DP_TIER3_FOLD_PARAMS).is_err(),
        "mutated forward_greedy fold consensus unexpectedly passed"
    );

    // Control 12: Violating gap-recovery bounds must fail.
    let mut recovery_mutated = PART_B_GAP_RECOVERY_ROWS;
    recovery_mutated[0].dp_refit = recovery_mutated[0].dp_frozen;
    assert!(
        check_gap_recovery(&recovery_mutated).is_err(),
        "mutated ODAQ gap recovery unexpectedly passed"
    );

    // Control 13: Violating single-domain holdout degradation caveat must fail.
    let mut domain_shift_mutated = PART_B_DOMAIN_SHIFT_ROWS;
    domain_shift_mutated[0].dp_refit = domain_shift_mutated[0].dp_frozen + 0.01;
    assert!(
        check_single_domain_holdout_degradation(&domain_shift_mutated).is_err(),
        "mutated single-domain holdout caveat unexpectedly passed"
    );
}
