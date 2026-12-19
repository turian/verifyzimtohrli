#![forbid(unsafe_code)]
//! Offline executable receipt invariants and planted-mistake negative controls
//! for the real-corpus branch-margin census (`verifyzimtohrli#396`) and the
//! controlled single-factor and joint `WindowMean` / JASA (Oct 2026) rank-flip
//! ablation (`verifyzimtohrli#397`).
//!
//! Authority:
//! - Real-corpus branch-margin census (`verifyzimtohrli#396`) receipt comment:
//!   https://github.com/turian/verifyzimtohrli/issues/396#issuecomment-7860849748
//! - Single-factor and joint rank-flip ablation (`verifyzimtohrli#397`) receipt comment:
//!   https://github.com/turian/verifyzimtohrli/issues/397#issuecomment-7860849946
//! - Ephemeral Modal NVIDIA L4 run `ap-VxFHGct8FhV5LdX2wn2Jwt` (`696.8 s` wall,
//!   `torchzimtohrli==0.9.3`, `torch 2.16.0+cu132`, CUDA `13.2`, script SHA-256
//!   `36701201826cb052125e3f70276887bef99b77ac31d49db6495d22f6521405a7`).

const ALGEBRAIC_TOL: f64 = 1e-12;
const EXPECTED_TOTAL_DTW_STEPS: u64 = 1_199_286;
const EXPECTED_VOIP_NEGATIVE_C8_CELLS: u64 = 245_540;
const EXPECTED_TOTAL_EXACT_C8_HITS: u64 = 3;
const EXPECTED_TOTAL_UNIQUE_SPECS: u64 = 2_024;
const EXPECTED_TOTAL_WITHIN_PAIRS: u64 = 8_286;
const EXPECTED_TOTAL_GLOBAL_PAIRS: u64 = 89_601;
const MAX_F1_ALLOWED_DRIFT: f64 = 5.960464477539062e-7;
const EXPECTED_JOINT_MIN_DELTA: f64 = -0.10162752836366218;
const EXPECTED_JOINT_MAX_DELTA: f64 = -0.010177833235303524;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CiExpectation {
    StrictlyPositive,
    PositiveCrossingZero,
    StrictlyNegative,
    NegativeCrossingZero,
}

#[derive(Clone, Copy, Debug)]
struct DtwMarginRow {
    corpus: &'static str,
    n_channels: u64,
    total_steps: u64,
    exact_ties_total: u64,
    le_1ulp_pos: u64,
    lt_1e6_pos: u64,
    min_pos_margin: f64,
    min_pos_ulps: f64,
    flip_max_abs_delta: f64,
    reconverged_channels: u64,
    endpoint_changed_channels: u64,
    reconv_max_steps: u64,
}

#[derive(Clone, Copy, Debug)]
struct ClappingDetourWitness {
    d_canon: f64,
    d_flip: f64,
    abs_delta_flip: f64,
    min_margin: f64,
    reconv_steps: u64,
}

#[derive(Clone, Copy, Debug)]
struct NsimC8Row {
    corpus: &'static str,
    is_voip: bool,
    total_cells: u64,
    neg_cells: u64,
    pos_lt_c8: u64,
    exact_c8: u64,
    clamped_le_c8: u64,
    gt_c8: u64,
    recorded_clamped_frac: f64,
}

#[derive(Clone, Copy, Debug)]
struct RescaleRow {
    corpus: &'static str,
    n_channels: u64,
    branch_gt: u64,
    branch_lt: u64,
    branch_eq: u64,
    n_specs: u64,
    argmax_exact_ties: u64,
    argmax_le_1ulp_pos: u64,
    min_argmax_rel_margin: f64,
}

#[derive(Clone, Copy, Debug)]
struct WindowMeanRow {
    corpus: &'static str,
    max_prefix: f64,
    max_abs_err_vs_f32: f64,
    /// `floor(log2(|prefix| / |window|))`; values `> 24` exceed binary32's
    /// 24-bit significand so the prefix-subtracted window is pure rounding residue.
    max_cancel_log2: u32,
    neg_var_cells: u64,
}

#[derive(Clone, Copy, Debug)]
struct F1RankingInertRow {
    corpus: &'static str,
    within_pairs: u64,
    within_flips: u64,
    global_pairs: u64,
    global_flips: u64,
    tie_collapse_or_break: u64,
    max_abs_delta: f64,
    delta_spearman: f64,
    ci95_lo: f64,
    ci95_hi: f64,
}

#[derive(Clone, Copy, Debug)]
struct AblationContrastRow {
    label: &'static str,
    base_rho: f64,
    arm_rho: f64,
    recorded_delta: f64,
    ci95_lo: f64,
    ci95_hi: f64,
    expectation: CiExpectation,
}

const DTW_MARGIN_ROWS: [DtwMarginRow; 4] = [
    DtwMarginRow {
        corpus: "ODAQ_420_trial_ch",
        n_channels: 420,
        total_steps: 574_235,
        exact_ties_total: 0,
        le_1ulp_pos: 0,
        lt_1e6_pos: 0,
        min_pos_margin: 2.1256230411381694e-6,
        min_pos_ulps: 9_348_589.0,
        flip_max_abs_delta: 0.0003401637077331543,
        reconverged_channels: 412,
        endpoint_changed_channels: 8,
        reconv_max_steps: 24,
    },
    DtwMarginRow {
        corpus: "EARS_144_ch",
        n_channels: 144,
        total_steps: 89_208,
        exact_ties_total: 0,
        le_1ulp_pos: 0,
        lt_1e6_pos: 0,
        min_pos_margin: 1.4575140085071325e-5,
        min_pos_ulps: 128_204_288.0,
        flip_max_abs_delta: 0.00003427267074584961,
        reconverged_channels: 144,
        endpoint_changed_channels: 0,
        reconv_max_steps: 2,
    },
    DtwMarginRow {
        corpus: "NISQA_TEST_FOR_240_ch",
        n_channels: 240,
        total_steps: 278_746,
        exact_ties_total: 0,
        le_1ulp_pos: 0,
        lt_1e6_pos: 0,
        min_pos_margin: 7.732842959740083e-6,
        min_pos_ulps: 34_009_403.0,
        flip_max_abs_delta: 0.0011423230171203613,
        reconverged_channels: 239,
        endpoint_changed_channels: 1,
        reconv_max_steps: 54,
    },
    DtwMarginRow {
        corpus: "NISQA_TEST_P501_240_ch",
        n_channels: 240,
        total_steps: 257_097,
        exact_ties_total: 0,
        le_1ulp_pos: 0,
        lt_1e6_pos: 0,
        min_pos_margin: 1.3600829333881848e-6,
        min_pos_ulps: 2_990_854.0,
        flip_max_abs_delta: 0.00207442045211792,
        reconverged_channels: 237,
        endpoint_changed_channels: 3,
        reconv_max_steps: 56,
    },
];

const PE_39_CLAPPING_CH1_WITNESS: ClappingDetourWitness = ClappingDetourWitness {
    d_canon: 0.032743752002716064,
    d_flip: 0.03308391571044922,
    abs_delta_flip: 0.0003401637077331543,
    min_margin: 0.0025890738227190013,
    reconv_steps: 24,
};

const NSIM_C8_ROWS: [NsimC8Row; 4] = [
    NsimC8Row {
        corpus: "ODAQ_420_trial_ch",
        is_voip: false,
        total_cells: 73_555_840,
        neg_cells: 52_716,
        pos_lt_c8: 1_178_754,
        exact_c8: 0,
        clamped_le_c8: 1_231_470,
        gt_c8: 72_324_370,
        recorded_clamped_frac: 0.016741974532545615,
    },
    NsimC8Row {
        corpus: "EARS_144_ch",
        is_voip: false,
        total_cells: 11_437_056,
        neg_cells: 12,
        pos_lt_c8: 15_064,
        exact_c8: 0,
        clamped_le_c8: 15_076,
        gt_c8: 11_421_980,
        recorded_clamped_frac: 0.0013181713895603904,
    },
    NsimC8Row {
        corpus: "NISQA_TEST_FOR_240_ch",
        is_voip: true,
        total_cells: 35_710_208,
        neg_cells: 100_263,
        pos_lt_c8: 1_954_494,
        exact_c8: 2,
        clamped_le_c8: 2_054_759,
        gt_c8: 33_655_449,
        recorded_clamped_frac: 0.05753982166667861,
    },
    NsimC8Row {
        corpus: "NISQA_TEST_P501_240_ch",
        is_voip: true,
        total_cells: 32_939_136,
        neg_cells: 145_277,
        pos_lt_c8: 1_753_799,
        exact_c8: 1,
        clamped_le_c8: 1_899_077,
        gt_c8: 31_040_059,
        recorded_clamped_frac: 0.057654123046821874,
    },
];

const RESCALE_ODAQ_TRIAL_ROW: RescaleRow = RescaleRow {
    corpus: "ODAQ_420_trial_ch",
    n_channels: 420,
    branch_gt: 252,
    branch_lt: 166,
    branch_eq: 2,
    n_specs: 840,
    argmax_exact_ties: 0,
    argmax_le_1ulp_pos: 0,
    min_argmax_rel_margin: 0.000033669358139809474,
};

const RESCALE_UNIQUE_ROWS: [RescaleRow; 4] = [
    RescaleRow {
        corpus: "ODAQ_388_unique_ch",
        n_channels: 388,
        branch_gt: 220,
        branch_lt: 166,
        branch_eq: 2,
        n_specs: 776,
        argmax_exact_ties: 0,
        argmax_le_1ulp_pos: 0,
        min_argmax_rel_margin: 0.000033669358139809474,
    },
    RescaleRow {
        corpus: "EARS_144_ch",
        n_channels: 144,
        branch_gt: 123,
        branch_lt: 21,
        branch_eq: 0,
        n_specs: 288,
        argmax_exact_ties: 0,
        argmax_le_1ulp_pos: 0,
        min_argmax_rel_margin: 0.000025374324144303783,
    },
    RescaleRow {
        corpus: "NISQA_TEST_FOR_240_ch",
        n_channels: 240,
        branch_gt: 206,
        branch_lt: 34,
        branch_eq: 0,
        n_specs: 480,
        argmax_exact_ties: 0,
        argmax_le_1ulp_pos: 0,
        min_argmax_rel_margin: 0.000011547927901648753,
    },
    RescaleRow {
        corpus: "NISQA_TEST_P501_240_ch",
        n_channels: 240,
        branch_gt: 212,
        branch_lt: 28,
        branch_eq: 0,
        n_specs: 480,
        argmax_exact_ties: 0,
        argmax_le_1ulp_pos: 0,
        min_argmax_rel_margin: 0.00001585014182169295,
    },
];

const WINDOW_MEAN_ROWS: [WindowMeanRow; 4] = [
    WindowMeanRow {
        corpus: "ODAQ_388_unique_ch db2",
        max_prefix: 442_010.71875,
        max_abs_err_vs_f32: 0.146240234375,
        max_cancel_log2: 38,
        neg_var_cells: 0,
    },
    WindowMeanRow {
        corpus: "EARS_144_ch dadb",
        max_prefix: 89_047.71875,
        max_abs_err_vs_f32: 0.016357421875,
        max_cancel_log2: 32,
        neg_var_cells: 0,
    },
    WindowMeanRow {
        corpus: "NISQA_TEST_FOR_240_ch dadb",
        max_prefix: 173_974.0,
        max_abs_err_vs_f32: 0.08538818359375,
        max_cancel_log2: 40,
        neg_var_cells: 0,
    },
    WindowMeanRow {
        corpus: "NISQA_TEST_P501_240_ch dadb",
        max_prefix: 97_160.78125,
        max_abs_err_vs_f32: 0.04632568359375,
        max_cancel_log2: 40,
        neg_var_cells: 0,
    },
];

const F1_RANKING_INERT_ROWS: [F1RankingInertRow; 4] = [
    F1RankingInertRow {
        corpus: "ODAQ_all",
        within_pairs: 630,
        within_flips: 0,
        global_pairs: 21_945,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 9.008186831194198e-8,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
    F1RankingInertRow {
        corpus: "EARS_EMO_OpenACE",
        within_pairs: 216,
        within_flips: 0,
        global_pairs: 10_296,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 5.960464477539063e-8,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
    F1RankingInertRow {
        corpus: "NISQA_TEST_FOR",
        within_pairs: 360,
        within_flips: 0,
        global_pairs: 28_680,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 3.5762786865234375e-7,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
    F1RankingInertRow {
        corpus: "NISQA_TEST_P501",
        within_pairs: 7_080,
        within_flips: 0,
        global_pairs: 28_680,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 5.960464477539062e-7,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
];

const F1B_RANKING_INERT_ROWS: [F1RankingInertRow; 4] = [
    F1RankingInertRow {
        corpus: "F1b_direct_win_f64 ODAQ_all",
        within_pairs: 630,
        within_flips: 0,
        global_pairs: 21_945,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 9.008186831194198e-8,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
    F1RankingInertRow {
        corpus: "F1b_direct_win_f64 EARS_EMO_OpenACE",
        within_pairs: 216,
        within_flips: 0,
        global_pairs: 10_296,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 5.960464477539063e-8,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
    F1RankingInertRow {
        corpus: "F1b_direct_win_f64 NISQA_TEST_FOR",
        within_pairs: 360,
        within_flips: 0,
        global_pairs: 28_680,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 3.5762786865234375e-7,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
    F1RankingInertRow {
        corpus: "F1b_direct_win_f64 NISQA_TEST_P501",
        within_pairs: 7_080,
        within_flips: 0,
        global_pairs: 28_680,
        global_flips: 0,
        tie_collapse_or_break: 0,
        max_abs_delta: 5.960464477539062e-7,
        delta_spearman: 0.0,
        ci95_lo: 0.0,
        ci95_hi: 0.0,
    },
];

const F2_NSIM_5X5_ROWS: [AblationContrastRow; 4] = [
    AblationContrastRow {
        label: "F2_jasa_5x5 ODAQ_all (neutral)",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8357711516974424,
        recorded_delta: -0.0011079273500966824,
        ci95_lo: -0.009424165766938372,
        ci95_hi: 0.004463565714948446,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "F2_jasa_5x5 EARS_EMO_OpenACE (neutral)",
        base_rho: 0.7436884405078811,
        arm_rho: 0.74293488144844,
        recorded_delta: -0.0007535590594410779,
        ci95_lo: -0.013244885419452209,
        ci95_hi: 0.011701452034190889,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "F2_jasa_5x5 NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.6069799208481944,
        recorded_delta: -0.03222763955634589,
        ci95_lo: -0.04541810984680922,
        ci95_hi: -0.02054992474924676,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F2_jasa_5x5 NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6867504587114754,
        recorded_delta: -0.01397297956431176,
        ci95_lo: -0.029715154260971478,
        ci95_hi: -0.001507043230882126,
        expectation: CiExpectation::StrictlyNegative,
    },
];

const F3A_LP_SUM_ROWS: [AblationContrastRow; 4] = [
    AblationContrastRow {
        label: "F3a_jasa_lp_sum ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.7998885595903902,
        recorded_delta: -0.03699051945714893,
        ci95_lo: -0.06236289029227343,
        ci95_hi: -0.012144339482462163,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3a_jasa_lp_sum EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7032032288530524,
        recorded_delta: -0.04048521165482866,
        ci95_lo: -0.07283515364205366,
        ci95_hi: -0.007151927775707004,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3a_jasa_lp_sum NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.5215682121993481,
        recorded_delta: -0.11763934820519217,
        ci95_lo: -0.1591640315186781,
        ci95_hi: -0.07916904821294588,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3a_jasa_lp_sum NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6641575528288007,
        recorded_delta: -0.03656588544698647,
        ci95_lo: -0.06931777873230571,
        ci95_hi: -0.009536767963036442,
        expectation: CiExpectation::StrictlyNegative,
    },
];

const F3B_LP_QUASI_ROWS: [AblationContrastRow; 4] = [
    AblationContrastRow {
        label: "F3b_jasa_lp_quasi ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8019599301975594,
        recorded_delta: -0.03491914884997971,
        ci95_lo: -0.06547538613354335,
        ci95_hi: -0.002608033180653184,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3b_jasa_lp_quasi EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.6748030950208345,
        recorded_delta: -0.06888534548704661,
        ci95_lo: -0.11717322567908076,
        ci95_hi: -0.0220061305282605,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3b_jasa_lp_quasi NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.54376817287798,
        recorded_delta: -0.09543938752656034,
        ci95_lo: -0.1502836830693234,
        ci95_hi: -0.04520363362118741,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3b_jasa_lp_quasi NISQA_TEST_P501 (CI crosses zero)",
        base_rho: 0.7007234382757872,
        arm_rho: 0.663071923071412,
        recorded_delta: -0.03765151520437515,
        ci95_lo: -0.09180747426881533,
        ci95_hi: 0.00883446423981174,
        expectation: CiExpectation::NegativeCrossingZero,
    },
];

const F3C_L2_P_ROWS: [AblationContrastRow; 4] = [
    AblationContrastRow {
        label: "F3c_jasa_l2_p ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8177974601073636,
        recorded_delta: -0.01908161894017546,
        ci95_lo: -0.033983456470813134,
        ci95_hi: -0.00737327543590056,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3c_jasa_l2_p EARS_EMO_OpenACE (neutral, CI crosses zero)",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7428786157053351,
        recorded_delta: -0.0008098248025459887,
        ci95_lo: -0.009852573681484072,
        ci95_hi: 0.008035832462043733,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "F3c_jasa_l2_p NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.599382444716285,
        recorded_delta: -0.03982511568825531,
        ci95_lo: -0.07488435938898018,
        ci95_hi: -0.007962960549407911,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F3c_jasa_l2_p NISQA_TEST_P501 (CI crosses zero)",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6732475859153573,
        recorded_delta: -0.02747585236042993,
        ci95_lo: -0.06495294291380997,
        ci95_hi: 0.0015561479333072372,
        expectation: CiExpectation::NegativeCrossingZero,
    },
];

const F4_LEVEL_CONTRACTION_ROWS: [AblationContrastRow; 4] = [
    AblationContrastRow {
        label: "F4_jasa_82pct_lin NISQA_TEST_FOR (positive VoIP gain)",
        base_rho: 0.6392075604045403,
        arm_rho: 0.6753394103017524,
        recorded_delta: 0.036131849897212076,
        ci95_lo: 0.013829313411219719,
        ci95_hi: 0.0609125083419483,
        expectation: CiExpectation::StrictlyPositive,
    },
    AblationContrastRow {
        label: "F4_jasa_82pct_lin NISQA_TEST_P501 (positive VoIP gain)",
        base_rho: 0.7007234382757872,
        arm_rho: 0.7354253916243221,
        recorded_delta: 0.034701953348534875,
        ci95_lo: 0.002947087024718323,
        ci95_hi: 0.07590723504252782,
        expectation: CiExpectation::StrictlyPositive,
    },
    AblationContrastRow {
        label: "F4_jasa_82pct_lin ODAQ_all (contrary mild negative drop)",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8296542264855924,
        recorded_delta: -0.007224852561946715,
        ci95_lo: -0.013727328325573985,
        ci95_hi: -0.0016649331613094907,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F4_jasa_82pct_lin EARS_EMO_OpenACE (non-significant negative)",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7312697872082912,
        recorded_delta: -0.01241865329958991,
        ci95_lo: -0.03908820303871916,
        ci95_hi: 0.006958582475060276,
        expectation: CiExpectation::NegativeCrossingZero,
    },
];

const F4B_LEVEL_CONTRACTION_POW_ROWS: [AblationContrastRow; 4] = [
    AblationContrastRow {
        label: "F4b_jasa_82pct_pow NISQA_TEST_FOR (positive VoIP gain)",
        base_rho: 0.6392075604045403,
        arm_rho: 0.67440621939204,
        recorded_delta: 0.03519865898749974,
        ci95_lo: 0.011025381811434717,
        ci95_hi: 0.061861785785985356,
        expectation: CiExpectation::StrictlyPositive,
    },
    AblationContrastRow {
        label: "F4b_jasa_82pct_pow NISQA_TEST_P501 (positive VoIP gain)",
        base_rho: 0.7007234382757872,
        arm_rho: 0.7369355499313813,
        recorded_delta: 0.036212111655594126,
        ci95_lo: 0.0033762871414566554,
        ci95_hi: 0.07892941927060762,
        expectation: CiExpectation::StrictlyPositive,
    },
    AblationContrastRow {
        label: "F4b_jasa_82pct_pow ODAQ_all (contrary mild negative drop)",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8293749769605095,
        recorded_delta: -0.007504102087029563,
        ci95_lo: -0.013781252926367402,
        ci95_hi: -0.0018995163619889516,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "F4b_jasa_82pct_pow EARS_EMO_OpenACE (non-significant negative)",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7312697872082912,
        recorded_delta: -0.01241865329958991,
        ci95_lo: -0.03908820303871916,
        ci95_hi: 0.006958582475060276,
        expectation: CiExpectation::NegativeCrossingZero,
    },
];

const J_F2_F4_LIN_ROWS: [AblationContrastRow; 4] = [
    AblationContrastRow {
        label: "J_F2_F4_lin ODAQ_all (CI crosses zero)",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8311301671309259,
        recorded_delta: -0.0057489119166131974,
        ci95_lo: -0.015498395014127874,
        ci95_hi: 0.0014194667343219885,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_F2_F4_lin EARS_EMO_OpenACE (CI crosses zero)",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7334078854462788,
        recorded_delta: -0.010280555061602303,
        ci95_lo: -0.03795036079238678,
        ci95_hi: 0.01176841879155629,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_F2_F4_lin NISQA_TEST_FOR (CI crosses zero)",
        base_rho: 0.6392075604045403,
        arm_rho: 0.643444681176918,
        recorded_delta: 0.0042371207723777005,
        ci95_lo: -0.01688783625296281,
        ci95_hi: 0.02561649758135528,
        expectation: CiExpectation::PositiveCrossingZero,
    },
    AblationContrastRow {
        label: "J_F2_F4_lin NISQA_TEST_P501 (CI crosses zero)",
        base_rho: 0.7007234382757872,
        arm_rho: 0.72076700246908,
        recorded_delta: 0.020043564193292784,
        ci95_lo: -0.013050516480176135,
        ci95_hi: 0.05981538046763046,
        expectation: CiExpectation::PositiveCrossingZero,
    },
];

const JOINT_JASA_NEGATIVE_ROWS: [AblationContrastRow; 12] = [
    AblationContrastRow {
        label: "J_jasa_lp_sum ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8020635959145276,
        recorded_delta: -0.03481548313301153,
        ci95_lo: -0.06332323182087574,
        ci95_hi: -0.014363094852578308,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_sum EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7103509877182049,
        recorded_delta: -0.03333745278967615,
        ci95_lo: -0.05803565127506645,
        ci95_hi: -0.007893129536671194,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_sum NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.5377046021762675,
        recorded_delta: -0.10150295822827282,
        ci95_lo: -0.1372918969458069,
        ci95_hi: -0.06779603174776536,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_sum NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6851270059755163,
        recorded_delta: -0.015596432300270857,
        ci95_lo: -0.045037418148768486,
        ci95_hi: 0.011199234701502152,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8003233076909253,
        recorded_delta: -0.03655577135661381,
        ci95_lo: -0.06869649769145811,
        ci95_hi: -0.009707651102723945,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.6890604324254611,
        recorded_delta: -0.054628008082419965,
        ci95_lo: -0.08859784448240414,
        ci95_hi: -0.02172161793503009,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.5732153375656666,
        recorded_delta: -0.06599222283887374,
        ci95_lo: -0.11432902898465941,
        ci95_hi: -0.01964336405998625,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6790043319539376,
        recorded_delta: -0.02171910632184959,
        ci95_lo: -0.07321792462532194,
        ci95_hi: 0.019637003846516354,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8156619463378205,
        recorded_delta: -0.02121713270971859,
        ci95_lo: -0.046456266819944414,
        ci95_hi: -0.00902002038723278,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7334038664646284,
        recorded_delta: -0.01028457404325267,
        ci95_lo: -0.04074887100890217,
        ci95_hi: 0.013151700922266123,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.5965867783677001,
        recorded_delta: -0.042620782036840166,
        ci95_lo: -0.08618293297449364,
        ci95_hi: -0.002078765896157523,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6905456050404837,
        recorded_delta: -0.010177833235303524,
        ci95_lo: -0.06257349623420892,
        ci95_hi: 0.04136412828958474,
        expectation: CiExpectation::NegativeCrossingZero,
    },
];

const JOINT_JASA_F1_NEGATIVE_ROWS: [AblationContrastRow; 12] = [
    AblationContrastRow {
        label: "J_jasa_lp_sum_F1 ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8020635959145276,
        recorded_delta: -0.03481548313301153,
        ci95_lo: -0.06332323182087574,
        ci95_hi: -0.014363094852578308,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_sum_F1 EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7103509877182049,
        recorded_delta: -0.03333745278967615,
        ci95_lo: -0.05803565127506645,
        ci95_hi: -0.007893129536671194,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_sum_F1 NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.5375800320408781,
        recorded_delta: -0.10162752836366218,
        ci95_lo: -0.13753894759982038,
        ci95_hi: -0.06792710912582445,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_sum_F1 NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6851270059755163,
        recorded_delta: -0.015596432300270857,
        ci95_lo: -0.045037418148768486,
        ci95_hi: 0.011199234701502152,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi_F1 ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8003233076909253,
        recorded_delta: -0.03655577135661381,
        ci95_lo: -0.06869649769145811,
        ci95_hi: -0.009707651102723945,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi_F1 EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.6890604324254611,
        recorded_delta: -0.054628008082419965,
        ci95_lo: -0.08859784448240414,
        ci95_hi: -0.02172161793503009,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi_F1 NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.5732153375656666,
        recorded_delta: -0.06599222283887374,
        ci95_lo: -0.11432902898465941,
        ci95_hi: -0.01964336405998625,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_lp_quasi_F1 NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6791106811304911,
        recorded_delta: -0.02161275714529609,
        ci95_lo: -0.07293276155137669,
        ci95_hi: 0.019685821891886987,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p_F1 ODAQ_all",
        base_rho: 0.8368790790475391,
        arm_rho: 0.8156619463378205,
        recorded_delta: -0.02121713270971859,
        ci95_lo: -0.046456266819944414,
        ci95_hi: -0.00902002038723278,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p_F1 EARS_EMO_OpenACE",
        base_rho: 0.7436884405078811,
        arm_rho: 0.7334038664646284,
        recorded_delta: -0.01028457404325267,
        ci95_lo: -0.04074887100890217,
        ci95_hi: 0.013151700922266123,
        expectation: CiExpectation::NegativeCrossingZero,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p_F1 NISQA_TEST_FOR",
        base_rho: 0.6392075604045403,
        arm_rho: 0.5965867783677001,
        recorded_delta: -0.042620782036840166,
        ci95_lo: -0.08618293297449364,
        ci95_hi: -0.002078765896157523,
        expectation: CiExpectation::StrictlyNegative,
    },
    AblationContrastRow {
        label: "J_jasa_l2_p_F1 NISQA_TEST_P501",
        base_rho: 0.7007234382757872,
        arm_rho: 0.6905456050404837,
        recorded_delta: -0.010177833235303524,
        ci95_lo: -0.06257349623420892,
        ci95_hi: 0.04136412828958474,
        expectation: CiExpectation::NegativeCrossingZero,
    },
];

fn check_dtw_margin_census(rows: &[DtwMarginRow]) -> Result<(), String> {
    let mut total_steps = 0_u64;
    let mut global_min_margin = f64::INFINITY;
    let mut global_min_ulps = f64::INFINITY;
    let mut global_max_flip_delta = 0.0_f64;

    for row in rows {
        total_steps += row.total_steps;
        if row.reconverged_channels + row.endpoint_changed_channels != row.n_channels {
            return Err(format!(
                "{}: reconverged ({}) + endpoint_changed ({}) != n_channels ({})",
                row.corpus, row.reconverged_channels, row.endpoint_changed_channels, row.n_channels
            ));
        }
        if row.exact_ties_total != 0 || row.le_1ulp_pos != 0 || row.lt_1e6_pos != 0 {
            return Err(format!(
                "{}: expected zero exact/<=1-ULP/<1e-6 DTW ties, got ({}, {}, {})",
                row.corpus, row.exact_ties_total, row.le_1ulp_pos, row.lt_1e6_pos
            ));
        }
        if !(row.min_pos_margin > 1e-6 && row.min_pos_ulps > 2_000_000.0) {
            return Err(format!(
                "{}: DTW min positive margin too small ({}, {} ULPs)",
                row.corpus, row.min_pos_margin, row.min_pos_ulps
            ));
        }
        if row.reconv_max_steps < 2 {
            return Err(format!(
                "{}: expected reconv_max_steps >= 2, got {}",
                row.corpus, row.reconv_max_steps
            ));
        }
        global_min_margin = global_min_margin.min(row.min_pos_margin);
        global_min_ulps = global_min_ulps.min(row.min_pos_ulps);
        global_max_flip_delta = global_max_flip_delta.max(row.flip_max_abs_delta);
    }

    if total_steps != EXPECTED_TOTAL_DTW_STEPS {
        return Err(format!(
            "total DTW steps mismatch: got {total_steps}, expected {EXPECTED_TOTAL_DTW_STEPS}"
        ));
    }
    if (global_min_margin - 1.3600829333881848e-6).abs() > 1e-18
        || (global_min_ulps - 2_990_854.0).abs() > 1e-6
    {
        return Err(format!(
            "global minimum DTW margin mismatch: ({global_min_margin}, {global_min_ulps} ULPs)"
        ));
    }
    if global_max_flip_delta < 2.0e-3 {
        return Err(format!(
            "expected >= 2.0e-3 macroscopic 1%-tail flip jump on NISQA_TEST_P501, got {global_max_flip_delta}"
        ));
    }
    Ok(())
}

fn check_clapping_detour_witness(w: &ClappingDetourWitness) -> Result<(), String> {
    let computed_delta = (w.d_flip - w.d_canon).abs();
    if (computed_delta - w.abs_delta_flip).abs() > ALGEBRAIC_TOL {
        return Err(format!(
            "PE_39_clapping delta mismatch: computed {computed_delta}, recorded {}",
            w.abs_delta_flip
        ));
    }
    if w.reconv_steps != 24 {
        return Err(format!(
            "PE_39_clapping expected 24-step detour, got {}",
            w.reconv_steps
        ));
    }
    if !(w.abs_delta_flip > 3.40e-4 && w.abs_delta_flip < 3.41e-4 && w.min_margin > 2.5e-3) {
        return Err(format!(
            "PE_39_clapping witness out of bounds: delta={}, margin={}",
            w.abs_delta_flip, w.min_margin
        ));
    }
    Ok(())
}

fn check_nsim_c8_census(rows: &[NsimC8Row]) -> Result<(), String> {
    let mut voip_neg_cells = 0_u64;
    let mut total_exact_c8 = 0_u64;

    for row in rows {
        if row.neg_cells + row.pos_lt_c8 + row.exact_c8 != row.clamped_le_c8 {
            return Err(format!(
                "{}: clamped cell partition mismatch ({} + {} + {} != {})",
                row.corpus, row.neg_cells, row.pos_lt_c8, row.exact_c8, row.clamped_le_c8
            ));
        }
        if row.clamped_le_c8 + row.gt_c8 != row.total_cells {
            return Err(format!(
                "{}: total cell partition mismatch ({} + {} != {})",
                row.corpus, row.clamped_le_c8, row.gt_c8, row.total_cells
            ));
        }
        let frac = row.clamped_le_c8 as f64 / row.total_cells as f64;
        if (frac - row.recorded_clamped_frac).abs() > ALGEBRAIC_TOL {
            return Err(format!(
                "{}: clamped fraction mismatch: computed {frac}, recorded {}",
                row.corpus, row.recorded_clamped_frac
            ));
        }
        if row.is_voip {
            voip_neg_cells += row.neg_cells;
        }
        total_exact_c8 += row.exact_c8;
    }

    if voip_neg_cells != EXPECTED_VOIP_NEGATIVE_C8_CELLS {
        return Err(format!(
            "VoIP negative C8 cell total mismatch: got {voip_neg_cells}, expected {EXPECTED_VOIP_NEGATIVE_C8_CELLS}"
        ));
    }
    if total_exact_c8 != EXPECTED_TOTAL_EXACT_C8_HITS {
        return Err(format!(
            "exact == C8_f32 hit total mismatch: got {total_exact_c8}, expected {EXPECTED_TOTAL_EXACT_C8_HITS}"
        ));
    }
    Ok(())
}

fn check_rescale_row(row: &RescaleRow) -> Result<(), String> {
    if row.branch_gt + row.branch_lt + row.branch_eq != row.n_channels {
        return Err(format!(
            "{}: rescale branch partition mismatch ({} + {} + {} != {})",
            row.corpus, row.branch_gt, row.branch_lt, row.branch_eq, row.n_channels
        ));
    }
    if row.n_specs != 2 * row.n_channels {
        return Err(format!(
            "{}: expected 2 spectrograms per channel ({}), got {}",
            row.corpus,
            2 * row.n_channels,
            row.n_specs
        ));
    }
    if row.argmax_exact_ties != 0 || row.argmax_le_1ulp_pos != 0 {
        return Err(format!(
            "{}: expected zero intra-spectrogram argmax ties, got exact={}, <=1ulp={}",
            row.corpus, row.argmax_exact_ties, row.argmax_le_1ulp_pos
        ));
    }
    if !(row.min_argmax_rel_margin > 1e-5) {
        return Err(format!(
            "{}: intra-spectrogram argmax min relative margin too small ({})",
            row.corpus, row.min_argmax_rel_margin
        ));
    }
    Ok(())
}

fn check_rescale_census(trial_row: &RescaleRow, unique_rows: &[RescaleRow]) -> Result<(), String> {
    check_rescale_row(trial_row)?;
    if trial_row.n_channels != 420 || trial_row.branch_eq != 2 {
        return Err(format!(
            "{}: expected 420 trial channels with 2 exact peak ties, got ({}, {})",
            trial_row.corpus, trial_row.n_channels, trial_row.branch_eq
        ));
    }

    let mut total_unique_specs = 0_u64;
    let mut total_unique_peak_ties = 0_u64;
    for row in unique_rows {
        check_rescale_row(row)?;
        total_unique_specs += row.n_specs;
        total_unique_peak_ties += row.branch_eq;
    }
    if total_unique_specs != EXPECTED_TOTAL_UNIQUE_SPECS {
        return Err(format!(
            "unique spectrogram total mismatch: got {total_unique_specs}, expected {EXPECTED_TOTAL_UNIQUE_SPECS}"
        ));
    }
    if total_unique_peak_ties != 2 {
        return Err(format!(
            "expected 2 exact peak ties across unique channels, got {total_unique_peak_ties}"
        ));
    }
    Ok(())
}

fn check_window_mean_census(rows: &[WindowMeanRow]) -> Result<(), String> {
    let mut max_cancel = 0_u32;
    let mut max_err = 0.0_f64;
    for row in rows {
        if row.neg_var_cells != 0 {
            return Err(format!(
                "{}: expected 0 negative variance cells, got {}",
                row.corpus, row.neg_var_cells
            ));
        }
        if !(row.max_prefix > 0.0 && row.max_abs_err_vs_f32 > 0.0) {
            return Err(format!("{}: non-positive prefix/error metrics", row.corpus));
        }
        max_cancel = max_cancel.max(row.max_cancel_log2);
        max_err = max_err.max(row.max_abs_err_vs_f32);
    }
    if max_cancel != 40 {
        return Err(format!(
            "expected peak cancellation log2 of 40 (2^40 ratio) across corpora, got {max_cancel}"
        ));
    }
    if (max_err - 0.146240234375).abs() > ALGEBRAIC_TOL {
        return Err(format!(
            "expected peak 0.146240234375 internal window error on ODAQ db2, got {max_err}"
        ));
    }
    Ok(())
}

fn check_f1_ranking_inert(rows: &[F1RankingInertRow]) -> Result<(), String> {
    let mut total_within_pairs = 0_u64;
    let mut total_global_pairs = 0_u64;

    for row in rows {
        total_within_pairs += row.within_pairs;
        total_global_pairs += row.global_pairs;
        if row.within_flips != 0 || row.global_flips != 0 || row.tie_collapse_or_break != 0 {
            return Err(format!(
                "{}: expected zero F1 rank flips and tie changes, got within={}, global={}, ties={}",
                row.corpus, row.within_flips, row.global_flips, row.tie_collapse_or_break
            ));
        }
        if row.delta_spearman != 0.0 || row.ci95_lo != 0.0 || row.ci95_hi != 0.0 {
            return Err(format!(
                "{}: expected exact zero F1 delta_spearman and CI, got {} [{}, {}]",
                row.corpus, row.delta_spearman, row.ci95_lo, row.ci95_hi
            ));
        }
        if !(row.max_abs_delta > 0.0 && row.max_abs_delta <= MAX_F1_ALLOWED_DRIFT) {
            return Err(format!(
                "{}: F1 max_abs_delta {} outside (0, {}]",
                row.corpus, row.max_abs_delta, MAX_F1_ALLOWED_DRIFT
            ));
        }
    }

    if total_within_pairs != EXPECTED_TOTAL_WITHIN_PAIRS {
        return Err(format!(
            "total within-group pairs mismatch: got {total_within_pairs}, expected {EXPECTED_TOTAL_WITHIN_PAIRS}"
        ));
    }
    if total_global_pairs != EXPECTED_TOTAL_GLOBAL_PAIRS {
        return Err(format!(
            "total global pairs mismatch: got {total_global_pairs}, expected {EXPECTED_TOTAL_GLOBAL_PAIRS}"
        ));
    }
    Ok(())
}

fn check_ablation_contrasts(rows: &[AblationContrastRow]) -> Result<(), String> {
    for row in rows {
        if !(row.base_rho.is_finite()
            && row.arm_rho.is_finite()
            && row.recorded_delta.is_finite()
            && row.ci95_lo.is_finite()
            && row.ci95_hi.is_finite())
        {
            return Err(format!("{}: non-finite contrast entry", row.label));
        }
        let delta = row.arm_rho - row.base_rho;
        if (delta - row.recorded_delta).abs() > ALGEBRAIC_TOL {
            return Err(format!(
                "{}: algebraic delta mismatch: computed {delta}, recorded {}",
                row.label, row.recorded_delta
            ));
        }
        if !(row.ci95_lo < row.ci95_hi) {
            return Err(format!(
                "{}: inverted 95% CI [{}, {}]",
                row.label, row.ci95_lo, row.ci95_hi
            ));
        }
        match row.expectation {
            CiExpectation::StrictlyPositive => {
                if delta <= 0.0 || row.ci95_lo <= 0.0 {
                    return Err(format!(
                        "{}: expected strictly positive delta and 95% CI, got {delta} [{}, {}]",
                        row.label, row.ci95_lo, row.ci95_hi
                    ));
                }
            }
            CiExpectation::PositiveCrossingZero => {
                if delta <= 0.0 || !(row.ci95_lo < 0.0 && row.ci95_hi > 0.0) {
                    return Err(format!(
                        "{}: expected positive delta with 95% CI crossing zero, got {delta} [{}, {}]",
                        row.label, row.ci95_lo, row.ci95_hi
                    ));
                }
            }
            CiExpectation::StrictlyNegative => {
                if delta >= 0.0 || row.ci95_hi >= 0.0 {
                    return Err(format!(
                        "{}: expected strictly negative delta and 95% CI, got {delta} [{}, {}]",
                        row.label, row.ci95_lo, row.ci95_hi
                    ));
                }
            }
            CiExpectation::NegativeCrossingZero => {
                if delta >= 0.0 || !(row.ci95_lo < 0.0 && row.ci95_hi > 0.0) {
                    return Err(format!(
                        "{}: expected negative delta with 95% CI crossing zero, got {delta} [{}, {}]",
                        row.label, row.ci95_lo, row.ci95_hi
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_joint_jasa_range(
    plain_joint_rows: &[AblationContrastRow],
    f1_joint_rows: &[AblationContrastRow],
) -> Result<(), String> {
    let mut plain_crossing_zero = 0_usize;
    let mut f1_crossing_zero = 0_usize;
    let mut min_delta = f64::INFINITY;
    let mut max_delta = f64::NEG_INFINITY;

    for row in plain_joint_rows {
        if !(row.recorded_delta < -0.010 && row.recorded_delta > -0.102) {
            return Err(format!(
                "{}: joint JASA delta {} outside (-0.102, -0.010)",
                row.label, row.recorded_delta
            ));
        }
        if row.expectation == CiExpectation::NegativeCrossingZero {
            plain_crossing_zero += 1;
        }
        min_delta = min_delta.min(row.recorded_delta);
        max_delta = max_delta.max(row.recorded_delta);
    }
    for row in f1_joint_rows {
        if !(row.recorded_delta < -0.010 && row.recorded_delta > -0.102) {
            return Err(format!(
                "{}: joint JASA+F1 delta {} outside (-0.102, -0.010)",
                row.label, row.recorded_delta
            ));
        }
        if row.expectation == CiExpectation::NegativeCrossingZero {
            f1_crossing_zero += 1;
        }
        min_delta = min_delta.min(row.recorded_delta);
        max_delta = max_delta.max(row.recorded_delta);
    }

    if (min_delta - EXPECTED_JOINT_MIN_DELTA).abs() > ALGEBRAIC_TOL {
        return Err(format!(
            "joint JASA minimum delta mismatch: got {min_delta}, expected {EXPECTED_JOINT_MIN_DELTA} (-0.1016 from J_jasa_lp_sum_F1 NISQA_TEST_FOR)"
        ));
    }
    if (max_delta - EXPECTED_JOINT_MAX_DELTA).abs() > ALGEBRAIC_TOL {
        return Err(format!(
            "joint JASA maximum delta mismatch: got {max_delta}, expected {EXPECTED_JOINT_MAX_DELTA} (-0.0102 from J_jasa_l2_p/J_jasa_l2_p_F1 NISQA_TEST_P501)"
        ));
    }
    if plain_crossing_zero != 4 {
        return Err(format!(
            "expected exactly 4 zero-crossing plain joint JASA CIs (3 P501 + EARS J_jasa_l2_p), got {plain_crossing_zero}"
        ));
    }
    if f1_crossing_zero != 4 {
        return Err(format!(
            "expected exactly 4 zero-crossing F1 joint JASA CIs (3 P501 + EARS J_jasa_l2_p_F1), got {f1_crossing_zero}"
        ));
    }
    Ok(())
}

#[test]
fn margins_and_jasa_ablation_receipt_invariants() {
    check_dtw_margin_census(&DTW_MARGIN_ROWS).unwrap();
    check_clapping_detour_witness(&PE_39_CLAPPING_CH1_WITNESS).unwrap();
    check_nsim_c8_census(&NSIM_C8_ROWS).unwrap();
    check_rescale_census(&RESCALE_ODAQ_TRIAL_ROW, &RESCALE_UNIQUE_ROWS).unwrap();
    check_window_mean_census(&WINDOW_MEAN_ROWS).unwrap();
    check_f1_ranking_inert(&F1_RANKING_INERT_ROWS).unwrap();
    check_f1_ranking_inert(&F1B_RANKING_INERT_ROWS).unwrap();
    check_ablation_contrasts(&F2_NSIM_5X5_ROWS).unwrap();
    check_ablation_contrasts(&F3A_LP_SUM_ROWS).unwrap();
    check_ablation_contrasts(&F3B_LP_QUASI_ROWS).unwrap();
    check_ablation_contrasts(&F3C_L2_P_ROWS).unwrap();
    check_ablation_contrasts(&F4_LEVEL_CONTRACTION_ROWS).unwrap();
    check_ablation_contrasts(&F4B_LEVEL_CONTRACTION_POW_ROWS).unwrap();
    check_ablation_contrasts(&J_F2_F4_LIN_ROWS).unwrap();
    check_ablation_contrasts(&JOINT_JASA_NEGATIVE_ROWS).unwrap();
    check_ablation_contrasts(&JOINT_JASA_F1_NEGATIVE_ROWS).unwrap();
    check_joint_jasa_range(&JOINT_JASA_NEGATIVE_ROWS, &JOINT_JASA_F1_NEGATIVE_ROWS).unwrap();
}

#[test]
fn planted_mistake_negative_controls_fail() {
    // Control 1: Planting a single exact DTW tie must fail the branch-margin census.
    let mut dtw_tie = DTW_MARGIN_ROWS;
    dtw_tie[0].exact_ties_total = 1;
    assert!(
        check_dtw_margin_census(&dtw_tie).is_err(),
        "planted DTW exact tie unexpectedly passed"
    );

    // Control 2: Perturbing a corpus DTW step count must fail the total-step sum check.
    let mut bad_dtw_steps = DTW_MARGIN_ROWS;
    bad_dtw_steps[1].total_steps += 1;
    assert!(
        check_dtw_margin_census(&bad_dtw_steps).is_err(),
        "perturbed DTW total step count unexpectedly passed"
    );

    // Control 3: Corrupting the PE_39_clapping 24-step detour jump must fail.
    let mut bad_clapping = PE_39_CLAPPING_CH1_WITNESS;
    bad_clapping.d_flip = bad_clapping.d_canon;
    assert!(
        check_clapping_detour_witness(&bad_clapping).is_err(),
        "corrupted PE_39_clapping witness unexpectedly passed"
    );

    // Control 4: Breaking the NSIM C_8 cell partition must fail.
    let mut bad_c8 = NSIM_C8_ROWS;
    bad_c8[2].neg_cells += 1;
    assert!(
        check_nsim_c8_census(&bad_c8).is_err(),
        "corrupted NSIM C_8 cell partition unexpectedly passed"
    );

    // Control 5: Breaking RescaleToMatchEnergy branch counts or planting an argmax tie must fail.
    let mut bad_rescale_branch = RESCALE_ODAQ_TRIAL_ROW;
    bad_rescale_branch.branch_gt += 1;
    assert!(
        check_rescale_census(&bad_rescale_branch, &RESCALE_UNIQUE_ROWS).is_err(),
        "corrupted RescaleToMatchEnergy branch sum unexpectedly passed"
    );
    let mut bad_rescale_argmax = RESCALE_UNIQUE_ROWS;
    bad_rescale_argmax[2].argmax_exact_ties = 1;
    assert!(
        check_rescale_census(&RESCALE_ODAQ_TRIAL_ROW, &bad_rescale_argmax).is_err(),
        "planted intra-spectrogram argmax tie unexpectedly passed"
    );

    // Control 6: Planting a negative variance cell in WindowMean must fail.
    let mut bad_wm = WINDOW_MEAN_ROWS;
    bad_wm[0].neg_var_cells = 1;
    assert!(
        check_window_mean_census(&bad_wm).is_err(),
        "planted negative WindowMean variance cell unexpectedly passed"
    );

    // Control 7: Planting a single F1 rank flip must fail ranking-inertness.
    let mut bad_f1_flip = F1_RANKING_INERT_ROWS;
    bad_f1_flip[3].within_flips = 1;
    assert!(
        check_f1_ranking_inert(&bad_f1_flip).is_err(),
        "planted F1 rank flip unexpectedly passed"
    );

    // Control 8: Exceeding the 5.96e-7 F1 drift cap must fail.
    let mut bad_f1_drift = F1_RANKING_INERT_ROWS;
    bad_f1_drift[0].max_abs_delta = 1.0e-5;
    assert!(
        check_f1_ranking_inert(&bad_f1_drift).is_err(),
        "excessive F1 drift unexpectedly passed"
    );

    // Control 9: Widening F4 NISQA_TEST_FOR CI to straddle zero must fail.
    let mut bad_f4_voip_ci = F4_LEVEL_CONTRACTION_ROWS;
    bad_f4_voip_ci[0].ci95_lo = -0.001;
    assert!(
        check_ablation_contrasts(&bad_f4_voip_ci).is_err(),
        "F4 VoIP CI straddling zero unexpectedly passed"
    );

    // Control 10: Flipping F4 ODAQ_all contrary negative drop positive must fail.
    let mut bad_f4_odaq = F4_LEVEL_CONTRACTION_ROWS;
    bad_f4_odaq[2].arm_rho = bad_f4_odaq[2].base_rho + 0.0072;
    bad_f4_odaq[2].recorded_delta = bad_f4_odaq[2].arm_rho - bad_f4_odaq[2].base_rho;
    bad_f4_odaq[2].ci95_lo = 0.001;
    bad_f4_odaq[2].ci95_hi = 0.014;
    assert!(
        check_ablation_contrasts(&bad_f4_odaq).is_err(),
        "flipped F4 ODAQ contrary negative contrast unexpectedly passed"
    );

    // Control 11: Widening F3a NISQA_TEST_P501 strictly negative CI to include zero must fail.
    let mut bad_f3a_ci = F3A_LP_SUM_ROWS;
    bad_f3a_ci[3].ci95_hi = 0.002;
    assert!(
        check_ablation_contrasts(&bad_f3a_ci).is_err(),
        "F3a strictly-negative CI widened past zero unexpectedly passed"
    );

    // Control 12: NegativeCrossingZero must reject a planted CI excluding zero on either side.
    let mut bad_neg_cross_hi = F4_LEVEL_CONTRACTION_ROWS;
    bad_neg_cross_hi[3].ci95_hi = -0.001;
    assert!(
        check_ablation_contrasts(&bad_neg_cross_hi).is_err(),
        "NegativeCrossingZero row with strictly negative CI unexpectedly passed"
    );
    let mut bad_neg_cross_lo = F4_LEVEL_CONTRACTION_ROWS;
    bad_neg_cross_lo[3].ci95_lo = 0.001;
    assert!(
        check_ablation_contrasts(&bad_neg_cross_lo).is_err(),
        "NegativeCrossingZero row with strictly positive CI unexpectedly passed"
    );

    // Control 13: PositiveCrossingZero must reject a planted CI excluding zero.
    let mut bad_pos_cross = J_F2_F4_LIN_ROWS;
    bad_pos_cross[2].ci95_lo = 0.001;
    assert!(
        check_ablation_contrasts(&bad_pos_cross).is_err(),
        "PositiveCrossingZero row with strictly positive CI unexpectedly passed"
    );

    // Control 14: Flipping a Joint JASA arm positive must fail contrast verification.
    let mut bad_joint = JOINT_JASA_NEGATIVE_ROWS;
    bad_joint[3].arm_rho = bad_joint[3].base_rho + 0.015;
    bad_joint[3].recorded_delta = bad_joint[3].arm_rho - bad_joint[3].base_rho;
    assert!(
        check_ablation_contrasts(&bad_joint).is_err(),
        "sign-flipped Joint JASA row unexpectedly passed"
    );

    // Control 15: Joint JASA delta outside (-0.102, -0.010) must fail the range check.
    let mut bad_joint_too_small = JOINT_JASA_NEGATIVE_ROWS;
    bad_joint_too_small[11].recorded_delta = -0.005;
    let err = check_joint_jasa_range(&bad_joint_too_small, &JOINT_JASA_F1_NEGATIVE_ROWS)
        .expect_err("Joint JASA delta above -0.010 unexpectedly passed");
    assert!(
        err.contains("outside (-0.102, -0.010)"),
        "unexpected error: {err}"
    );
    let mut bad_joint_too_large = JOINT_JASA_NEGATIVE_ROWS;
    bad_joint_too_large[2].recorded_delta = -0.110;
    let err = check_joint_jasa_range(&bad_joint_too_large, &JOINT_JASA_F1_NEGATIVE_ROWS)
        .expect_err("Joint JASA delta below -0.102 unexpectedly passed");
    assert!(
        err.contains("outside (-0.102, -0.010)"),
        "unexpected error: {err}"
    );

    // Control 16: Planting a rank flip or drift excess in F1b_direct_win_f64 must fail.
    let mut bad_f1b_flip = F1B_RANKING_INERT_ROWS;
    bad_f1b_flip[2].global_flips = 1;
    let err = check_f1_ranking_inert(&bad_f1b_flip)
        .expect_err("planted F1b_direct_win_f64 global rank flip unexpectedly passed");
    assert!(
        err.contains("expected zero F1 rank flips and tie changes"),
        "unexpected error: {err}"
    );
    let mut bad_f1b_drift = F1B_RANKING_INERT_ROWS;
    bad_f1b_drift[3].max_abs_delta = 1.0e-5;
    let err = check_f1_ranking_inert(&bad_f1b_drift)
        .expect_err("excessive F1b_direct_win_f64 drift unexpectedly passed");
    assert!(
        err.contains("F1 max_abs_delta"),
        "unexpected error: {err}"
    );

    // Control 17: Removing the -0.1016 endpoint (J_jasa_lp_sum_F1 NISQA_TEST_FOR) or
    // the -0.0102 endpoint (J_jasa_l2_p / J_jasa_l2_p_F1 NISQA_TEST_P501) must fail
    // check_joint_jasa_range with the specific endpoint-mismatch error.
    let err = check_joint_jasa_range(&JOINT_JASA_NEGATIVE_ROWS, &[])
        .expect_err("omitting F1 joint arms (-0.1016 endpoint) unexpectedly passed");
    assert!(
        err.contains("joint JASA minimum delta mismatch"),
        "unexpected error: {err}"
    );
    let mut missing_min_endpoint = JOINT_JASA_F1_NEGATIVE_ROWS;
    missing_min_endpoint[2].recorded_delta = -0.10150295822827282;
    let err = check_joint_jasa_range(&JOINT_JASA_NEGATIVE_ROWS, &missing_min_endpoint)
        .expect_err("raising J_jasa_lp_sum_F1 NISQA_TEST_FOR from -0.1016 to -0.1015 unexpectedly passed");
    assert!(
        err.contains("joint JASA minimum delta mismatch"),
        "unexpected error: {err}"
    );
    let mut missing_max_plain = JOINT_JASA_NEGATIVE_ROWS;
    let mut missing_max_f1 = JOINT_JASA_F1_NEGATIVE_ROWS;
    missing_max_plain[11].recorded_delta = -0.015;
    missing_max_f1[11].recorded_delta = -0.015;
    let err = check_joint_jasa_range(&missing_max_plain, &missing_max_f1)
        .expect_err("removing -0.0102 upper endpoint from joint JASA range unexpectedly passed");
    assert!(
        err.contains("joint JASA maximum delta mismatch"),
        "unexpected error: {err}"
    );

    // Control 18: Mutating the zero-crossing count in check_joint_jasa_range (expected 4
    // across the three plain joint arms and 4 across the three F1 joint arms) must fail
    // with the specific zero-crossing count error.
    let mut too_few_plain = JOINT_JASA_NEGATIVE_ROWS;
    too_few_plain[3].expectation = CiExpectation::StrictlyNegative;
    let err = check_joint_jasa_range(&too_few_plain, &JOINT_JASA_F1_NEGATIVE_ROWS)
        .expect_err("3 zero-crossing plain joint CIs (expected 4) unexpectedly passed");
    assert!(
        err.contains("expected exactly 4 zero-crossing plain joint JASA CIs"),
        "unexpected error: {err}"
    );
    let mut too_many_plain = JOINT_JASA_NEGATIVE_ROWS;
    too_many_plain[0].expectation = CiExpectation::NegativeCrossingZero;
    let err = check_joint_jasa_range(&too_many_plain, &JOINT_JASA_F1_NEGATIVE_ROWS)
        .expect_err("5 zero-crossing plain joint CIs (expected 4) unexpectedly passed");
    assert!(
        err.contains("expected exactly 4 zero-crossing plain joint JASA CIs"),
        "unexpected error: {err}"
    );
    let mut too_few_f1 = JOINT_JASA_F1_NEGATIVE_ROWS;
    too_few_f1[9].expectation = CiExpectation::StrictlyNegative;
    let err = check_joint_jasa_range(&JOINT_JASA_NEGATIVE_ROWS, &too_few_f1)
        .expect_err("3 zero-crossing F1 joint CIs (expected 4) unexpectedly passed");
    assert!(
        err.contains("expected exactly 4 zero-crossing F1 joint JASA CIs"),
        "unexpected error: {err}"
    );
    let mut too_many_f1 = JOINT_JASA_F1_NEGATIVE_ROWS;
    too_many_f1[4].expectation = CiExpectation::NegativeCrossingZero;
    let err = check_joint_jasa_range(&JOINT_JASA_NEGATIVE_ROWS, &too_many_f1)
        .expect_err("5 zero-crossing F1 joint CIs (expected 4) unexpectedly passed");
    assert!(
        err.contains("expected exactly 4 zero-crossing F1 joint JASA CIs"),
        "unexpected error: {err}"
    );

    // Control 19: Sign-flipping a joint JASA+F1 row must fail contrast verification.
    let mut bad_j_f1 = JOINT_JASA_F1_NEGATIVE_ROWS;
    bad_j_f1[2].arm_rho = bad_j_f1[2].base_rho + 0.05;
    bad_j_f1[2].recorded_delta = bad_j_f1[2].arm_rho - bad_j_f1[2].base_rho;
    let err = check_ablation_contrasts(&bad_j_f1)
        .expect_err("sign-flipped J_jasa_lp_sum_F1 row unexpectedly passed");
    assert!(
        err.contains("expected strictly negative delta and 95% CI"),
        "unexpected error: {err}"
    );
}
