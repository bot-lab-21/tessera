use crate::cost::{CostCtx, PlanCfg, SIM_COST};
use crate::matmul::{JOB_OUTPUTS, Kind, QUANT_PARTS};
use npu_tinyc::compile::Source;

const PROGRAMS_START: usize = 0xbc00;
const SMALL_START: usize = 0x6f_8000;
const SMALL_POOL: usize = 0x70_0000 - SMALL_START;
const PB_STEP: usize = 1024;
const PB_MIN: usize = 0x65c00 - PROGRAMS_START;
const PB_MAX: usize = SMALL_START - PROGRAMS_START;

fn actual_main_ocm(kind: Kind, defs: &[String]) -> usize {
    let body = kind.source().replacen(
        "cores n_cores",
        "param pb = 368640\ncores n_cores\nprogram_bytes pb",
        1,
    );
    let words: Vec<String> = kind.scale_table().iter().map(i32::to_string).collect();
    let consts = format!("const scale_table = sdma.words({})\n", words.join(", "));
    let read = |n: &str| match n {
        "constants" => Ok(consts.clone()),
        n if n == QUANT_PARTS.0 => Ok(QUANT_PARTS.1.to_string()),
        _ => Err(n.into()),
    };
    let src = Source::with_files(&body, &read).expect("kernel parses");
    let fits = |pb: usize| {
        let pb_def = format!("pb={pb}");
        let mut refs: Vec<&str> = defs.iter().map(String::as_str).collect();
        refs.push(&pb_def);
        src.module(&refs).is_ok()
    };
    assert!(fits(PB_MIN), "default program_bytes must fit");
    let (mut lo, mut hi) = (PB_MIN / PB_STEP, PB_MAX / PB_STEP);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if fits(mid * PB_STEP) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    SMALL_START - (PROGRAMS_START + lo * PB_STEP).next_multiple_of(PB_STEP)
}

#[test]
fn ocm_budget_matches_compiler() {
    let cases = [
        (Kind::Bf16, false, false, 2048, 8, 1, 384, 6, 8, 4, 1),
        (Kind::Bf16, false, false, 2048, 8, 64, 384, 6, 4, 4, 1),
        (Kind::Bf16, false, false, 256, 8, 64, 256, 1, 4, 4, 1),
        (Kind::Bf16, true, true, 1024, 4, 64, 256, 4, 2, 4, 1),
        (Kind::Mxfp8p, false, false, 2048, 8, 1, 512, 4, 8, 6, 1),
        (Kind::Mxfp8p, false, false, 512, 8, 64, 512, 1, 4, 4, 1),
        (Kind::Mxfp8p, false, false, 2048, 8, 256, 512, 1, 4, 4, 1),
        (Kind::Mxfp8p, true, true, 1024, 4, 64, 512, 2, 4, 4, 1),
        (Kind::Mxfp4p, false, false, 2048, 8, 1, 1024, 2, 8, 6, 1),
        (Kind::Mxfp4p, false, false, 2048, 8, 256, 1024, 2, 4, 4, 1),
        (Kind::Nvfp4p, false, false, 2048, 8, 256, 1024, 2, 8, 4, 1),
        (Kind::Nvfp4p, true, true, 2048, 8, 64, 1024, 1, 8, 4, 1),
        (Kind::W4a8p, false, false, 2048, 8, 1, 1024, 2, 8, 6, 1),
        (Kind::W4a8p, false, false, 2048, 8, 256, 1024, 2, 4, 4, 1),
        (Kind::W4a8p, false, false, 2048, 8, 256, 1024, 2, 8, 4, 1),
        (Kind::W4a8p, true, true, 2048, 8, 64, 1024, 1, 4, 4, 1),
        (Kind::Mxfp8p, false, false, 2048, 8, 1, 512, 4, 8, 6, 4),
        (Kind::Nvfp4p, false, false, 2048, 8, 1, 512, 4, 8, 6, 4),
    ];
    for (kind, fi, fo, k, prods, rows, pass_in, joined, each, bufs, ks) in cases {
        let out = prods * JOB_OUTPUTS;
        let mut defs: Vec<String> = [
            ("n_cores", 1),
            ("batches", 1),
            ("batch", rows),
            ("inputs", k),
            ("outputs", out),
            ("stored_outputs", out),
            ("fp32_inputs", usize::from(fi)),
            ("fp32_results", usize::from(fo)),
            ("rows", rows),
            ("each", each),
            ("buffers", bufs),
            ("ahead", bufs - 1),
            ("joined", joined),
            ("out_ring", 4),
            (kind.pass_key(), pass_in),
        ]
        .iter()
        .map(|(n, v)| format!("{n}={v}"))
        .collect();
        if let Some(fmt) = kind.quant_format() {
            defs.push(format!("format={fmt}"));
            defs.push("raw_ring=6".into());
            defs.push(format!("k_splits={ks}"));
        }
        let ctx = CostCtx {
            sim: SIM_COST,
            kind,
            fp32_inputs: fi,
            fp32_results: fo,
            dual_x: true,
            cores: 1,
            batches: 1,
            out_products: prods,
            job_outputs: JOB_OUTPUTS,
            m: rows,
            k,
            products: prods,
            raw_ring: 6,
            seg_cycles: 512.0,
            load_cycles: 192.0,
        };
        let plan = PlanCfg::for_test(pass_in, rows, joined, each, bufs, ks);
        let (est, actual) = (ctx.ocm_used(plan), actual_main_ocm(kind, &defs));
        assert!(
            est <= actual + SMALL_POOL + PB_STEP,
            "{}: {est} > {actual}",
            kind.name()
        );
        assert!(
            actual <= est + 4 * PB_STEP,
            "{}: {actual} > {est}",
            kind.name()
        );
    }
}
