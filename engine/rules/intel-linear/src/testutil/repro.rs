//! Host-C attention reproducers and runtime row-bound checks.

use std::path::Path;
use std::process::Command;

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    Attend, DType, Dim, Entry, EntryKind, Graph, Mask, Node, NodeId, Op, Output, Port, Role,
    TensorType,
};
use tessera_lower::{Arg, Device, Extent, Launch, Plan, Shape, Tree, Wants, lower_upto};

fn compile(dir: &Path, stem: &str, source: String, defines: &[&str]) -> std::path::PathBuf {
    let dir = dir.join(format!("tessera-attend-repro-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let c = dir.join(format!("{stem}.c"));
    let bin = dir.join(stem);
    std::fs::write(&c, source).unwrap();
    let mut logs = String::new();
    let mut built = false;
    for cc in ["clang", "cc", "gcc"] {
        let mut command = Command::new(cc);
        command
            .arg(&c)
            .args([
                "-O1",
                "-std=gnu11",
                "-Wno-unknown-attributes",
                "-Wno-unknown-pragmas",
            ])
            .args(defines)
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .arg("-lpthread");
        if let Ok(out) = command.output() {
            logs.push_str(&String::from_utf8_lossy(&out.stdout));
            logs.push_str(&String::from_utf8_lossy(&out.stderr));
            if out.status.success() {
                built = true;
                break;
            }
        }
    }
    assert!(built, "{stem}: host C compiler failed:\n{logs}");
    bin
}

fn run_checked(dir: &Path, stem: &str, source: String, defines: &[&str]) {
    let bin = compile(dir, stem, source, defines);
    let out = Command::new(&bin).output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    println!("{stem}: {text}");
    let _ = std::fs::remove_dir_all(bin.parent().unwrap());
    assert!(out.status.success(), "{stem} reproducer failed: {text}");
}

const REDUCE_EXTRA: &str = r##"
#include <sched.h>
static _Atomic int g_release_max;
static _Atomic int g_max_barrier;
static _Atomic int g_denom_done;
static void ia_before_max(uint sg) {
    if (sg != 0u) {
        while (!atomic_load(&g_release_max)) sched_yield();
    }
}
static void ia_max_barrier(void) {
    if (g_sg == 0u) atomic_store(&g_max_barrier, 1);
}
static void ia_denom_done(void) { atomic_store(&g_denom_done, 1); }
static float sub_group_reduce_max(float x) {
    float best = x;
    g_part[g_sg][g_lane] = x;
    bar_go(&g_sub[g_sg]);
    for (int at = 0; at < 16; at++) best = max(best, g_part[g_sg][at]);
    bar_go(&g_sub[g_sg]);
    return best;
}
"##;

const REDUCE_MAIN: &str = r##"
#define SPLITS 64u
#define WIDTH 64u
#define STRIDE (WIDTH + 2u)
static float part[SPLITS * STRIDE], out[WIDTH];
static void *reduce_lane(void *arg) {
    uint tid = *(const uint *)arg;
    g_tid = tid;
    g_sg = tid / 16u;
    g_lane = tid % 16u;
    intel_attn_reduce(part, out, 1u, 1u, SPLITS, WIDTH);
    return 0;
}
int main(void) {
    bar_open(&g_grp, 128);
    for (int at = 0; at < 8; at++) bar_open(&g_sub[at], 16);
    for (uint s = 0; s < SPLITS; s++) {
        part[s * STRIDE] = 0.0f;
        part[s * STRIDE + 1u] = 1.0f;
        for (uint d = 0; d < WIDTH; d++) part[s * STRIDE + 2u + d] = (float)s;
    }
    pthread_t th[128];
    uint ids[128];
    for (int at = 0; at < 128; at++) {
        ids[at] = (uint)at;
        pthread_create(&th[at], 0, reduce_lane, &ids[at]);
    }
    uint yields = 0;
    while (!atomic_load(&g_max_barrier) && !atomic_load(&g_denom_done)) {
        if (yields == 1000000u) {
            fprintf(stderr, "reduce_barrier: hook wait timed out\n");
            return 2;
        }
        sched_yield();
        yields++;
    }
    /* Give sg0 a bounded window to reach ia_denom_done if the barrier is absent. */
    for (uint w = 0; w < 50000u && !atomic_load(&g_denom_done); w++) {
        sched_yield();
    }
    atomic_store(&g_release_max, 1);
    for (int at = 0; at < 128; at++) pthread_join(th[at], 0);
    printf("reduce out[0]=%.9g want=31.5\n", out[0]);
    return !(fabs((double)out[0] - 31.5) <= 1e-4);
}
"##;

/// Forces the denom-before-max interleaving.
pub fn check_reduce_barrier(dir: &Path) {
    let full = include_str!("../attend.kernel");
    let vec_at = full
        .find("static inline float4 ia_load_kv4")
        .expect("ia_load_kv4 marker missing");
    let reduce_at = full
        .find("#if defined(IA_REDUCE)")
        .expect("IA_REDUCE marker missing");
    let kernel = format!("{}{}", &full[..vec_at], &full[reduce_at..]);
    let max_barrier = "    barrier(CLK_LOCAL_MEM_FENCE);\n    float denom = 0.0f;";
    let with_before_max = kernel.replace("best = sm_sg[0];", "ia_before_max(sg); best = sm_sg[0];");
    assert_ne!(with_before_max, kernel, "ia_before_max hook site missing");
    let with_denom_done = with_before_max.replace(
        "sm_sg[sg] = denom;",
        "sm_sg[sg] = denom; if (sg == 0u) ia_denom_done();",
    );
    assert_ne!(
        with_denom_done, with_before_max,
        "ia_denom_done hook site missing"
    );
    let kernel = with_denom_done.replace(
        max_barrier,
        "    ia_max_barrier();\n    barrier(CLK_LOCAL_MEM_FENCE);\n    float denom = 0.0f;",
    );
    assert_ne!(kernel, with_denom_done, "max_barrier hook site missing");
    let source = format!(
        "{}{}{}{}",
        super::DECODE_HEAD,
        REDUCE_EXTRA,
        kernel,
        REDUCE_MAIN
    );
    run_checked(dir, "reduce_barrier", source, &["-DIA_REDUCE=1"]);
}

fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn attend_graph(
    max_rows: u64,
    heads: u64,
    kv_heads: u64,
    width: u64,
    seqs: u64,
    context: u64,
) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::bounded(Context, context),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let q_ty = TensorType::new(vec![Rows.into(), Heads.into(), HeadDim.into()], DType::F32);
    let kv_ty = TensorType::new(
        vec![Rows.into(), KvHeads.into(), HeadDim.into()],
        DType::F32,
    );
    let kept_ty = TensorType::new(
        vec![Seqs.into(), Context.into(), KvHeads.into(), HeadDim.into()],
        DType::F32,
    );
    let ids_ty = TensorType::new([Rows], DType::U32);
    let specs = [
        (Role::Logits, q_ty.clone()),
        (Role::Logits, kv_ty.clone()),
        (Role::Logits, kv_ty.clone()),
        (Role::Slots, ids_ty.clone()),
        (Role::Positions, ids_ty),
    ];
    let mut ids = Vec::new();
    let mut ports = Vec::new();
    for (port, (role, ty)) in specs.into_iter().enumerate() {
        ids.push(push(
            &mut g,
            Op::Input {
                entry: 0,
                port: port as u32,
            },
            vec![],
            ty.clone(),
        ));
        ports.push(Port { role, ty });
    }
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ports,
        outputs: vec![],
    });
    g.kept.push(kept_ty.clone());
    g.kept.push(kept_ty.clone());
    let k = push(
        &mut g,
        Op::Append(0),
        vec![ids[1], ids[3], ids[4]],
        kept_ty.clone(),
    );
    let v = push(&mut g, Op::Append(1), vec![ids[2], ids[3], ids[4]], kept_ty);
    let att = Attend {
        mask: Mask::Causal,
        scale: 0.125,
        picked: false,
        ragged: true,
        sinks: false,
        rel_bias: false,
        tree: false,
        slot_bias: false,
    };
    let out = push(
        &mut g,
        Op::Attend(att),
        vec![ids[0], k, v, ids[3], ids[4]],
        q_ty,
    );
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: out,
    });
    g
}

fn attn_device(splits: u64) -> Device {
    let mut dev = Device::default()
        .on(super::b70_platform())
        .without("listed_fused");
    dev.knobs
        .parse(&format!("intel_attn:splits={splits},chip=0xe223"))
        .unwrap();
    dev.knobs
        .parse("intel_attn:prefill_min_rows=16,chip=0xe223")
        .unwrap();
    dev
}

fn dynamic_plan(splits: u64) -> Plan {
    let g = attend_graph(8, 2, 1, 64, 2, 512);
    lower_upto(
        &g,
        0,
        Wants::ALL,
        &[(Rows, 8), (Context, 512)],
        &[Rows],
        &attn_device(splits),
    )
    .unwrap()
}

fn bound_rows(launch: &Launch) -> Launch {
    launch
        .clone()
        .bound(&|name| (name == Rows).then_some(3))
        .unwrap()
}

/// Checks dynamic row extents reach both decode and reduce.
pub fn check_dynamic_rows() {
    for splits in [1, 2] {
        let plan = dynamic_plan(splits);
        let attend = plan
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("intel_attn_dec"))
            .unwrap();
        let launch = attend.launches()[0].clone();
        assert!(matches!(
            &launch.args[8],
            Arg::Size(Extent::Dim { name: Rows, .. })
        ));
        assert_eq!(bound_rows(&launch).args[8].u32(), Some(3));
        if splits > 1 {
            let reduce = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "intel_attn_reduce")
                .unwrap();
            let launch = reduce.launches()[0].clone();
            assert!(matches!(
                &launch.args[2],
                Arg::Size(Extent::Dim { name: Rows, .. })
            ));
            assert_eq!(launch.args[3].u32(), Some(2));
            let bound = bound_rows(&launch);
            assert_eq!(bound.args[2].u32(), Some(3));
            assert_eq!(bound.args[3].u32(), Some(2));
            assert!(matches!(launch.shape, Shape::Grid { across: 16, .. }));
        }
    }
}

/// Checks zero or out-of-range attention dimensions decline cleanly.
pub fn check_invalid_dims() {
    for (rows, heads, seqs, context, want) in [
        (8, 2, 2, 512, true),
        (0, 2, 2, 512, false),
        (8, 0, 2, 512, false),
        (8, 2, 0, 512, false),
        (8, 2, 2, 0, false),
        (u32::MAX as u64 + 1, 1, 1, 512, false),
    ] {
        let g = attend_graph(rows, heads, 1, 64, seqs, context);
        let dev = attn_device(1);
        let sizes = [(Rows, rows), (Context, context)];
        let mut tree = Tree::new(&g, 0, &sizes, &dev.stored_pins(&g, &sizes), dev.kept).unwrap();
        tree.chip.clone_from(&dev.platform.arch);
        let rule = dev
            .rules()
            .into_iter()
            .find(|r| r.name == "intel_attn")
            .unwrap();
        assert_eq!(
            rule.propose.at(&tree, tree.outputs[0].0).is_some(),
            want,
            "unexpected Intel attention result: rows={rows} heads={heads} seqs={seqs} context={context} expected={want}"
        );
    }
}
