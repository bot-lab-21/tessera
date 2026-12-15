//! CPU lowering and ABI verification for `cuda_mxint8_soa`.

mod common;

use common::{Epi, cuda_gb10, lin_graph};
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DType;
use tessera_graph::DimName::Rows;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_rule_cases::testing::cuda::{step_entry, step_text};

#[test]
fn mxint8_soa_ling_gb10() {
    let gb10 = cuda_gb10("sm_121");
    let soa = named("mxint8_soa").unwrap();
    for bf16 in [false, true] {
        let f = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = Device::default()
            .on(gb10.clone())
            .pinned(Pins::default().pin("w", soa).activations(f).outputs(f));
        let dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let wide = [
            (1u64, 4096u64, 320u64),
            (3, 4096, 320),
            (1, 4096, 2048),
            (3, 4096, 2048),
            (4, 4096, 2048),
            (1, 2048, 4096),
        ];
        for (m, n, k) in wide {
            let g = lin_graph(16, n, k, dt, Epi::Plain);
            let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let s = &p.steps[0];
            assert_eq!(
                (p.steps.len(), s.kernel.name(), step_entry(s)),
                (
                    1,
                    "cuda_mxint8_soa",
                    format!("cuda_mxint8_soa_wide_m{m}").as_str()
                )
            );
            assert_eq!(s.kernel.needs().group_bytes, 0);
            assert_eq!(
                s.kernel.shape(),
                Some(Shape::grid(((n as usize).div_ceil(4), 1), 128))
            );
            let src = step_text(s);
            assert!(src.contains("W_I8 1"));
            assert!(src.contains("SOA_EVICT 1"));
        }
        for (m, n, k, epi) in [
            (2u64, 2048u64, 4096u64, Epi::Plain),
            (3, 2048, 4096, Epi::Plain),
            (4, 2048, 4096, Epi::Plain),
            (3, 2560, 4096, Epi::SiluMul),
        ] {
            let g = lin_graph(16, n, k, dt, epi);
            let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let s = &p.steps[0];
            assert_eq!(
                (p.steps.len(), s.kernel.name(), step_entry(s)),
                (
                    1,
                    "cuda_mxint8_soa_narrow",
                    format!("cuda_mxint8_soa_nar4_m{m}").as_str()
                )
            );
            assert_eq!(s.kernel.needs().group_bytes, m as usize * 16);
            assert_eq!(s.kernel.shape(), Some(Shape::grid((n as usize, 1), 128)));
            let src = step_text(s);
            assert!(src.contains("W_I8 1"));
            if bf16 && matches!(epi, Epi::SiluMul) {
                assert!(src.contains("SOA_ACT_BF16 1"));
            }
        }
    }
}
