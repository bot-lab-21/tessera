use super::{Error, context_bucket, copy_pad_rows, row_bucket};
use std::ops::Range;
use tessera_codegen::Precision;
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM};
use tessera_lower::{Plan, Platform, Slot};
use tessera_run::{Base, Error as RunError, Run};

#[test]
fn bucket_floor_2048() {
    assert_eq!(context_bucket(1, 2048), 2048);
    assert_eq!(context_bucket(256, 2048), 2048);
    assert_eq!(context_bucket(2048, 2048), 2048);
    assert_eq!(context_bucket(1, 1024), 256);
    assert_eq!(context_bucket(300, 1024), 512);
}

#[test]
fn row_bucket_compact_nine() {
    assert_eq!(row_bucket(0), 1);
    for n in 1..=9 {
        assert_eq!(row_bucket(n), n);
    }
    assert_eq!(row_bucket(10), 12);
    assert_eq!(row_bucket(12), 12);
    assert_eq!(row_bucket(13), 16);
}

#[test]
fn row_bucket_verify_rows() {
    // 32 slots of MTP-2 verify plan 96 rows, not 128.
    assert_eq!(row_bucket(64), 64);
    assert_eq!(row_bucket(65), 96);
    assert_eq!(row_bucket(96), 96);
    assert_eq!(row_bucket(97), 128);
    assert_eq!(row_bucket(250), 256);
    assert_eq!(row_bucket(257), 512);
    assert_eq!(row_bucket(2049), 3072);
    assert_eq!(row_bucket(3073), 4096);
    assert_eq!(row_bucket(5391), 6144);
    assert_eq!(row_bucket(6145), 8192);
}

struct CopyRun {
    base: Base,
    src_base: u64,
    dst_base: u64,
    src: Vec<u8>,
    dst: Vec<u8>,
    ops: Vec<(usize, u64, usize)>,
}

impl Run for CopyRun {
    fn base(&self) -> &Base {
        &self.base
    }
    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }
    fn replan(&mut self, _: &Plan) -> Result<(), RunError> {
        Ok(())
    }
    fn submit(&mut self, _: Range<usize>) -> Result<(), RunError> {
        Ok(())
    }
    fn repeat(&mut self, _: usize, _: usize) -> Result<f64, RunError> {
        Ok(0.0)
    }
    fn address(&self, _: Slot) -> Option<u64> {
        Some(self.dst_base)
    }
    fn copy_from(&mut self, _: Slot, off: usize, src: u64, bytes: usize) -> Result<(), RunError> {
        self.ops.push((off, src, bytes));
        let data = if src >= self.dst_base && src < self.dst_base + self.dst.len() as u64 {
            let i = (src - self.dst_base) as usize;
            self.dst[i..i + bytes].to_vec()
        } else {
            let i = (src - self.src_base) as usize;
            self.src[i..i + bytes].to_vec()
        };
        self.dst[off..off + bytes].copy_from_slice(&data);
        Ok(())
    }
    fn device(&self) -> String {
        "mock".into()
    }
    fn platform(&self) -> Platform {
        Platform::host(Default::default())
    }
    fn precision(&self) -> Precision {
        Precision::EXACT
    }
}

#[test]
fn copy_pad_bf16() {
    let mk_slot = |form| Slot {
        buffer: 0,
        offset: 0,
        len: 48,
        form,
        dims: 2,
        shape: [6, 8, 0, 0],
    };
    for (form, elem) in [(BF16_FORM, 2usize), (F32_FORM, 4usize)] {
        let row_bytes = 8 * elem;
        let src: Vec<u8> = (0..2 * row_bytes)
            .map(|i| (i as u8).wrapping_add(1))
            .collect();
        let mut r = CopyRun {
            base: Base::default(),
            src_base: 0x5000,
            dst_base: 0x8000,
            src: src.clone(),
            dst: vec![0u8; 6 * row_bytes],
            ops: Vec::new(),
        };
        copy_pad_rows(&mut r, mk_slot(form), 0x5000, (1, 2, 6, 8)).unwrap();
        let tail = 0x8000 + (2 * row_bytes) as u64;
        assert_eq!(
            r.ops,
            vec![
                (row_bytes, 0x5000, 2 * row_bytes),
                (3 * row_bytes, tail, row_bytes),
                (4 * row_bytes, tail, 2 * row_bytes),
            ]
        );
        assert_eq!(&r.dst[..row_bytes], &vec![0u8; row_bytes]);
        assert_eq!(&r.dst[row_bytes..3 * row_bytes], &src[..]);
        for row in 3..6 {
            assert_eq!(
                &r.dst[row * row_bytes..(row + 1) * row_bytes],
                &src[row_bytes..2 * row_bytes]
            );
        }
    }
    let mut r = CopyRun {
        base: Base::default(),
        src_base: 0x5000,
        dst_base: 0x8000,
        src: vec![0u8; 64],
        dst: vec![0u8; 64],
        ops: Vec::new(),
    };
    assert!(matches!(
        copy_pad_rows(&mut r, mk_slot(F16_FORM), 0x5000, (0, 1, 2, 8)),
        Err(Error::Run(RunError::InputShape(0)))
    ));
}
