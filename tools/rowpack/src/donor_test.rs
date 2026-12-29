use crate::donor::any_live;
use tessera_checkpoint::File;
use tessera_checkpoint::testing::{Tensor, write_meta};

/// Only a file with a non-zero byte is live.
#[test]
fn zero_scan() {
    let dir = tessera_testkit::Scratch::new("rowpack-scan");
    let path = dir.join("shared.safetensors");
    for (byte, live) in [(0, false), (1, true)] {
        let tensors: Vec<Tensor> = vec![
            ("a", "U8", vec![4], vec![0; 4]),
            ("b", "U8", vec![4], vec![0, 0, byte, 0]),
        ];
        write_meta(&path, &[], &tensors);
        assert_eq!(any_live(&File::open(&path).unwrap()).unwrap(), live);
    }
}
