use super::{pad_cut, prefill_len, split_len};
use crate::EXACT_TAIL_SPLIT;
#[test]
fn pad_cut_launches() {
    let t = "2048 2048;2049 2048;2100 2048;2304 2048;2305 2305;2560 2560;2561 2560;2816 2560;2817 2817;3072 3072;3073 3072;3328 3072;3329 3329;3584 3584;3585 3584;3840 3584;3841 3841;4096 4096;5120 4096;5121 5121;6144 6144";
    for r in t.split(';') {
        let (n, w) = r.split_once(' ').unwrap();
        let (n, w) = (n.parse::<usize>().unwrap(), w.parse::<usize>().unwrap());
        assert_eq!(pad_cut(n), w, "n={n}");
    }
    let prompts = [2100, 2500, 3000, 3300, 3700, 4096, 4112, 5000, 8187];
    let table = "\
4096 0=2036 64;2436 64;2936 64;3236 64;3636 64;4032 64;4048 64;4096 840 64;4096 4027 64|\
4096 1=2036 64;2436 64;2936 64;3072 164 64;3584 52 64;4032 64;4048 64;4096 840 64;4096 4027 64|\
8192 1=2036 64;2436 64;2936 64;3072 164 64;3584 52 64;4032 64;4048 64;4096 840 64;8123 64";
    for row in table.split('|') {
        let (key, wants) = row.split_once('=').unwrap();
        let (chunk, on) = key.split_once(' ').unwrap();
        let (chunk, on) = (chunk.parse::<usize>().unwrap(), on == "1");
        for (&n, want) in prompts.iter().zip(wants.split(';')) {
            let want: Vec<usize> = want.split(' ').map(|x| x.parse().unwrap()).collect();
            let (mut pos, mut got) = (0, Vec::new());
            while pos < n {
                let len = split_len(n, pos, prefill_len(n, pos, chunk, true), EXACT_TAIL_SPLIT);
                let len = if on { pad_cut(len) } else { len };
                got.push(len);
                pos += len;
            }
            assert_eq!(got, want, "chunk={chunk} on={on} n={n}");
        }
    }
}

#[test]
fn zero_tail_split() {
    assert_eq!(split_len(8192, 0, 8192, 0), 8192);
    assert_eq!(split_len(132, 0, 132, 0), 132);
    let mut track = crate::SnapTrack::default();
    let _ = track.pick_or_force_with(8192, 8192, 0, false);
    let _ = track.pick_or_force_with(131, 132, 0, false);
}
