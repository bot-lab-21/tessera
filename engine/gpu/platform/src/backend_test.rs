use crate::backend::{Backend, ByBackend};

#[test]
fn only_fills_one_backend() {
    for &backend in Backend::ALL {
        let text = ByBackend::only(backend, "text");
        for &other in Backend::ALL {
            assert_eq!(text[other] == "text", other == backend);
        }
    }
    assert_eq!(Backend::of("ring.axk"), &[Backend::Ax8860]);
}
