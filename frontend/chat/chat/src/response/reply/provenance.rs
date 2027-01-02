//! Control-token provenance for one assistant reply.

use super::{ResponseStream, TokenSpan};
use crate::response::spec::BlockSpec;
use crate::response::{ResponseEvent, ResponseParser};

impl ResponseParser {
    /// Starts a stream whose thinking closer needs a control token.
    pub fn stream_control(
        &self,
        parse_tools: bool,
        in_thinking: bool,
        in_content: bool,
    ) -> ResponseStream<'_> {
        let mut stream = self.stream_with(parse_tools, in_thinking, in_content);
        stream.provenance = true;
        stream
    }
}

impl ResponseStream<'_> {
    /// Feeds one control token's text with its monotonic `token` id.
    pub fn push_control(&mut self, token: usize, piece: &str, out: &mut Vec<ResponseEvent>) {
        self.provenance = true;
        self.push_span(token, piece, true, out);
    }

    pub(super) fn push_span(
        &mut self,
        token: usize,
        piece: &str,
        control: bool,
        out: &mut Vec<ResponseEvent>,
    ) {
        if self.mode == super::Mode::Closed {
            return;
        }
        let start = self.buf.len();
        self.buf.push_str(piece);
        if token == self.last_token {
            if let Some(last) = self.spans.last_mut()
                && last.token == token
                && last.control == control
            {
                last.end = self.buf.len();
            } else {
                self.spans.push(TokenSpan {
                    token,
                    start,
                    end: self.buf.len(),
                    counted: self.last_counted,
                    control,
                });
            }
        } else {
            self.last_token = token;
            self.last_counted = false;
            self.spans.push(TokenSpan {
                token,
                start,
                end: self.buf.len(),
                counted: false,
                control,
            });
        }
        if !piece.is_empty() {
            self.drain(out, false);
        }
    }

    /// Finds the control-covered closer of a reasoning block.
    pub(super) fn close_hit(&self, spec: &BlockSpec, eof: bool) -> Option<(usize, usize)> {
        self.close_hit_from(spec, 0, eof)
    }

    /// `close_hit` from byte `from`, skipping uncovered matches.
    pub(super) fn close_hit_from(
        &self,
        spec: &BlockSpec,
        from: usize,
        eof: bool,
    ) -> Option<(usize, usize)> {
        if !self.provenance {
            return spec.close.find_from_for(&self.buf, from, eof);
        }
        let mut at = from;
        while let Some((hit, len)) = spec.close.find_from_for(&self.buf, at, eof) {
            if self.control_covers(hit, hit + len) {
                return Some((hit, len));
            }
            at = hit + len.max(1);
        }
        None
    }

    /// Whether control spans cover `start..end` of `buf`.
    fn control_covers(&self, start: usize, end: usize) -> bool {
        if start == end {
            return false;
        }
        let mut at = start;
        for span in &self.spans {
            if !span.control || span.end <= at {
                continue;
            }
            if span.start > at {
                return false;
            }
            at = span.end;
            if at >= end {
                return true;
            }
        }
        false
    }
}
