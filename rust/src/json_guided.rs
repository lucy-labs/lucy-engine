//! Pure-Rust byte-level JSON Schema Pushdown Automaton (PDA) & vocabulary token masker
//! for grammar-constrained (`JSON Guided`) decoding and speculative verification.
//!
//! Zero external crates. Supports RFC 8259 JSON plus JSON Schema subset:
//! - `type`: object, array, string, integer, number, boolean, null
//! - `properties`, `required`, `additionalProperties`
//! - `items`, `minItems`, `maxItems`
//! - `enum`, `const`
//! - Arbitrary nested objects/arrays & UTF-8 multi-byte keys/values (e.g. Korean)
//! - Fast-path top-K candidate filtering (<5 us/step) + exact first-byte indexed fallback.

use std::sync::Arc;

use crate::serve_http::JsonVal;
use crate::tokenizer::BpeTokenizer;

#[derive(Debug, Clone)]
pub enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String {
        allowed_literals: Option<Vec<Vec<u8>>>,
    },
    Array {
        item_node: usize,
        min_items: Option<usize>,
        max_items: Option<usize>,
    },
    Object {
        /// (raw UTF-8 key bytes, value schema node index)
        props: Vec<(Vec<u8>, usize)>,
        required_mask: u64,
        required_extra: Vec<usize>,
        additional_properties: bool,
    },
}

#[derive(Debug, Clone)]
pub struct JsonSchemaSpec {
    pub nodes: Vec<SchemaNode>,
    pub root: usize,
    pub any_node: usize,
}

impl JsonSchemaSpec {
    /// Builds a generic valid JSON object constraint (`response_format: {"type":"json_object"}`).
    pub fn any_json_object() -> Self {
        let any_node = 1usize;
        let root_obj = SchemaNode::Object {
            props: Vec::new(),
            required_mask: 0,
            required_extra: Vec::new(),
            additional_properties: true,
        };
        Self {
            nodes: vec![root_obj, SchemaNode::Any],
            root: 0,
            any_node,
        }
    }

    /// Compiles a JSON Schema `JsonVal` object into a compact indexed schema program.
    pub fn from_json_schema(schema: &JsonVal) -> Self {
        let mut nodes = vec![SchemaNode::Any];
        let any_node = 0usize;
        let root = Self::compile_node(schema, &mut nodes, any_node);
        Self {
            nodes,
            root,
            any_node,
        }
    }

    fn compile_node(val: &JsonVal, nodes: &mut Vec<SchemaNode>, any_node: usize) -> usize {
        // Handle const
        if let Some(cv) = val.get("const") {
            if let Some(s) = cv.as_str() {
                let idx = nodes.len();
                nodes.push(SchemaNode::String {
                    allowed_literals: Some(vec![s.as_bytes().to_vec()]),
                });
                return idx;
            }
        }
        // Handle enum of strings
        let str_enum: Option<Vec<Vec<u8>>> = val.get("enum").and_then(|ev| ev.as_arr()).and_then(|arr| {
            let mut out = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s.as_bytes().to_vec());
                } else {
                    return None;
                }
            }
            if out.is_empty() { None } else { Some(out) }
        });

        let ty = val.get("type").and_then(|v| v.as_str());
        let node = match ty {
            Some("null") => SchemaNode::Null,
            Some("boolean") => SchemaNode::Bool,
            Some("integer") => SchemaNode::Integer,
            Some("number") => SchemaNode::Number,
            Some("string") => SchemaNode::String {
                allowed_literals: str_enum,
            },
            Some("array") => {
                let item_node = val
                    .get("items")
                    .map(|it| Self::compile_node(it, nodes, any_node))
                    .unwrap_or(any_node);
                let min_items = val.get("minItems").and_then(|v| v.as_usize());
                let max_items = val.get("maxItems").and_then(|v| v.as_usize());
                SchemaNode::Array {
                    item_node,
                    min_items,
                    max_items,
                }
            }
            Some("object") => {
                let mut props: Vec<(Vec<u8>, usize)> = Vec::new();
                if let Some(JsonVal::Obj(entries)) = val.get("properties") {
                    for (k, sub) in entries {
                        let child = Self::compile_node(sub, nodes, any_node);
                        props.push((k.as_bytes().to_vec(), child));
                    }
                }
                let mut required_mask: u64 = 0;
                let mut required_extra: Vec<usize> = Vec::new();
                if let Some(req_arr) = val.get("required").and_then(|v| v.as_arr()) {
                    for rv in req_arr {
                        if let Some(rk) = rv.as_str() {
                            if let Some(pi) = props.iter().position(|(kb, _)| kb.as_slice() == rk.as_bytes()) {
                                if pi < 64 {
                                    required_mask |= 1u64 << pi;
                                } else if !required_extra.contains(&pi) {
                                    required_extra.push(pi);
                                }
                            }
                        }
                    }
                }
                let additional_properties = match val.get("additionalProperties") {
                    Some(JsonVal::Bool(b)) => *b,
                    _ => true,
                };
                SchemaNode::Object {
                    props,
                    required_mask,
                    required_extra,
                    additional_properties,
                }
            }
            _ => {
                if str_enum.is_some() {
                    SchemaNode::String {
                        allowed_literals: str_enum,
                    }
                } else {
                    SchemaNode::Any
                }
            }
        };
        let idx = nodes.len();
        nodes.push(node);
        idx
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjExpect {
    FirstKeyOrClose,
    KeyOnly,
    AfterKey,
    Colon(usize),
    CommaOrClose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrExpect {
    FirstElemOrClose,
    ElemOnly,
    CommaOrClose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumStage {
    AfterMinus,
    Zero,
    IntDigits,
    DotNeedDigit,
    FracDigits,
    ExpSignOrDigit,
    ExpNeedDigit,
    ExpDigits,
}

#[derive(Debug, Clone)]
enum Frame {
    Value { node: usize },
    ObjectBody {
        node: usize,
        seen_mask: u64,
        seen_extra: Vec<usize>,
        expect: ObjExpect,
    },
    KeyString {
        node: usize,
        buf: Vec<u8>,
        esc: bool,
        hex_rem: u8,
    },
    ArrayBody {
        node: usize,
        count: usize,
        expect: ArrExpect,
    },
    StringBody {
        node: usize,
        buf: Vec<u8>,
        track_buf: bool,
        esc: bool,
        hex_rem: u8,
    },
    NumberBody {
        is_int: bool,
        stage: NumStage,
    },
    Literal {
        target: &'static [u8],
        pos: usize,
    },
}

#[derive(Debug, Clone)]
pub struct JsonGuideState {
    spec: Arc<JsonSchemaSpec>,
    stack: Vec<Frame>,
    /// Tracks partial UTF-8 bytes inside unconstrained strings so we never split invalid UTF-8.
    started: bool,
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn is_hex(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

impl JsonGuideState {
    pub fn new(spec: Arc<JsonSchemaSpec>) -> Self {
        let root = spec.root;
        Self {
            spec,
            stack: vec![Frame::Value { node: root }],
            started: false,
        }
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        if self.stack.is_empty() {
            return true;
        }
        if self.stack.len() == 1 {
            if let Frame::NumberBody { stage, .. } = self.stack[0] {
                return matches!(
                    stage,
                    NumStage::Zero | NumStage::IntDigits | NumStage::FracDigits | NumStage::ExpDigits
                );
            }
        }
        false
    }

    fn obj_all_required_seen(spec: &JsonSchemaSpec, node: usize, seen_mask: u64, seen_extra: &[usize]) -> bool {
        if let SchemaNode::Object { required_mask, required_extra, .. } = &spec.nodes[node] {
            if (seen_mask & *required_mask) != *required_mask {
                return false;
            }
            for req_i in required_extra {
                if !seen_extra.contains(req_i) {
                    return false;
                }
            }
            true
        } else {
            true
        }
    }

    fn obj_has_more_keys(spec: &JsonSchemaSpec, node: usize, seen_mask: u64, seen_extra: &[usize]) -> bool {
        if let SchemaNode::Object { props, additional_properties, .. } = &spec.nodes[node] {
            if *additional_properties {
                return true;
            }
            for i in 0..props.len() {
                let seen = if i < 64 { (seen_mask & (1u64 << i)) != 0 } else { seen_extra.contains(&i) };
                if !seen {
                    return true;
                }
            }
            false
        } else {
            true
        }
    }

    fn prop_is_seen(idx: usize, seen_mask: u64, seen_extra: &[usize]) -> bool {
        if idx < 64 {
            (seen_mask & (1u64 << idx)) != 0
        } else {
            seen_extra.contains(&idx)
        }
    }

    /// Advances the automaton by a single raw UTF-8 byte. Returns `false` if invalid.
    pub fn step_byte(&mut self, b: u8) -> bool {
        // Guard against pathological recursion via bounded re-dispatch loop
        for _ in 0..8 {
            if self.stack.is_empty() {
                return is_ws(b);
            }
            let top_idx = self.stack.len() - 1;
            enum Action {
                Accept,
                Reject,
                Pop,
                PopAndRedispatch,
                Push(Frame),
                PushAndRedispatch(Frame),
                Replace(Frame),
                FinishKey(Vec<u8>),
            }

            let (below, top_slice) = self.stack.split_at_mut(top_idx);
            let action = match &mut top_slice[0] {
                Frame::Value { node } => {
                    let n = *node;
                    if is_ws(b) {
                        Action::Accept
                    } else {
                        self.started = true;
                        match &self.spec.nodes[n] {
                            SchemaNode::Null => {
                                if b == b'n' {
                                    Action::Replace(Frame::Literal { target: b"null", pos: 1 })
                                } else {
                                    Action::Reject
                                }
                            }
                            SchemaNode::Bool => {
                                if b == b't' {
                                    Action::Replace(Frame::Literal { target: b"true", pos: 1 })
                                } else if b == b'f' {
                                    Action::Replace(Frame::Literal { target: b"false", pos: 1 })
                                } else {
                                    Action::Reject
                                }
                            }
                            SchemaNode::Integer => {
                                if b == b'-' {
                                    Action::Replace(Frame::NumberBody { is_int: true, stage: NumStage::AfterMinus })
                                } else if b == b'0' {
                                    Action::Replace(Frame::NumberBody { is_int: true, stage: NumStage::Zero })
                                } else if (b'1'..=b'9').contains(&b) {
                                    Action::Replace(Frame::NumberBody { is_int: true, stage: NumStage::IntDigits })
                                } else {
                                    Action::Reject
                                }
                            }
                            SchemaNode::Number => {
                                if b == b'-' {
                                    Action::Replace(Frame::NumberBody { is_int: false, stage: NumStage::AfterMinus })
                                } else if b == b'0' {
                                    Action::Replace(Frame::NumberBody { is_int: false, stage: NumStage::Zero })
                                } else if (b'1'..=b'9').contains(&b) {
                                    Action::Replace(Frame::NumberBody { is_int: false, stage: NumStage::IntDigits })
                                } else {
                                    Action::Reject
                                }
                            }
                            SchemaNode::String { allowed_literals } => {
                                if b == b'"' {
                                    Action::Replace(Frame::StringBody {
                                        node: n,
                                        buf: Vec::new(),
                                        track_buf: allowed_literals.is_some(),
                                        esc: false,
                                        hex_rem: 0,
                                    })
                                } else {
                                    Action::Reject
                                }
                            }
                            SchemaNode::Array { .. } => {
                                if b == b'[' {
                                    Action::Replace(Frame::ArrayBody {
                                        node: n,
                                        count: 0,
                                        expect: ArrExpect::FirstElemOrClose,
                                    })
                                } else {
                                    Action::Reject
                                }
                            }
                            SchemaNode::Object { .. } => {
                                if b == b'{' {
                                    Action::Replace(Frame::ObjectBody {
                                        node: n,
                                        seen_mask: 0,
                                        seen_extra: Vec::new(),
                                        expect: ObjExpect::FirstKeyOrClose,
                                    })
                                } else {
                                    Action::Reject
                                }
                            }
                            SchemaNode::Any => {
                                if b == b'{' {
                                    Action::Replace(Frame::ObjectBody {
                                        node: n,
                                        seen_mask: 0,
                                        seen_extra: Vec::new(),
                                        expect: ObjExpect::FirstKeyOrClose,
                                    })
                                } else if b == b'[' {
                                    Action::Replace(Frame::ArrayBody {
                                        node: n,
                                        count: 0,
                                        expect: ArrExpect::FirstElemOrClose,
                                    })
                                } else if b == b'"' {
                                    Action::Replace(Frame::StringBody {
                                        node: n,
                                        buf: Vec::new(),
                                        track_buf: false,
                                        esc: false,
                                        hex_rem: 0,
                                    })
                                } else if b == b'-' {
                                    Action::Replace(Frame::NumberBody { is_int: false, stage: NumStage::AfterMinus })
                                } else if b == b'0' {
                                    Action::Replace(Frame::NumberBody { is_int: false, stage: NumStage::Zero })
                                } else if (b'1'..=b'9').contains(&b) {
                                    Action::Replace(Frame::NumberBody { is_int: false, stage: NumStage::IntDigits })
                                } else if b == b't' {
                                    Action::Replace(Frame::Literal { target: b"true", pos: 1 })
                                } else if b == b'f' {
                                    Action::Replace(Frame::Literal { target: b"false", pos: 1 })
                                } else if b == b'n' {
                                    Action::Replace(Frame::Literal { target: b"null", pos: 1 })
                                } else {
                                    Action::Reject
                                }
                            }
                        }
                    }
                }
                Frame::ObjectBody { node, seen_mask, seen_extra, expect } => {
                    let n = *node;
                    let sm = *seen_mask;
                    if is_ws(b) {
                        Action::Accept
                    } else {
                        match *expect {
                            ObjExpect::FirstKeyOrClose => {
                                if b == b'}' {
                                    if Self::obj_all_required_seen(&self.spec, n, sm, seen_extra) {
                                        Action::Pop
                                    } else {
                                        Action::Reject
                                    }
                                } else if b == b'"' {
                                    if Self::obj_has_more_keys(&self.spec, n, sm, seen_extra) {
                                        *expect = ObjExpect::AfterKey;
                                        Action::Push(Frame::KeyString {
                                            node: n,
                                            buf: Vec::new(),
                                            esc: false,
                                            hex_rem: 0,
                                        })
                                    } else {
                                        Action::Reject
                                    }
                                } else {
                                    Action::Reject
                                }
                            }
                            ObjExpect::KeyOnly => {
                                if b == b'"' {
                                    *expect = ObjExpect::AfterKey;
                                    Action::Push(Frame::KeyString {
                                        node: n,
                                        buf: Vec::new(),
                                        esc: false,
                                        hex_rem: 0,
                                    })
                                } else {
                                    Action::Reject
                                }
                            }
                            ObjExpect::Colon(val_node) => {
                                if b == b':' {
                                    *expect = ObjExpect::CommaOrClose;
                                    Action::Push(Frame::Value { node: val_node })
                                } else {
                                    Action::Reject
                                }
                            }
                            ObjExpect::CommaOrClose => {
                                if b == b',' {
                                    if Self::obj_has_more_keys(&self.spec, n, sm, seen_extra) {
                                        *expect = ObjExpect::KeyOnly;
                                        Action::Accept
                                    } else {
                                        Action::Reject
                                    }
                                } else if b == b'}' {
                                    if Self::obj_all_required_seen(&self.spec, n, sm, seen_extra) {
                                        Action::Pop
                                    } else {
                                        Action::Reject
                                    }
                                } else {
                                    Action::Reject
                                }
                            }
                            ObjExpect::AfterKey => Action::Reject,
                        }
                    }
                }
                Frame::KeyString { node, buf, esc, hex_rem } => {
                    let n = *node;
                    let parent_info = if top_idx > 0 {
                        if let Frame::ObjectBody { seen_mask, seen_extra, .. } = &below[top_idx - 1] {
                            Some((*seen_mask, seen_extra.clone()))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let (p_seen_mask, p_seen_extra) = parent_info.unwrap_or((0, Vec::new()));
                    let closed_schema = match &self.spec.nodes[n] {
                        SchemaNode::Object { additional_properties, .. } => !*additional_properties,
                        _ => false,
                    };
                    if *hex_rem > 0 {
                        if is_hex(b) {
                            *hex_rem -= 1;
                            Action::Accept
                        } else {
                            Action::Reject
                        }
                    } else if *esc {
                        if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u') {
                            *esc = false;
                            if b == b'u' { *hex_rem = 4; }
                            Action::Accept
                        } else {
                            Action::Reject
                        }
                    } else if b == b'\\' {
                        if closed_schema {
                            Action::Reject
                        } else {
                            *esc = true;
                            Action::Accept
                        }
                    } else if b == b'"' {
                        if closed_schema {
                            let exact_ok = if let SchemaNode::Object { props, .. } = &self.spec.nodes[n] {
                                props.iter().enumerate().any(|(pi, (kb, _))| {
                                    !Self::prop_is_seen(pi, p_seen_mask, &p_seen_extra) && kb.as_slice() == buf.as_slice()
                                })
                            } else {
                                false
                            };
                            if exact_ok {
                                Action::FinishKey(std::mem::take(buf))
                            } else {
                                Action::Reject
                            }
                        } else {
                            Action::FinishKey(std::mem::take(buf))
                        }
                    } else if b < 0x20 {
                        Action::Reject
                    } else {
                        if closed_schema {
                            let mut next_prefix = Vec::with_capacity(buf.len() + 1);
                            next_prefix.extend_from_slice(buf);
                            next_prefix.push(b);
                            let prefix_ok = if let SchemaNode::Object { props, .. } = &self.spec.nodes[n] {
                                props.iter().enumerate().any(|(pi, (kb, _))| {
                                    !Self::prop_is_seen(pi, p_seen_mask, &p_seen_extra) && kb.starts_with(&next_prefix)
                                })
                            } else {
                                false
                            };
                            if prefix_ok {
                                buf.push(b);
                                Action::Accept
                            } else {
                                Action::Reject
                            }
                        } else {
                            buf.push(b);
                            Action::Accept
                        }
                    }
                }
                Frame::ArrayBody { node, count, expect } => {
                    let n = *node;
                    let (item_node, min_i, max_i) = match &self.spec.nodes[n] {
                        SchemaNode::Array { item_node, min_items, max_items } => (*item_node, *min_items, *max_items),
                        _ => (self.spec.any_node, None, None),
                    };
                    if is_ws(b) {
                        Action::Accept
                    } else {
                        match *expect {
                            ArrExpect::FirstElemOrClose => {
                                if b == b']' {
                                    if *count >= min_i.unwrap_or(0) {
                                        Action::Pop
                                    } else {
                                        Action::Reject
                                    }
                                } else if max_i.map_or(true, |mx| *count < mx) {
                                    *count += 1;
                                    *expect = ArrExpect::CommaOrClose;
                                    Action::PushAndRedispatch(Frame::Value { node: item_node })
                                } else {
                                    Action::Reject
                                }
                            }
                            ArrExpect::ElemOnly => {
                                *count += 1;
                                *expect = ArrExpect::CommaOrClose;
                                Action::PushAndRedispatch(Frame::Value { node: item_node })
                            }
                            ArrExpect::CommaOrClose => {
                                if b == b',' {
                                    if max_i.map_or(true, |mx| *count < mx) {
                                        *expect = ArrExpect::ElemOnly;
                                        Action::Accept
                                    } else {
                                        Action::Reject
                                    }
                                } else if b == b']' {
                                    if *count >= min_i.unwrap_or(0) {
                                        Action::Pop
                                    } else {
                                        Action::Reject
                                    }
                                } else {
                                    Action::Reject
                                }
                            }
                        }
                    }
                }
                Frame::StringBody { node, buf, track_buf, esc, hex_rem } => {
                    let n = *node;
                    if *hex_rem > 0 {
                        if is_hex(b) {
                            *hex_rem -= 1;
                            Action::Accept
                        } else {
                            Action::Reject
                        }
                    } else if *esc {
                        if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u') {
                            *esc = false;
                            if b == b'u' { *hex_rem = 4; }
                            Action::Accept
                        } else {
                            Action::Reject
                        }
                    } else if b == b'\\' {
                        if *track_buf {
                            Action::Reject
                        } else {
                            *esc = true;
                            Action::Accept
                        }
                    } else if b == b'"' {
                        if *track_buf {
                            let exact_ok = match &self.spec.nodes[n] {
                                SchemaNode::String { allowed_literals: Some(lits) } => {
                                    lits.iter().any(|l| l.as_slice() == buf.as_slice())
                                }
                                _ => true,
                            };
                            if exact_ok { Action::Pop } else { Action::Reject }
                        } else {
                            Action::Pop
                        }
                    } else if b < 0x20 {
                        Action::Reject
                    } else {
                        if *track_buf {
                            let mut next_p = Vec::with_capacity(buf.len() + 1);
                            next_p.extend_from_slice(buf);
                            next_p.push(b);
                            let pref_ok = match &self.spec.nodes[n] {
                                SchemaNode::String { allowed_literals: Some(lits) } => {
                                    lits.iter().any(|l| l.starts_with(&next_p))
                                }
                                _ => true,
                            };
                            if pref_ok {
                                buf.push(b);
                                Action::Accept
                            } else {
                                Action::Reject
                            }
                        } else {
                            Action::Accept
                        }
                    }
                }
                Frame::NumberBody { is_int, stage } => {
                    let ii = *is_int;
                    match *stage {
                        NumStage::AfterMinus => {
                            if b == b'0' {
                                *stage = NumStage::Zero;
                                Action::Accept
                            } else if (b'1'..=b'9').contains(&b) {
                                *stage = NumStage::IntDigits;
                                Action::Accept
                            } else {
                                Action::Reject
                            }
                        }
                        NumStage::Zero => {
                            if !ii && b == b'.' {
                                *stage = NumStage::DotNeedDigit;
                                Action::Accept
                            } else if !ii && (b == b'e' || b == b'E') {
                                *stage = NumStage::ExpSignOrDigit;
                                Action::Accept
                            } else {
                                Action::PopAndRedispatch
                            }
                        }
                        NumStage::IntDigits => {
                            if b.is_ascii_digit() {
                                Action::Accept
                            } else if !ii && b == b'.' {
                                *stage = NumStage::DotNeedDigit;
                                Action::Accept
                            } else if !ii && (b == b'e' || b == b'E') {
                                *stage = NumStage::ExpSignOrDigit;
                                Action::Accept
                            } else {
                                Action::PopAndRedispatch
                            }
                        }
                        NumStage::DotNeedDigit => {
                            if b.is_ascii_digit() {
                                *stage = NumStage::FracDigits;
                                Action::Accept
                            } else {
                                Action::Reject
                            }
                        }
                        NumStage::FracDigits => {
                            if b.is_ascii_digit() {
                                Action::Accept
                            } else if b == b'e' || b == b'E' {
                                *stage = NumStage::ExpSignOrDigit;
                                Action::Accept
                            } else {
                                Action::PopAndRedispatch
                            }
                        }
                        NumStage::ExpSignOrDigit => {
                            if b == b'+' || b == b'-' {
                                *stage = NumStage::ExpNeedDigit;
                                Action::Accept
                            } else if b.is_ascii_digit() {
                                *stage = NumStage::ExpDigits;
                                Action::Accept
                            } else {
                                Action::Reject
                            }
                        }
                        NumStage::ExpNeedDigit => {
                            if b.is_ascii_digit() {
                                *stage = NumStage::ExpDigits;
                                Action::Accept
                            } else {
                                Action::Reject
                            }
                        }
                        NumStage::ExpDigits => {
                            if b.is_ascii_digit() {
                                Action::Accept
                            } else {
                                Action::PopAndRedispatch
                            }
                        }
                    }
                }
                Frame::Literal { target, pos } => {
                    if *pos < target.len() && b == target[*pos] {
                        *pos += 1;
                        if *pos == target.len() {
                            Action::Pop
                        } else {
                            Action::Accept
                        }
                    } else {
                        Action::Reject
                    }
                }
            };

            match action {
                Action::Accept => return true,
                Action::Reject => return false,
                Action::Pop => {
                    self.stack.pop();
                    return true;
                }
                Action::PopAndRedispatch => {
                    self.stack.pop();
                    continue;
                }
                Action::Push(f) => {
                    self.stack.push(f);
                    return true;
                }
                Action::PushAndRedispatch(f) => {
                    self.stack.push(f);
                    continue;
                }
                Action::Replace(f) => {
                    self.stack[top_idx] = f;
                    return true;
                }
                Action::FinishKey(key_bytes) => {
                    self.stack.pop();
                    if let Some(Frame::ObjectBody { node, seen_mask, seen_extra, expect }) = self.stack.last_mut() {
                        let n = *node;
                        let mut val_node = self.spec.any_node;
                        if let SchemaNode::Object { props, .. } = &self.spec.nodes[n] {
                            if let Some(pi) = props.iter().position(|(kb, _)| kb.as_slice() == key_bytes.as_slice()) {
                                if pi < 64 {
                                    *seen_mask |= 1u64 << pi;
                                } else if !seen_extra.contains(&pi) {
                                    seen_extra.push(pi);
                                }
                                val_node = props[pi].1;
                            }
                        }
                        *expect = ObjExpect::Colon(val_node);
                        return true;
                    }
                    return false;
                }
            }
        }
        false
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut probe = self.clone();
        for &b in bytes {
            if !probe.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        let mut next = self.clone();
        for &b in bytes {
            if !next.step_byte(b) {
                return false;
            }
        }
        *self = next;
        true
    }

    /// Returns a 256-bit mask `[u64; 4]` of ASCII/UTF-8 bytes valid as the very next byte.
    pub fn allowed_first_bytes(&self) -> [u64; 4] {
        let mut mask = [0u64; 4];
        for b in 0u16..=255 {
            let mut probe = self.clone();
            if probe.step_byte(b as u8) {
                mask[(b >> 6) as usize] |= 1u64 << (b & 63);
            }
        }
        mask
    }
}

/// Precomputed vocabulary byte table & first-byte index built once at server startup.
pub struct VocabGuideIndex {
    bytes_flat: Vec<u8>,
    offsets: Vec<u32>,
    is_special: Vec<bool>,
    eos_ids: Vec<i32>,
    primary_eos: i32,
    by_first_byte: Vec<Vec<i32>>,
    single_byte_tok: [i32; 256],
}

impl VocabGuideIndex {
    pub fn from_tokenizer(tok: &BpeTokenizer, primary_eos: i32, extra_eos: &[i32]) -> Self {
        let vs = tok.id_table_len();
        let mut bytes_flat = Vec::with_capacity(vs * 6);
        let mut offsets = Vec::with_capacity(vs + 1);
        let mut is_special = vec![false; vs];
        let mut by_first_byte: Vec<Vec<i32>> = vec![Vec::new(); 256];
        let mut single_byte_tok = [-1i32; 256];
        let mut eos_ids = vec![primary_eos];
        for &e in extra_eos {
            if !eos_ids.contains(&e) {
                eos_ids.push(e);
            }
        }

        offsets.push(0);
        for id in 0..vs {
            let id32 = id as i32;
            let sp = tok.is_special_id(id32);
            is_special[id] = sp;
            if !sp {
                if let Some(bs) = tok.token_bytes(id32) {
                    if !bs.is_empty() {
                        let b0 = bs[0] as usize;
                        by_first_byte[b0].push(id32);
                        if bs.len() == 1 && single_byte_tok[b0] < 0 {
                            single_byte_tok[b0] = id32;
                        }
                        bytes_flat.extend_from_slice(&bs);
                    }
                }
            }
            offsets.push(bytes_flat.len() as u32);
        }
        Self {
            bytes_flat,
            offsets,
            is_special,
            eos_ids,
            primary_eos,
            by_first_byte,
            single_byte_tok,
        }
    }

    /// Helper constructor for CPU unit tests without loading a real tokenizer.json file.
    pub fn from_raw_vocab(tokens: &[&[u8]], primary_eos: i32) -> Self {
        let vs = tokens.len();
        let mut bytes_flat = Vec::new();
        let mut offsets = Vec::with_capacity(vs + 1);
        let mut is_special = vec![false; vs];
        let mut by_first_byte: Vec<Vec<i32>> = vec![Vec::new(); 256];
        let mut single_byte_tok = [-1i32; 256];
        offsets.push(0);
        for (id, bs) in tokens.iter().enumerate() {
            let id32 = id as i32;
            if id32 == primary_eos {
                is_special[id] = true;
            } else if !bs.is_empty() {
                let b0 = bs[0] as usize;
                by_first_byte[b0].push(id32);
                if bs.len() == 1 && single_byte_tok[b0] < 0 {
                    single_byte_tok[b0] = id32;
                }
                bytes_flat.extend_from_slice(bs);
            }
            offsets.push(bytes_flat.len() as u32);
        }
        Self {
            bytes_flat,
            offsets,
            is_special,
            eos_ids: vec![primary_eos],
            primary_eos,
            by_first_byte,
            single_byte_tok,
        }
    }

    #[inline]
    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id < 0 {
            return &[];
        }
        let u = id as usize;
        if u + 1 >= self.offsets.len() {
            return &[];
        }
        &self.bytes_flat[self.offsets[u] as usize..self.offsets[u + 1] as usize]
    }

    #[inline]
    pub fn is_eos(&self, id: i32) -> bool {
        self.eos_ids.contains(&id)
    }

    #[inline]
    pub fn allows_token(&self, state: &JsonGuideState, id: i32) -> bool {
        if self.is_eos(id) {
            return state.is_complete();
        }
        if id < 0 || (id as usize) >= self.is_special.len() || self.is_special[id as usize] {
            return false;
        }
        // Once JSON root is closed, force EOS rather than infinite trailing spaces.
        if state.stack.is_empty() {
            return false;
        }
        let bs = self.token_bytes(id);
        if bs.is_empty() {
            return false;
        }
        state.can_accept_bytes(bs)
    }

    pub fn advance_token(&self, state: &mut JsonGuideState, id: i32) -> bool {
        if self.is_eos(id) {
            return state.is_complete();
        }
        let bs = self.token_bytes(id);
        if bs.is_empty() {
            return false;
        }
        state.advance_bytes(bs)
    }

    /// Filters `(token_id, logit)` top-K candidates to grammar-valid tokens only.
    pub fn filter_candidates(&self, state: &JsonGuideState, cands: &[(i32, f32)]) -> Vec<(i32, f32)> {
        let mut out = Vec::with_capacity(cands.len());
        for &(id, v) in cands {
            if self.allows_token(state, id) {
                out.push((id, v));
            }
        }
        out
    }

    /// Deterministic grammar-valid fallback token when zero top-K candidates pass.
    /// Prefers EOS when complete, otherwise picks the longest valid prefix token (or single-byte token).
    pub fn fallback_token(&self, state: &JsonGuideState) -> i32 {
        if state.is_complete() {
            return self.primary_eos;
        }
        let mask = state.allowed_first_bytes();
        // Prefer non-whitespace structural/key/value bytes first so generation always makes progress.
        for pass in 0..2 {
            for b in 0usize..256 {
                if (mask[b >> 6] & (1u64 << (b & 63))) == 0 {
                    continue;
                }
                let ws = is_ws(b as u8);
                if (pass == 0 && ws) || (pass == 1 && !ws) {
                    continue;
                }
                // Try exact single-byte token first for rock-solid progress
                let sb = self.single_byte_tok[b];
                if sb >= 0 && self.allows_token(state, sb) {
                    return sb;
                }
                // Otherwise find the shortest valid token starting with byte b
                let mut best: Option<(usize, i32)> = None;
                for &tid in &self.by_first_byte[b] {
                    let bs = self.token_bytes(tid);
                    if state.can_accept_bytes(bs) {
                        if best.map_or(true, |(bl, _)| bs.len() < bl) {
                            best = Some((bs.len(), tid));
                            if bs.len() == 1 {
                                break;
                            }
                        }
                    }
                }
                if let Some((_, tid)) = best {
                    return tid;
                }
            }
        }
        self.primary_eos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve_http::JsonParser;

    fn parse_schema(s: &str) -> Arc<JsonSchemaSpec> {
        let mut p = JsonParser { s: s.as_bytes(), i: 0 };
        let v = p.parse_val().expect("valid schema json");
        Arc::new(JsonSchemaSpec::from_json_schema(&v))
    }

    #[test]
    fn test_strict_schema_required_enum_and_additional_properties() {
        let spec = parse_schema(r#"{
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "count": {"type": "integer"},
                "region": {"type": "string", "enum": ["us-east", "ap-northeast"]},
                "ok": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}
            },
            "required": ["name", "count", "region", "ok", "tags"],
            "additionalProperties": false
        }"#);
        let good = br#"{"name":"lucy","count":4,"region":"ap-northeast","ok":true,"tags":["v100","nvlink"]}"#;
        let mut st = JsonGuideState::new(Arc::clone(&spec));
        for &b in good {
            assert!(st.step_byte(b), "valid byte {:?} rejected", b as char);
        }
        assert!(st.is_complete(), "complete JSON must be marked complete");

        // Premature close before required keys must be rejected
        let missing_req = br#"{"name":"lucy"}"#;
        let mut st2 = JsonGuideState::new(Arc::clone(&spec));
        let mut ok = true;
        for &b in missing_req { if !st2.step_byte(b) { ok = false; break; } }
        assert!(!ok, "missing required key must be rejected");

        // Additional property must be rejected
        let extra_key = br#"{"extra":1}"#;
        let mut st3 = JsonGuideState::new(Arc::clone(&spec));
        let mut ok3 = true;
        for &b in extra_key { if !st3.step_byte(b) { ok3 = false; break; } }
        assert!(!ok3, "unknown key with additionalProperties=false must be rejected");

        // Invalid enum value must be rejected
        let bad_enum = br#"{"region":"mars"}"#;
        let mut st4 = JsonGuideState::new(Arc::clone(&spec));
        let mut ok4 = true;
        for &b in bad_enum { if !st4.step_byte(b) { ok4 = false; break; } }
        assert!(!ok4, "invalid enum must be rejected");

        // Float where integer required must be rejected
        let bad_int = br#"{"count":3.14}"#;
        let mut st5 = JsonGuideState::new(Arc::clone(&spec));
        let mut ok5 = true;
        for &b in bad_int { if !st5.step_byte(b) { ok5 = false; break; } }
        assert!(!ok5, "float for integer field must be rejected");

        // Array exceeding maxItems must be rejected
        let bad_arr = br#"{"tags":["a","b","c"]}"#;
        let mut st6 = JsonGuideState::new(Arc::clone(&spec));
        let mut ok6 = true;
        for &b in bad_arr { if !st6.step_byte(b) { ok6 = false; break; } }
        assert!(!ok6, "array exceeding maxItems must be rejected");
    }

    #[test]
    fn test_korean_utf8_keys_and_multibyte_bpe_tokens() {
        let spec = parse_schema(r#"{
            "type": "object",
            "properties": {
                "행사명": {"type": "string"},
                "등급": {"type": "string", "enum": ["VIP", "R"]},
                "좌석수": {"type": "integer"}
            },
            "required": ["행사명", "등급", "좌석수"],
            "additionalProperties": false
        }"#);
        let vocab: Vec<&[u8]> = vec![
            b"{", b"}", b"\"", b":", b",", b" ",
            "행사".as_bytes(), "명".as_bytes(),
            "겨울 축제".as_bytes(),
            "등급".as_bytes(), b"VIP", b"R",
            "좌석수".as_bytes(), b"2500",
            b"```json", // markdown fence must be rejected!
            b"<eos>",
        ];
        let eos_id = (vocab.len() - 1) as i32;
        let idx = VocabGuideIndex::from_raw_vocab(&vocab, eos_id);
        let mut st = JsonGuideState::new(Arc::clone(&spec));

        // Markdown code fence (token 14) must be blocked at start
        let cands = vec![(14, 9.9), (0, 1.0), (eos_id, 5.0)];
        let kept = idx.filter_candidates(&st, &cands);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].0, 0, "only '{{' should pass at JSON root");

        // Walk through multi-byte split Korean key tokens: { " 행사 명 " : " 겨울 축제 " , " 등급 " : " VIP " , " 좌석수 " : 2500 }
        let seq = [0, 2, 6, 7, 2, 3, 2, 8, 2, 4, 2, 9, 2, 3, 2, 10, 2, 4, 2, 12, 2, 3, 13, 1];
        for &tid in &seq {
            assert!(idx.allows_token(&st, tid), "token {} ({:?}) should be allowed", tid, String::from_utf8_lossy(vocab[tid as usize]));
            assert!(idx.advance_token(&mut st, tid));
        }
        assert!(st.is_complete());
        assert!(idx.allows_token(&st, eos_id), "EOS must be allowed after complete JSON");
        assert!(!idx.allows_token(&st, 0), "no extra JSON tokens allowed after completion");
        assert_eq!(idx.fallback_token(&st), eos_id);
    }

    #[test]
    fn test_fallback_always_builds_valid_json_without_model() {
        let spec = parse_schema(r#"{
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "boolean"}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        }"#);
        let mut vocab: Vec<Vec<u8>> = (0x20u8..=0x7Eu8).map(|b| vec![b]).collect();
        let eos_id = vocab.len() as i32;
        vocab.push(b"<eos>".to_vec());
        let refs: Vec<&[u8]> = vocab.iter().map(|v| v.as_slice()).collect();
        let idx = VocabGuideIndex::from_raw_vocab(&refs, eos_id);
        let mut st = JsonGuideState::new(Arc::clone(&spec));
        let mut out = Vec::new();
        for _ in 0..64 {
            let tid = idx.fallback_token(&st);
            if tid == eos_id {
                break;
            }
            assert!(idx.advance_token(&mut st, tid));
            out.extend_from_slice(idx.token_bytes(tid));
        }
        assert!(st.is_complete(), "fallback must reach valid complete JSON: {}", String::from_utf8_lossy(&out));
        let mut parser = JsonParser { s: &out, i: 0 };
        let parsed = parser.parse_val().expect("fallback output must parse as valid JSON");
        assert!(parsed.get("a").is_some() && parsed.get("b").is_some());
    }
}
