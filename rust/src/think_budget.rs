// Per-request thinking budget and reasoning effort controls.

use crate::serve_http::JsonVal;
use crate::tokenizer::BpeTokenizer;

pub const INVALID_BUDGET_MSG: &str =
    "thinking_token_budget must be a non-negative integer or -1 for unlimited";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" | "max" => Ok(Self::XHigh),
            other => Err(format!(
                "unsupported reasoning_effort '{}': expected one of off, none, minimal, low, medium, high, xhigh, max",
                other
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }

    pub fn system_instruction(&self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Minimal => Some(
                "Reasoning effort is set to low. Keep your thinking extremely brief and move directly to the final answer.",
            ),
            Self::Low => Some(
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            ),
            Self::Medium => Some(
                "Reasoning effort is set to medium. Think clearly and concisely before giving the final answer.",
            ),
            Self::High => Some("Reasoning effort is set to high."),
            Self::XHigh => Some(
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            ),
        }
    }

    pub fn default_budget(&self) -> Option<usize> {
        match self {
            Self::Off => Some(0),
            Self::Minimal => env_budget_override("LUCY_EFFORT_MINIMAL_BUDGET", Some(128)),
            Self::Low => env_budget_override("LUCY_EFFORT_LOW_BUDGET", Some(512)),
            Self::Medium => env_budget_override("LUCY_EFFORT_MEDIUM_BUDGET", Some(2048)),
            Self::High => env_budget_override("LUCY_EFFORT_HIGH_BUDGET", Some(8192)),
            Self::XHigh => env_budget_override("LUCY_EFFORT_XHIGH_BUDGET", None),
        }
    }
}

fn env_budget_override(key: &str, default_val: Option<usize>) -> Option<usize> {
    let Ok(raw) = std::env::var(key) else {
        return default_val;
    };
    let t = raw.trim();
    if t.is_empty() {
        return default_val;
    }
    if let Ok(v) = t.parse::<i64>() {
        if v < 0 {
            None
        } else {
            Some(v as usize)
        }
    } else {
        default_val
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkingControls {
    pub enable_thinking: bool,
    pub effort: Option<ReasoningEffort>,
    pub budget: Option<usize>,
    pub explicit_budget: bool,
}

impl ThinkingControls {
    pub fn system_instruction(&self) -> Option<&'static str> {
        if !self.enable_thinking {
            return None;
        }
        self.effort.and_then(|e| e.system_instruction())
    }
}

/// Parse a JSON thinking budget value.
/// Ok(None) = absent or null, Ok(Some(None)) = -1 (unlimited), Ok(Some(Some(n))) = n >= 0.
pub fn parse_budget_json(val: Option<&JsonVal>) -> Result<Option<Option<usize>>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    match v {
        JsonVal::Null => Ok(None),
        JsonVal::Num(n) => {
            if !n.is_finite() || n.fract() != 0.0 {
                return Err(INVALID_BUDGET_MSG.to_string());
            }
            if *n == -1.0 {
                return Ok(Some(None));
            }
            if *n >= 0.0 && *n <= (usize::MAX as f64) && *n <= 9_007_199_254_740_991.0 {
                return Ok(Some(Some(*n as usize)));
            }
            Err(INVALID_BUDGET_MSG.to_string())
        }
        _ => Err(INVALID_BUDGET_MSG.to_string()),
    }
}

pub fn parse_budget_header(hdr: Option<&str>) -> Result<Option<Option<usize>>, String> {
    let Some(raw) = hdr.map(|s| s.trim()).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if raw.eq_ignore_ascii_case("unlimited") || raw == "-1" {
        return Ok(Some(None));
    }
    match raw.parse::<i64>() {
        Ok(v) if v >= 0 => Ok(Some(Some(v as usize))),
        _ => Err(INVALID_BUDGET_MSG.to_string()),
    }
}

fn parse_effort_json(val: &JsonVal, field: &str) -> Result<Option<ReasoningEffort>, String> {
    match val {
        JsonVal::Null => Ok(None),
        JsonVal::Str(s) => {
            if s.trim().is_empty() {
                Ok(None)
            } else {
                ReasoningEffort::parse(s).map(Some)
            }
        }
        _ => Err(format!("{} must be a string", field)),
    }
}

pub fn parse_thinking_controls(
    root: &JsonVal,
    hdr_budget: Option<&str>,
    hdr_effort: Option<&str>,
    is_chat: bool,
) -> Result<ThinkingControls, String> {
    let mut switches: Vec<(&'static str, bool)> = Vec::new();
    let mut efforts: Vec<(&'static str, ReasoningEffort)> = Vec::new();
    let mut json_budgets: Vec<(&'static str, Option<usize>)> = Vec::new();

    if let Some(ctk) = root.get("chat_template_kwargs") {
        if !matches!(ctk, JsonVal::Null) {
            if !matches!(ctk, JsonVal::Obj(_)) {
                return Err("chat_template_kwargs must be an object".to_string());
            }
            if let Some(et) = ctk.get("enable_thinking") {
                match et {
                    JsonVal::Null => {}
                    JsonVal::Bool(b) => switches.push(("chat_template_kwargs.enable_thinking", *b)),
                    _ => return Err("chat_template_kwargs.enable_thinking must be a boolean".to_string()),
                }
            }
            if let Some(re) = ctk.get("reasoning_effort") {
                if let Some(ef) = parse_effort_json(re, "chat_template_kwargs.reasoning_effort")? {
                    efforts.push(("chat_template_kwargs.reasoning_effort", ef));
                }
            }
        }
    }

    if let Some(et) = root.get("enable_thinking") {
        match et {
            JsonVal::Null => {}
            JsonVal::Bool(b) => switches.push(("enable_thinking", *b)),
            _ => return Err("enable_thinking must be a boolean".to_string()),
        }
    }

    if let Some(re) = root.get("reasoning_effort") {
        if let Some(ef) = parse_effort_json(re, "reasoning_effort")? {
            efforts.push(("reasoning_effort", ef));
        }
    }

    if let Some(oc) = root.get("output_config") {
        if !matches!(oc, JsonVal::Null) {
            if !matches!(oc, JsonVal::Obj(_)) {
                return Err("output_config must be an object".to_string());
            }
            if let Some(ef_val) = oc.get("effort") {
                if let Some(ef) = parse_effort_json(ef_val, "output_config.effort")? {
                    efforts.push(("output_config.effort", ef));
                }
            }
        }
    }

    if let Some(r_obj) = root.get("reasoning") {
        if !matches!(r_obj, JsonVal::Null) {
            if let JsonVal::Obj(_) = r_obj {
                if let Some(ef_val) = r_obj.get("effort") {
                    if let Some(ef) = parse_effort_json(ef_val, "reasoning.effort")? {
                        efforts.push(("reasoning.effort", ef));
                    }
                }
            } else {
                return Err("reasoning must be an object".to_string());
            }
        }
    }

    if let Some(th) = root.get("thinking") {
        if !matches!(th, JsonVal::Null) {
            if !matches!(th, JsonVal::Obj(_)) {
                return Err("thinking must be an object".to_string());
            }
            if let Some(ty) = th.get("type") {
                match ty {
                    JsonVal::Null => {}
                    JsonVal::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                        "disabled" => switches.push(("thinking.type", false)),
                        "enabled" | "adaptive" => switches.push(("thinking.type", true)),
                        other => {
                            return Err(format!(
                                "unsupported thinking.type '{}': expected disabled, enabled, or adaptive",
                                other
                            ));
                        }
                    },
                    _ => return Err("thinking.type must be a string".to_string()),
                }
            }
            if let Some(bt) = th.get("budget_tokens") {
                if let Some(parsed) = parse_budget_json(Some(bt))? {
                    json_budgets.push(("thinking.budget_tokens", parsed));
                }
            }
        }
    }

    if let Some(tb) = root.get("thinking_token_budget") {
        if let Some(parsed) = parse_budget_json(Some(tb))? {
            json_budgets.push(("thinking_token_budget", parsed));
        }
    }

    if efforts.is_empty() {
        if let Some(raw_h) = hdr_effort.map(|s| s.trim()).filter(|s| !s.is_empty()) {
            efforts.push(("X-Lucy-Reasoning-Effort", ReasoningEffort::parse(raw_h)?));
        }
    }

    let explicit_budget_val = if !json_budgets.is_empty() {
        let first = json_budgets[0].1;
        for &(_, b) in &json_budgets[1..] {
            if b != first {
                return Err("conflicting thinking budget values in request".to_string());
            }
        }
        Some(first)
    } else {
        parse_budget_header(hdr_budget)?
    };

    let effort = if !efforts.is_empty() {
        let first = efforts[0].1;
        for &(_, e) in &efforts[1..] {
            if e != first {
                return Err("conflicting reasoning_effort values in request".to_string());
            }
        }
        Some(first)
    } else {
        None
    };

    let explicit_switch = if !switches.is_empty() {
        let first = switches[0].1;
        for &(_, s) in &switches[1..] {
            if s != first {
                return Err("conflicting enable_thinking values in request".to_string());
            }
        }
        Some(first)
    } else {
        None
    };

    if let (Some(ef), Some(sw)) = (effort, explicit_switch) {
        if ef.is_enabled() != sw {
            return Err(format!(
                "conflicting thinking controls: enable_thinking={} and reasoning_effort={}",
                sw,
                ef.as_str()
            ));
        }
    }

    let mut enable_thinking = match (explicit_switch, effort) {
        (Some(sw), _) => sw,
        (None, Some(ef)) => ef.is_enabled(),
        (None, None) => true,
    };

    if !enable_thinking {
        if let Some(Some(n)) = explicit_budget_val {
            if n > 0 {
                return Err(format!(
                    "conflicting thinking controls: thinking is disabled while thinking_token_budget={}",
                    n
                ));
            }
        }
    }

    let explicit_budget = explicit_budget_val.is_some();
    let mut budget = match explicit_budget_val {
        Some(None) => None,
        Some(Some(n)) => Some(n),
        None => effort.and_then(|e| e.default_budget()),
    };

    if is_chat && enable_thinking && explicit_budget_val == Some(Some(0)) {
        enable_thinking = false;
        budget = Some(0);
    }

    Ok(ThinkingControls {
        enable_thinking,
        effort,
        budget,
        explicit_budget,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkMarkers {
    pub start: Vec<i32>,
    pub end: Vec<i32>,
    pub force: Vec<i32>,
}

impl ThinkMarkers {
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Option<Self> {
        let start: Vec<i32> = tok.encode("<think>").into_iter().map(|x| x as i32).collect();
        let end: Vec<i32> = tok.encode("</think>").into_iter().map(|x| x as i32).collect();
        if start.len() != 1 || end.len() != 1 || start == end {
            return None;
        }
        let force = match std::env::var("LUCY_THINK_FORCE_END_TEXT").ok() {
            Some(ref s) if !s.is_empty() => {
                let enc: Vec<i32> = tok.encode(s).into_iter().map(|x| x as i32).collect();
                if enc.windows(end.len()).any(|w| w == end.as_slice()) {
                    enc
                } else {
                    end.clone()
                }
            }
            _ => end.clone(),
        };
        Some(Self { start, end, force })
    }
}

#[derive(Debug, Clone)]
pub struct ThinkBudget {
    budget: usize,
    markers: ThinkMarkers,
    in_think: bool,
    count: usize,
    total_think_tokens: usize,
    forcing: Option<usize>,
    recent: Vec<i32>,
    expect_think_open: bool,
    opened_once: bool,
    steps_seen: usize,
    pub forced_count: usize,
    pub forced_at: Option<usize>,
}

fn rfind_slice(hay: &[i32], needle: &[i32]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (0..=hay.len() - needle.len())
        .rev()
        .find(|&i| &hay[i..i + needle.len()] == needle)
}

impl ThinkBudget {
    pub fn new(budget: usize, markers: ThinkMarkers, prompt_ids: &[i64], expect_think_open: bool) -> Self {
        let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&x| x as i32).collect();
        let last_start = rfind_slice(&prompt_i32, &markers.start);
        let last_end = rfind_slice(&prompt_i32, &markers.end);
        let (in_think, count) = match (last_start, last_end) {
            (Some(s), e) if e.map_or(true, |e_pos| s > e_pos) => {
                (true, prompt_i32.len() - (s + markers.start.len()))
            }
            _ => (false, 0),
        };
        let keep = markers.start.len().max(markers.end.len());
        let recent = prompt_i32[prompt_i32.len().saturating_sub(keep)..].to_vec();
        Self {
            budget,
            markers,
            in_think,
            count,
            total_think_tokens: 0,
            forcing: None,
            recent,
            expect_think_open,
            opened_once: in_think,
            steps_seen: 0,
            forced_count: 0,
            forced_at: None,
        }
    }

    /// Maximum model tokens allowed before a forced end token must be emitted.
    pub fn room(&self) -> Option<usize> {
        if self.forcing.is_some() {
            Some(0)
        } else if self.in_think {
            Some(self.budget.saturating_sub(self.count))
        } else if self.expect_think_open && !self.opened_once && self.steps_seen < 4 {
            Some(self.budget.max(1))
        } else {
            None
        }
    }

    /// Filter each emitted token in order. Returns (token_to_emit, was_forced).
    pub fn filter(&mut self, tok_id: i32) -> (i32, bool) {
        self.steps_seen = self.steps_seen.saturating_add(1);
        if self.forcing.is_none() && self.in_think && self.count >= self.budget {
            if self.markers.end.len() == 1 && tok_id == self.markers.end[0] {
                self.push_recent(tok_id);
                self.in_think = false;
                self.count = 0;
                return (tok_id, false);
            }
            self.forcing = Some(0);
            self.forced_at = Some(self.count);
        }
        if let Some(i) = self.forcing {
            let f = self.markers.force[i];
            self.push_recent(f);
            if i + 1 >= self.markers.force.len() {
                self.forcing = None;
                self.in_think = false;
                self.count = 0;
                self.forced_count += 1;
            } else {
                self.forcing = Some(i + 1);
            }
            return (f, true);
        }
        self.push_recent(tok_id);
        if self.in_think {
            if self.recent.ends_with(&self.markers.end) {
                self.in_think = false;
                self.count = 0;
            } else {
                self.count += 1;
                self.total_think_tokens += 1;
            }
        } else if self.recent.ends_with(&self.markers.start) {
            self.in_think = true;
            self.opened_once = true;
            self.count = 0;
        }
        (tok_id, false)
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    pub fn total_think_tokens(&self) -> usize {
        self.total_think_tokens
    }

    fn push_recent(&mut self, tok_id: i32) {
        self.recent.push(tok_id);
        let keep = self.markers.start.len().max(self.markers.end.len());
        if self.recent.len() > keep {
            let cut = self.recent.len() - keep;
            self.recent.drain(..cut);
        }
    }
}

#[inline]
pub fn clamp_room(remaining: usize, room: Option<usize>) -> usize {
    room.map_or(remaining, |r| remaining.min(r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve_http::JsonParser;

    const THINK_START: i32 = 248068;
    const THINK_END: i32 = 248069;
    const NL: i32 = 198;

    fn qwen_markers() -> ThinkMarkers {
        ThinkMarkers {
            start: vec![THINK_START],
            end: vec![THINK_END],
            force: vec![THINK_END],
        }
    }

    fn parse_json(s: &str) -> JsonVal {
        JsonParser { s: s.as_bytes(), i: 0 }.parse_val().unwrap()
    }

    fn run_stream(tb: &mut ThinkBudget, model: &[i32]) -> Vec<i32> {
        model.iter().map(|&t| tb.filter(t).0).collect()
    }

    #[test]
    fn budget_parsing_valid_and_invalid() {
        let j = parse_json(r#"{"a":null,"b":-1,"c":0,"d":256,"e":-2,"f":1.5,"g":"5","h":true}"#);
        assert_eq!(parse_budget_json(None), Ok(None));
        assert_eq!(parse_budget_json(j.get("a")), Ok(None));
        assert_eq!(parse_budget_json(j.get("b")), Ok(Some(None)));
        assert_eq!(parse_budget_json(j.get("c")), Ok(Some(Some(0))));
        assert_eq!(parse_budget_json(j.get("d")), Ok(Some(Some(256))));
        for k in ["e", "f", "g", "h"] {
            assert!(parse_budget_json(j.get(k)).is_err(), "key {}", k);
        }
    }

    #[test]
    fn controls_effort_budget_and_conflicts() {
        let default_req = parse_json(r#"{"messages":[]}"#);
        let c0 = parse_thinking_controls(&default_req, None, None, true).unwrap();
        assert_eq!(c0.enable_thinking, true);
        assert_eq!(c0.effort, None);
        assert_eq!(c0.budget, None);
        assert_eq!(c0.system_instruction(), None);

        let low_req = parse_json(r#"{"reasoning_effort":"low","messages":[]}"#);
        let c_low = parse_thinking_controls(&low_req, None, None, true).unwrap();
        assert_eq!(c_low.enable_thinking, true);
        assert_eq!(c_low.effort, Some(ReasoningEffort::Low));
        assert_eq!(c_low.budget, Some(512));
        assert!(c_low.system_instruction().unwrap().contains("low"));

        let low_override = parse_json(r#"{"reasoning_effort":"low","thinking_token_budget":64}"#);
        let c_ov = parse_thinking_controls(&low_override, None, None, true).unwrap();
        assert_eq!(c_ov.budget, Some(64));

        let low_unlim = parse_json(r#"{"reasoning_effort":"low","thinking_token_budget":-1}"#);
        let c_unlim = parse_thinking_controls(&low_unlim, None, None, true).unwrap();
        assert_eq!(c_unlim.effort, Some(ReasoningEffort::Low));
        assert_eq!(c_unlim.budget, None);

        let off_req = parse_json(r#"{"reasoning_effort":"none"}"#);
        let c_off = parse_thinking_controls(&off_req, None, None, true).unwrap();
        assert_eq!(c_off.enable_thinking, false);
        assert_eq!(c_off.budget, Some(0));

        let zero_chat = parse_json(r#"{"thinking_token_budget":0}"#);
        let c_zero = parse_thinking_controls(&zero_chat, None, None, true).unwrap();
        assert_eq!(c_zero.enable_thinking, false);
        assert_eq!(c_zero.budget, Some(0));

        let hdr_only = parse_thinking_controls(&default_req, Some("96"), Some("medium"), true).unwrap();
        assert_eq!(hdr_only.effort, Some(ReasoningEffort::Medium));
        assert_eq!(hdr_only.budget, Some(96));

        let conflict = parse_json(r#"{"enable_thinking":false,"reasoning_effort":"high"}"#);
        assert!(parse_thinking_controls(&conflict, None, None, true).is_err());

        let bad_effort = parse_json(r#"{"reasoning_effort":"turbo"}"#);
        assert!(parse_thinking_controls(&bad_effort, None, None, true).is_err());

        let off_pos = parse_json(r#"{"enable_thinking":false,"thinking_token_budget":32}"#);
        assert!(parse_thinking_controls(&off_pos, None, None, true).is_err());

        let none_pos = parse_json(r#"{"reasoning_effort":"none","thinking_token_budget":16}"#);
        assert!(parse_thinking_controls(&none_pos, None, None, true).is_err());

        let off_zero = parse_json(r#"{"enable_thinking":false,"thinking_token_budget":0}"#);
        let c_oz = parse_thinking_controls(&off_zero, None, None, true).unwrap();
        assert_eq!((c_oz.enable_thinking, c_oz.budget), (false, Some(0)));
    }

    #[test]
    fn forces_end_when_model_generates_think_open() {
        let prompt: Vec<i64> = vec![1, 2, 3];
        let mut tb = ThinkBudget::new(3, qwen_markers(), &prompt, true);
        let out = run_stream(&mut tb, &[THINK_START, 10, 11, 12, 13, 14, 15]);
        assert_eq!(out, vec![THINK_START, 10, 11, 12, THINK_END, 14, 15]);
        assert_eq!((tb.forced_count, tb.in_think(), tb.total_think_tokens()), (1, false, 3));
        assert_eq!(tb.room(), None);
    }

    #[test]
    fn forces_end_with_prompt_opened_think() {
        let prompt: Vec<i64> = vec![1, 2, THINK_START as i64, NL as i64];
        let mut tb = ThinkBudget::new(4, qwen_markers(), &prompt, true);
        assert_eq!(tb.room(), Some(3));
        let out = run_stream(&mut tb, &[10, 11, 12, 13, 14]);
        assert_eq!(out, vec![10, 11, 12, THINK_END, 14]);
        assert_eq!((tb.forced_count, tb.forced_at, tb.in_think()), (1, Some(4), false));
    }

    #[test]
    fn natural_end_at_exact_budget_is_not_counted_as_forced() {
        let prompt: Vec<i64> = vec![1, 2];
        let mut tb = ThinkBudget::new(2, qwen_markers(), &prompt, true);
        let out = run_stream(&mut tb, &[THINK_START, 10, 11, THINK_END, 20]);
        assert_eq!(out, vec![THINK_START, 10, 11, THINK_END, 20]);
        assert_eq!((tb.forced_count, tb.in_think(), tb.total_think_tokens()), (0, false, 2));
    }

    #[test]
    fn speculative_room_clamp_never_forces_mid_round() {
        let prompt: Vec<i64> = vec![1, 2, THINK_START as i64, NL as i64];
        let mut tb = ThinkBudget::new(10, qwen_markers(), &prompt, true);
        let mut emitted = Vec::new();
        let mut step = 0i32;
        while emitted.len() < 14 {
            let room = clamp_room(64, tb.room());
            let width = room.clamp(1, 4);
            for j in 0..width {
                let (t, forced) = tb.filter(1000 + step);
                assert!(!forced || j == 0, "forced token must start its round");
                emitted.push(t);
                step += 1;
            }
        }
        assert_eq!(emitted.iter().position(|&t| t == THINK_END), Some(9));
    }

    #[test]
    fn thinking_off_prompt_stays_untouched() {
        let prompt: Vec<i64> = vec![1, THINK_START as i64, 271, THINK_END as i64, 271];
        let mut tb = ThinkBudget::new(0, qwen_markers(), &prompt, false);
        assert_eq!(tb.room(), None);
        assert_eq!(run_stream(&mut tb, &[10, 11, 12]), vec![10, 11, 12]);
        assert_eq!(tb.forced_count, 0);
    }
}
