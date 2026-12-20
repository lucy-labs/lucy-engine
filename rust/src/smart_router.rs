// Pure-Rust OpenAI-compatible smart router: prefix-affinity (HRW), health-checked failover, priority forwarding, and SSE streaming proxy.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::serve_http::{json_escape, JsonParser, JsonVal};
use crate::think_budget::{parse_thinking_controls, ThinkingControls};

#[derive(Debug, Clone)]
pub struct BackendSpec {
    pub model: String,
    pub addr: String,
}

#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub bind: String,
    pub backends: Vec<BackendSpec>,
    pub aliases: Vec<(String, String)>,
    pub default_model: Option<String>,
    pub health_interval_ms: u64,
    pub connect_timeout_ms: u64,
    pub read_timeout_secs: u64,
    pub fail_threshold: u32,
    pub overload_diff: usize,
}

impl RouterConfig {
    pub fn from_cli_args(args: &[String]) -> Result<Self, String> {
        let bind = args.first().cloned().unwrap_or_else(|| "0.0.0.0:18088".to_string());
        let mut backends = Vec::new();
        let mut aliases = Vec::new();
        let mut default_model = None;

        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "--backend" | "-b" => {
                    let spec = args.get(i + 1).ok_or("--backend requires <model>=<host:port>")?;
                    let (m, a) = spec.split_once('=').ok_or("--backend format must be <model>=<host:port>")?;
                    backends.push(BackendSpec { model: m.trim().to_string(), addr: a.trim().to_string() });
                    i += 2;
                }
                "--alias" | "-a" => {
                    let spec = args.get(i + 1).ok_or("--alias requires <from>=<to>")?;
                    let (from, to) = spec.split_once('=').ok_or("--alias format must be <from>=<to>")?;
                    aliases.push((from.trim().to_string(), to.trim().to_string()));
                    i += 2;
                }
                "--default-model" | "-d" => {
                    default_model = Some(args.get(i + 1).ok_or("--default-model requires <model>")?.trim().to_string());
                    i += 2;
                }
                other => {
                    if let Some((m, a)) = other.split_once('=') {
                        backends.push(BackendSpec { model: m.trim().to_string(), addr: a.trim().to_string() });
                    }
                    i += 1;
                }
            }
        }

        if backends.is_empty() {
            return Err("no backends configured; pass --backend <model>=<host:port>".into());
        }
        if default_model.is_none() {
            default_model = Some(backends[0].model.clone());
        }

        let env_u64 = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let env_u32 = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let env_usize = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);

        Ok(Self {
            bind,
            backends,
            aliases,
            default_model,
            health_interval_ms: env_u64("LUCY_ROUTER_HEALTH_MS", 3000),
            connect_timeout_ms: env_u64("LUCY_ROUTER_CONNECT_MS", 1500),
            read_timeout_secs: env_u64("LUCY_ROUTER_READ_SECS", 600),
            fail_threshold: env_u32("LUCY_ROUTER_FAIL_THRESHOLD", 2),
            overload_diff: env_usize("LUCY_ROUTER_OVERLOAD_DIFF", 2),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteReason {
    Single,
    Affinity,
    Spillover,
    LeastLoaded,
    Failover,
    CrossModelFailover,
}

impl RouteReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            RouteReason::Single => "single",
            RouteReason::Affinity => "affinity",
            RouteReason::Spillover => "spillover",
            RouteReason::LeastLoaded => "least-loaded",
            RouteReason::Failover => "failover",
            RouteReason::CrossModelFailover => "cross-model-failover",
        }
    }
}

pub struct BackendState {
    pub model: String,
    pub addr: String,
    pub healthy: AtomicBool,
    pub consecutive_failures: AtomicU32,
    pub inflight: AtomicUsize,
    pub total_requests: AtomicU64,
    pub affinity_hits: AtomicU64,
    pub spillovers: AtomicU64,
    pub failovers: AtomicU64,
    pub errors: AtomicU64,
    // v1.6.0 KV-Pressure telemetry populated from backend `/health` (Report #111)
    pub kv_free_blocks: AtomicUsize,
    pub kv_total_blocks: AtomicUsize,
    pub pending_prefill_tokens: AtomicUsize,
    pub l2_hit_rate_bps: AtomicU32,
    pub max_slots: AtomicUsize,
}

impl BackendState {
    fn new(spec: &BackendSpec) -> Self {
        Self {
            model: spec.model.clone(),
            addr: spec.addr.clone(),
            healthy: AtomicBool::new(true),
            consecutive_failures: AtomicU32::new(0),
            inflight: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            affinity_hits: AtomicU64::new(0),
            spillovers: AtomicU64::new(0),
            failovers: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            kv_free_blocks: AtomicUsize::new(0),
            kv_total_blocks: AtomicUsize::new(0),
            pending_prefill_tokens: AtomicUsize::new(0),
            l2_hit_rate_bps: AtomicU32::new(0),
            max_slots: AtomicUsize::new(16),
        }
    }

    /// Compute Report #111 KV-pressure + prefix-aware routing cost for this backend.
    pub fn kv_route_cost(&self, need_kv_ratio: f64, is_prefix_preferred: bool) -> f64 {
        let kv_tot = self.kv_total_blocks.load(Ordering::Relaxed);
        let used_ratio = if kv_tot > 0 {
            let free = self.kv_free_blocks.load(Ordering::Relaxed).min(kv_tot);
            (kv_tot - free) as f64 / (kv_tot as f64)
        } else {
            0.0
        };
        let proj_kv = used_ratio + need_kv_ratio.max(0.0);
        let oom_pen = if proj_kv > 0.95 { 100.0 } else { 0.0 };
        let pending_pf = self.pending_prefill_tokens.load(Ordering::Relaxed) as f64;
        let inf = self.inflight.load(Ordering::Relaxed) as f64;
        let ms = self.max_slots.load(Ordering::Relaxed).max(1) as f64;
        let prefix_bonus = if is_prefix_preferred { 0.25 } else { 0.0 };
        oom_pen + 1.5 * proj_kv + 0.4 * (pending_pf / 4096.0) + 0.3 * (inf / ms) - prefix_bonus
    }
}

pub struct SmartRouter {
    pub cfg: RouterConfig,
    pub backends: Vec<BackendState>,
    pub aliases: HashMap<String, String>,
    pub started_at: Instant,
    pub shutdown: AtomicBool,
    route_lock: Mutex<()>,
    min_affinity_bytes: usize,
}

impl SmartRouter {
    pub fn new(cfg: RouterConfig) -> Arc<Self> {
        let backends = cfg.backends.iter().map(BackendState::new).collect();
        let mut aliases = HashMap::new();
        for (k, v) in &cfg.aliases {
            aliases.insert(k.clone(), v.clone());
        }
        let min_affinity_bytes = std::env::var("LUCY_ROUTER_MIN_AFFINITY_BYTES")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(768);
        Arc::new(Self {
            cfg,
            backends,
            aliases,
            started_at: Instant::now(),
            shutdown: AtomicBool::new(false),
            route_lock: Mutex::new(()),
            min_affinity_bytes,
        })
    }

    pub fn resolve_model(&self, requested: Option<&str>) -> (String, bool) {
        let raw = requested.map(|s| s.trim()).filter(|s| !s.is_empty());
        let is_auto = matches!(raw, None | Some("auto"));
        let resolved = match raw {
            Some(r) => self.aliases.get(r).cloned().unwrap_or_else(|| r.to_string()),
            None => self.cfg.default_model.clone().unwrap_or_else(|| self.backends[0].model.clone()),
        };
        (resolved, is_auto)
    }

    pub fn plan_candidates(
        &self,
        requested_model: Option<&str>,
        prefix_hash: Option<u64>,
        allow_cross_model_fallback: bool,
    ) -> Vec<(usize, RouteReason)> {
        self.plan_candidates_ex(requested_model, prefix_hash, usize::MAX, false, allow_cross_model_fallback)
    }

    pub fn plan_candidates_ex(
        &self,
        requested_model: Option<&str>,
        prefix_hash: Option<u64>,
        prefix_bytes: usize,
        has_session: bool,
        allow_cross_model_fallback: bool,
    ) -> Vec<(usize, RouteReason)> {
        self.plan_candidates_with_size(requested_model, prefix_hash, prefix_bytes, prefix_bytes, has_session, allow_cross_model_fallback)
    }

    pub fn plan_candidates_with_size(
        &self,
        requested_model: Option<&str>,
        prefix_hash: Option<u64>,
        prefix_bytes: usize,
        est_input_bytes: usize,
        has_session: bool,
        allow_cross_model_fallback: bool,
    ) -> Vec<(usize, RouteReason)> {
        let (target_model, is_auto) = self.resolve_model(requested_model);
        let mut primary_idxs: Vec<usize> = self.backends.iter().enumerate()
            .filter(|(_, b)| b.model == target_model)
            .map(|(i, _)| i)
            .collect();

        if primary_idxs.is_empty() {
            if let Some(def) = &self.cfg.default_model {
                primary_idxs = self.backends.iter().enumerate()
                    .filter(|(_, b)| &b.model == def)
                    .map(|(i, _)| i)
                    .collect();
            }
            if primary_idxs.is_empty() {
                primary_idxs = (0..self.backends.len()).collect();
            }
        }

        let mut healthy_idxs: Vec<usize> = primary_idxs.iter().copied()
            .filter(|&i| self.backends[i].healthy.load(Ordering::Relaxed))
            .collect();
        let unhealthy_idxs: Vec<usize> = primary_idxs.iter().copied()
            .filter(|&i| !self.backends[i].healthy.load(Ordering::Relaxed))
            .collect();

        let mut plan: Vec<(usize, RouteReason)> = Vec::new();

        if healthy_idxs.len() == 1 {
            plan.push((healthy_idxs[0], RouteReason::Single));
        } else if healthy_idxs.len() > 1 {
            let all_kv_telemetry = healthy_idxs.iter().all(|&i| self.backends[i].kv_total_blocks.load(Ordering::Relaxed) > 0);
            let est_toks = (est_input_bytes / 4).max(64);
            let est_blocks = est_toks.div_ceil(64) as f64;
            if let Some(ph) = prefix_hash {
                healthy_idxs.sort_by(|&a, &b| {
                    let sa = hrw_score(ph, &self.backends[a].addr);
                    let sb = hrw_score(ph, &self.backends[b].addr);
                    sb.cmp(&sa)
                });
                let best = healthy_idxs[0];
                let cache_worthy = has_session || prefix_bytes >= self.min_affinity_bytes;
                if all_kv_telemetry {
                    let mut scored: Vec<(usize, f64)> = healthy_idxs.iter().map(|&idx| {
                        let kv_tot = self.backends[idx].kv_total_blocks.load(Ordering::Relaxed);
                        let need_ratio = if kv_tot > 0 { est_blocks / (kv_tot as f64) } else { 0.0 };
                        let cost = self.backends[idx].kv_route_cost(need_ratio, cache_worthy && idx == best);
                        (idx, cost)
                    }).collect();
                    scored.sort_by(|a, b| a.1.total_cmp(&b.1));
                    let winner = scored[0].0;
                    let reason = if winner == best { RouteReason::Affinity } else { RouteReason::Spillover };
                    plan.push((winner, reason));
                    for &(idx, _) in &scored[1..] {
                        plan.push((idx, RouteReason::Failover));
                    }
                } else {
                    let best_inf = self.backends[best].inflight.load(Ordering::Relaxed);
                    let min_pos = healthy_idxs.iter().enumerate()
                        .min_by_key(|(_, &idx)| self.backends[idx].inflight.load(Ordering::Relaxed))
                        .map(|(p, _)| p)
                        .unwrap_or(0);
                    let min_idx = healthy_idxs[min_pos];
                    let min_inf = self.backends[min_idx].inflight.load(Ordering::Relaxed);

                    let eff_slack = if min_inf >= 1 || !cache_worthy {
                        1usize
                    } else {
                        self.cfg.overload_diff.max(1)
                    };
                    if best_inf >= min_inf.saturating_add(eff_slack) && min_idx != best {
                        plan.push((min_idx, RouteReason::Spillover));
                        for &idx in &healthy_idxs {
                            if idx != min_idx {
                                plan.push((idx, RouteReason::Failover));
                            }
                        }
                    } else {
                        plan.push((best, RouteReason::Affinity));
                        for &idx in &healthy_idxs[1..] {
                            plan.push((idx, RouteReason::Failover));
                        }
                    }
                }
            } else if all_kv_telemetry {
                let mut scored: Vec<(usize, f64)> = healthy_idxs.iter().map(|&idx| {
                    let kv_tot = self.backends[idx].kv_total_blocks.load(Ordering::Relaxed);
                    let need_ratio = if kv_tot > 0 { est_blocks / (kv_tot as f64) } else { 0.0 };
                    (idx, self.backends[idx].kv_route_cost(need_ratio, false))
                }).collect();
                scored.sort_by(|a, b| a.1.total_cmp(&b.1));
                plan.push((scored[0].0, RouteReason::LeastLoaded));
                for &(idx, _) in &scored[1..] {
                    plan.push((idx, RouteReason::Failover));
                }
            } else {
                healthy_idxs.sort_by_key(|&i| self.backends[i].inflight.load(Ordering::Relaxed));
                plan.push((healthy_idxs[0], RouteReason::LeastLoaded));
                for &idx in &healthy_idxs[1..] {
                    plan.push((idx, RouteReason::Failover));
                }
            }
        }

        if allow_cross_model_fallback || is_auto {
            let mut cross: Vec<usize> = (0..self.backends.len())
                .filter(|i| !primary_idxs.contains(i) && self.backends[*i].healthy.load(Ordering::Relaxed))
                .collect();
            cross.sort_by_key(|&i| self.backends[i].inflight.load(Ordering::Relaxed));
            for idx in cross {
                plan.push((idx, RouteReason::CrossModelFailover));
            }
        }

        for idx in unhealthy_idxs {
            plan.push((idx, RouteReason::Failover));
        }

        plan
    }

    pub fn reserve_candidates(
        &self,
        requested_model: Option<&str>,
        prefix_hash: Option<u64>,
        prefix_bytes: usize,
        has_session: bool,
        allow_cross_model_fallback: bool,
    ) -> (Vec<(usize, RouteReason)>, Option<usize>) {
        self.reserve_candidates_with_size(requested_model, prefix_hash, prefix_bytes, prefix_bytes, has_session, allow_cross_model_fallback)
    }

    pub fn reserve_candidates_with_size(
        &self,
        requested_model: Option<&str>,
        prefix_hash: Option<u64>,
        prefix_bytes: usize,
        est_input_bytes: usize,
        has_session: bool,
        allow_cross_model_fallback: bool,
    ) -> (Vec<(usize, RouteReason)>, Option<usize>) {
        let _lk = self.route_lock.lock().unwrap_or_else(|e| e.into_inner());
        let plan = self.plan_candidates_with_size(requested_model, prefix_hash, prefix_bytes, est_input_bytes, has_session, allow_cross_model_fallback);
        let reserved = if let Some(&(first_idx, _)) = plan.first() {
            self.backends[first_idx].inflight.fetch_add(1, Ordering::AcqRel);
            Some(first_idx)
        } else {
            None
        };
        (plan, reserved)
    }

    pub fn mark_success(&self, idx: usize) {
        let b = &self.backends[idx];
        b.consecutive_failures.store(0, Ordering::Relaxed);
        b.healthy.store(true, Ordering::Relaxed);
    }

    pub fn mark_failure(&self, idx: usize) {
        let b = &self.backends[idx];
        b.errors.fetch_add(1, Ordering::Relaxed);
        let fails = b.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if fails >= self.cfg.fail_threshold {
            b.healthy.store(false, Ordering::Relaxed);
        }
    }

    pub fn probe_all_health(&self) {
        let timeout = Duration::from_millis(self.cfg.connect_timeout_ms);
        for (idx, b) in self.backends.iter().enumerate() {
            if let Some(tel) = probe_backend_health(&b.addr, timeout) {
                if tel.kv_total_blocks > 0 {
                    b.kv_free_blocks.store(tel.kv_free_blocks.min(tel.kv_total_blocks), Ordering::Relaxed);
                    b.kv_total_blocks.store(tel.kv_total_blocks, Ordering::Relaxed);
                } else {
                    b.kv_free_blocks.store(0, Ordering::Relaxed);
                    b.kv_total_blocks.store(0, Ordering::Relaxed);
                }
                b.pending_prefill_tokens.store(tel.pending_prefill_tokens, Ordering::Relaxed);
                b.l2_hit_rate_bps.store((tel.l2_hit_rate.clamp(0.0, 1.0) * 10000.0) as u32, Ordering::Relaxed);
                if tel.max_slots > 0 {
                    b.max_slots.store(tel.max_slots, Ordering::Relaxed);
                }
                self.mark_success(idx);
            } else {
                let fails = b.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
                if fails >= self.cfg.fail_threshold {
                    b.healthy.store(false, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn health_json(&self) -> (bool, String) {
        let mut healthy_cnt = 0usize;
        let mut items = Vec::with_capacity(self.backends.len());
        for b in &self.backends {
            let ok = b.healthy.load(Ordering::Relaxed);
            if ok { healthy_cnt += 1; }
            items.push(format!(
                "{{\"model\":\"{}\",\"addr\":\"{}\",\"healthy\":{},\"inflight\":{}}}",
                json_escape(&b.model),
                json_escape(&b.addr),
                ok,
                b.inflight.load(Ordering::Relaxed)
            ));
        }
        let status = if healthy_cnt > 0 { "ok" } else { "degraded" };
        let body = format!(
            "{{\"status\":\"{}\",\"router\":\"lucy-smart-router\",\"features\":[\"thinking_token_budget\",\"reasoning_effort\"],\"healthy_backends\":{},\"total_backends\":{},\"backends\":[{}]}}",
            status, healthy_cnt, self.backends.len(), items.join(",")
        );
        (healthy_cnt > 0, body)
    }

    pub fn models_json(&self) -> String {
        let mut seen = HashSet::new();
        let mut data = Vec::new();
        for b in &self.backends {
            if seen.insert(b.model.clone()) {
                data.push(format!(
                    "{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"lucy\"}}",
                    json_escape(&b.model)
                ));
            }
        }
        for (alias, target) in &self.cfg.aliases {
            if seen.insert(alias.clone()) {
                data.push(format!(
                    "{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"lucy-alias\",\"root\":\"{}\"}}",
                    json_escape(alias),
                    json_escape(target)
                ));
            }
        }
        format!("{{\"object\":\"list\",\"data\":[{}]}}", data.join(","))
    }

    pub fn stats_json(&self) -> String {
        let mut items = Vec::with_capacity(self.backends.len());
        for b in &self.backends {
            items.push(format!(
                "{{\"model\":\"{}\",\"addr\":\"{}\",\"healthy\":{},\"inflight\":{},\"total_requests\":{},\"affinity_hits\":{},\"spillovers\":{},\"failovers\":{},\"errors\":{}}}",
                json_escape(&b.model),
                json_escape(&b.addr),
                b.healthy.load(Ordering::Relaxed),
                b.inflight.load(Ordering::Relaxed),
                b.total_requests.load(Ordering::Relaxed),
                b.affinity_hits.load(Ordering::Relaxed),
                b.spillovers.load(Ordering::Relaxed),
                b.failovers.load(Ordering::Relaxed),
                b.errors.load(Ordering::Relaxed)
            ));
        }
        format!(
            "{{\"uptime_secs\":{},\"default_model\":\"{}\",\"backends\":[{}]}}",
            self.started_at.elapsed().as_secs(),
            json_escape(self.cfg.default_model.as_deref().unwrap_or("")),
            items.join(",")
        )
    }
}

struct InflightGuard<'a>(&'a AtomicUsize);
impl<'a> Drop for InflightGuard<'a> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a_update(0xcbf2_9ce4_8422_2325, bytes)
}

fn hrw_score(prefix_hash: u64, addr: &str) -> u64 {
    let mut h = fnv1a_update(prefix_hash ^ 0x9e37_79b9_7f4a_7c15, addr.as_bytes());
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h
}

fn extract_text_prefix<'a>(val: &'a JsonVal, max_bytes: usize, out: &mut Vec<u8>) {
    match val {
        JsonVal::Str(s) => {
            let b = s.as_bytes();
            let take = b.len().min(max_bytes);
            out.extend_from_slice(&b[..take]);
        }
        JsonVal::Arr(parts) => {
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    let rem = max_bytes.saturating_sub(out.len());
                    if rem == 0 { break; }
                    let b = t.as_bytes();
                    out.extend_from_slice(&b[..b.len().min(rem)]);
                }
            }
        }
        _ => {}
    }
}

pub fn extract_prefix_hash(session_hdr: Option<&str>, json: Option<&JsonVal>) -> Option<u64> {
    extract_prefix_info(session_hdr, json).0
}

pub fn extract_prefix_info(session_hdr: Option<&str>, json: Option<&JsonVal>) -> (Option<u64>, usize, bool) {
    if let Some(sid) = session_hdr.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        return (Some(fnv1a64(sid.as_bytes())), sid.len(), true);
    }
    let root = match json {
        Some(r) => r,
        None => return (None, 0, false),
    };
    let mut key_buf: Vec<u8> = Vec::with_capacity(512);

    if let Some(tools) = root.get("tools").and_then(|v| v.as_arr()) {
        if !tools.is_empty() {
            key_buf.extend_from_slice(b"T:");
            for t in tools {
                if let Some(name) = t.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()) {
                    key_buf.extend_from_slice(name.as_bytes());
                    key_buf.push(b',');
                }
            }
        }
    }

    if let Some(msgs) = root.get("messages").and_then(|v| v.as_arr()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "system" || role == "developer" {
                key_buf.extend_from_slice(b"|S:");
                if let Some(c) = m.get("content") {
                    extract_text_prefix(c, 1024, &mut key_buf);
                }
            } else if role == "user" {
                key_buf.extend_from_slice(b"|U:");
                if let Some(c) = m.get("content") {
                    extract_text_prefix(c, 256, &mut key_buf);
                }
                break;
            }
        }
    } else if let Some(prompt) = root.get("prompt") {
        key_buf.extend_from_slice(b"|P:");
        extract_text_prefix(prompt, 256, &mut key_buf);
    }

    if !key_buf.is_empty() {
        let et_off = root
            .get("chat_template_kwargs")
            .and_then(|v| v.get("enable_thinking"))
            .and_then(|v| v.as_bool())
            .or_else(|| root.get("enable_thinking").and_then(|v| v.as_bool()))
            == Some(false);
        if et_off {
            key_buf.extend_from_slice(b"|ET:0");
        }
        let eff = root
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .or_else(|| root.get("chat_template_kwargs").and_then(|v| v.get("reasoning_effort")).and_then(|v| v.as_str()))
            .or_else(|| root.get("output_config").and_then(|v| v.get("effort")).and_then(|v| v.as_str()))
            .or_else(|| root.get("reasoning").and_then(|v| v.get("effort")).and_then(|v| v.as_str()));
        if let Some(e) = eff {
            let t = e.trim();
            if !t.is_empty() {
                key_buf.extend_from_slice(b"|RE:");
                key_buf.extend_from_slice(t.as_bytes());
            }
        }
    }
    if key_buf.is_empty() { (None, 0, false) } else { (Some(fnv1a64(&key_buf)), key_buf.len(), false) }
}

pub fn extract_priority(hdr_val: Option<&str>, json: Option<&JsonVal>) -> Option<i32> {
    if let Some(s) = hdr_val {
        if let Ok(v) = s.trim().parse::<i32>() {
            return Some(v.clamp(-100, 100));
        }
    }
    if let Some(root) = json {
        if let Some(JsonVal::Num(n)) = root.get("priority") {
            if n.is_finite() {
                return Some((*n as i32).clamp(-100, 100));
            }
        }
    }
    None
}

fn resolve_addr(addr: &str) -> Result<SocketAddr, String> {
    addr.to_socket_addrs()
        .map_err(|e| format!("resolve {} failed: {}", addr, e))?
        .next()
        .ok_or_else(|| format!("no socket addr for {}", addr))
}

#[derive(Default)]
struct HealthTelemetry {
    kv_free_blocks: usize,
    kv_total_blocks: usize,
    pending_prefill_tokens: usize,
    l2_hit_rate: f64,
    max_slots: usize,
}

fn probe_backend_health(addr: &str, timeout: Duration) -> Option<HealthTelemetry> {
    let deadline = Instant::now() + timeout;
    let sock = resolve_addr(addr).ok()?;
    let mut stream = TcpStream::connect_timeout(&sock, timeout).ok()?;
    let rem_w = deadline.saturating_duration_since(Instant::now());
    if rem_w.is_zero() { return None; }
    let _ = stream.set_write_timeout(Some(rem_w));
    let req = format!("GET /health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", addr);
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::with_capacity(2048);
    let mut tmp = [0u8; 1024];
    while raw.len() < 16384 {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() { return None; }
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&tmp[..n]),
            Err(_) => return None,
        }
    }
    let body_off = find_header_end(&raw)?;
    let hdr_str = std::str::from_utf8(&raw[..body_off]).ok()?;
    let status_line = hdr_str.lines().next()?;
    let status_ok = status_line.starts_with("HTTP/1.1 200 ")
        || status_line == "HTTP/1.1 200"
        || status_line.starts_with("HTTP/1.0 200 ")
        || status_line == "HTTP/1.0 200";
    if !status_ok {
        return None;
    }
    let mut expected_cl: Option<usize> = None;
    for line in hdr_str.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                expected_cl = v.trim().parse::<usize>().ok();
            }
        }
    }
    let body_bytes = &raw[body_off..];
    if let Some(cl) = expected_cl {
        if body_bytes.len() < cl {
            return None;
        }
    }
    let body_slice = match expected_cl {
        Some(cl) => &body_bytes[..cl],
        None => body_bytes,
    };
    let body_str = std::str::from_utf8(body_slice).ok()?.trim();
    let mut tel = HealthTelemetry::default();
    if !body_str.is_empty() {
        if body_str.starts_with('{') {
            let js = JsonParser::parse(body_str).ok()?;
            if let Some(v) = js.get("kv_free_blocks").and_then(|x| x.as_f64()) { tel.kv_free_blocks = v.max(0.0) as usize; }
            if let Some(v) = js.get("kv_total_blocks").and_then(|x| x.as_f64()) { tel.kv_total_blocks = v.max(0.0) as usize; }
            if let Some(v) = js.get("pending_prefill_tokens").and_then(|x| x.as_f64()) { tel.pending_prefill_tokens = v.max(0.0) as usize; }
            if let Some(v) = js.get("l2_hit_rate").and_then(|x| x.as_f64()) { tel.l2_hit_rate = v; }
            if let Some(v) = js.get("max_slots").and_then(|x| x.as_f64()) { tel.max_slots = v.max(0.0) as usize; }
        } else if !body_str.eq_ignore_ascii_case("ok") {
            return None;
        }
    }
    Some(tel)
}

struct ParsedHttpReq {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl ParsedHttpReq {
    fn header(&self, name: &str) -> Option<&str> {
        for (k, v) in &self.headers {
            if k.eq_ignore_ascii_case(name) {
                return Some(v.as_str());
            }
        }
        None
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<ParsedHttpReq, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    if n == 0 {
        return Err("eof".into());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut headers = Vec::new();
    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        let rn = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if rn == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kk = k.trim().to_string();
            let vv = v.trim().to_string();
            if kk.eq_ignore_ascii_case("content-length") {
                content_len = vv.parse().unwrap_or(0);
            }
            headers.push((kk, vv));
        }
    }

    if content_len > 32 * 1024 * 1024 {
        return Err("request body too large".into());
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }

    Ok(ParsedHttpReq { method, path, headers, body })
}

fn write_simple_resp(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n{}",
        status, content_type, body.len(), body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn parse_status_code(hdr_bytes: &[u8]) -> u16 {
    let s = String::from_utf8_lossy(hdr_bytes);
    s.lines().next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0)
}

fn proxy_attempt(
    client: &mut TcpStream,
    req: &ParsedHttpReq,
    backend_addr: &str,
    reason: RouteReason,
    prefix_hash: Option<u64>,
    priority: Option<i32>,
    thinking: Option<ThinkingControls>,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<u16, String> {
    let sock = resolve_addr(backend_addr)?;
    let mut upstream = TcpStream::connect_timeout(&sock, connect_timeout)
        .map_err(|e| format!("connect {} failed: {}", backend_addr, e))?;
    let _ = upstream.set_nodelay(true);
    let _ = upstream.set_read_timeout(if read_timeout.is_zero() { None } else { Some(read_timeout) });
    let _ = upstream.set_write_timeout(Some(Duration::from_secs(30)));

    let mut out = String::with_capacity(256);
    out.push_str(&format!("{} {} HTTP/1.1\r\n", req.method, req.path));
    out.push_str(&format!("Host: {}\r\n", backend_addr));
    out.push_str("Connection: close\r\n");
    if let Some(ct) = req.header("content-type") {
        out.push_str(&format!("Content-Type: {}\r\n", ct));
    } else if !req.body.is_empty() {
        out.push_str("Content-Type: application/json\r\n");
    }
    if let Some(auth) = req.header("authorization") {
        out.push_str(&format!("Authorization: {}\r\n", auth));
    }
    if let Some(p) = priority {
        out.push_str(&format!("X-Lucy-Priority: {}\r\n", p));
    }
    if let Some(tb) = req.header("x-lucy-thinking-budget") {
        out.push_str(&format!("X-Lucy-Thinking-Budget: {}\r\n", tb));
    }
    if let Some(re) = req.header("x-lucy-reasoning-effort") {
        out.push_str(&format!("X-Lucy-Reasoning-Effort: {}\r\n", re));
    }
    out.push_str(&format!("Content-Length: {}\r\n\r\n", req.body.len()));

    upstream.write_all(out.as_bytes()).map_err(|e| format!("write hdr: {}", e))?;
    if !req.body.is_empty() {
        upstream.write_all(&req.body).map_err(|e| format!("write body: {}", e))?;
    }
    upstream.flush().map_err(|e| format!("flush upstream: {}", e))?;

    let mut hdr_buf: Vec<u8> = Vec::with_capacity(2048);
    let mut tmp = [0u8; 4096];
    let hdr_end = loop {
        let n = upstream.read(&mut tmp).map_err(|e| format!("read hdr: {}", e))?;
        if n == 0 {
            return Err("upstream eof before headers".into());
        }
        hdr_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_header_end(&hdr_buf) {
            break pos;
        }
        if hdr_buf.len() > 64 * 1024 {
            return Err("upstream headers too large".into());
        }
    };

    let status_code = parse_status_code(&hdr_buf[..hdr_end]);
    if status_code == 0 || status_code >= 500 {
        return Err(format!("upstream HTTP {}", status_code));
    }

    let mut client_hdr = Vec::with_capacity(hdr_end + 192);
    client_hdr.extend_from_slice(&hdr_buf[..hdr_end - 2]);
    client_hdr.extend_from_slice(format!("X-Lucy-Routed-Backend: {}\r\n", backend_addr).as_bytes());
    client_hdr.extend_from_slice(format!("X-Lucy-Route-Reason: {}\r\n", reason.as_str()).as_bytes());
    if let Some(ph) = prefix_hash {
        client_hdr.extend_from_slice(format!("X-Lucy-Prefix-Hash: {:016x}\r\n", ph).as_bytes());
    }
    if let Some(p) = priority {
        client_hdr.extend_from_slice(format!("X-Lucy-Priority: {}\r\n", p).as_bytes());
    }
    if let Some(tc) = thinking {
        let hdr_lower = String::from_utf8_lossy(&hdr_buf[..hdr_end]).to_ascii_lowercase();
        if let Some(ef) = tc.effort {
            if !hdr_lower.contains("x-lucy-reasoning-effort:") {
                client_hdr.extend_from_slice(format!("X-Lucy-Reasoning-Effort: {}\r\n", ef.as_str()).as_bytes());
            }
        }
        if !hdr_lower.contains("x-lucy-think-budget:") {
            if let Some(b) = tc.budget {
                client_hdr.extend_from_slice(format!("X-Lucy-Think-Budget: {}\r\n", b).as_bytes());
            } else if tc.explicit_budget {
                client_hdr.extend_from_slice(b"X-Lucy-Think-Budget: unlimited\r\n");
            }
        }
    }
    client_hdr.extend_from_slice(b"\r\n");

    let _ = client.write_all(&client_hdr);
    if hdr_buf.len() > hdr_end {
        let _ = client.write_all(&hdr_buf[hdr_end..]);
    }
    let _ = client.flush();

    loop {
        match upstream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                if client.write_all(&tmp[..n]).is_err() {
                    break;
                }
                let _ = client.flush();
            }
            Err(_) => break,
        }
    }

    Ok(status_code)
}

fn handle_client(router: Arc<SmartRouter>, mut client: TcpStream) {
    let _ = client.set_nodelay(true);
    let _ = client.set_read_timeout(Some(Duration::from_secs(30)));

    let req = match read_http_request(&mut client) {
        Ok(r) => r,
        Err(_) => return,
    };

    if req.method == "OPTIONS" {
        let _ = crate::compat_api::write_cors_preflight(&mut client);
        return;
    }

    let path_only = req.path.split('?').next().unwrap_or("/");
    if req.method == "GET" && (path_only == "/ui" || (path_only == "/" && crate::compat_api::wants_html(req.header("accept")))) {
        let _ = crate::compat_api::write_html_resp(&mut client, crate::compat_api::PLAYGROUND_HTML);
        return;
    }
    if req.method == "GET" && (path_only == "/health" || path_only == "/") {
        let (ok, body) = router.health_json();
        let status = if ok { "200 OK" } else { "503 Service Unavailable" };
        write_simple_resp(&mut client, status, "application/json", &body);
        return;
    }
    if req.method == "GET" && path_only == "/api/version" {
        let _ = crate::compat_api::write_json_ok(&mut client, crate::compat_api::ollama_version_json());
        return;
    }
    if req.method == "GET" && path_only == "/api/tags" {
        let mut uniq: Vec<(&str, bool)> = Vec::new();
        for b in &router.backends {
            if !uniq.iter().any(|(m, _)| *m == b.model.as_str()) {
                uniq.push((b.model.as_str(), true));
            }
        }
        if uniq.is_empty() { uniq.push(("lucy", true)); }
        let _ = crate::compat_api::write_json_ok(&mut client, &crate::compat_api::ollama_tags_multi_json(&uniq));
        return;
    }
    if req.method == "POST" && path_only == "/api/show" {
        let mname = router.backends.first().map(|b| b.model.as_str()).unwrap_or("lucy");
        let _ = crate::compat_api::write_json_ok(&mut client, &crate::compat_api::ollama_show_json(mname, 16384, true));
        return;
    }
    if req.method == "GET" && path_only == "/v1/models" {
        let body = router.models_json();
        write_simple_resp(&mut client, "200 OK", "application/json", &body);
        return;
    }
    if req.method == "GET" && path_only == "/router/stats" {
        let body = router.stats_json();
        write_simple_resp(&mut client, "200 OK", "application/json", &body);
        return;
    }

    let parsed_json = if !req.body.is_empty() {
        JsonParser { s: &req.body, i: 0 }.parse_val().ok()
    } else {
        None
    };

    let is_chat_path = req.method == "POST" && path_only == "/v1/chat/completions";
    let is_comp_path = req.method == "POST" && path_only == "/v1/completions";
    let thinking = if (is_chat_path || is_comp_path) && parsed_json.is_some() {
        match parse_thinking_controls(
            parsed_json.as_ref().unwrap(),
            req.header("x-lucy-thinking-budget"),
            req.header("x-lucy-reasoning-effort"),
            is_chat_path,
        ) {
            Ok(tc) => Some(tc),
            Err(e) => {
                let err_body = format!(
                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                    json_escape(&e)
                );
                write_simple_resp(&mut client, "400 Bad Request", "application/json", &err_body);
                return;
            }
        }
    } else {
        None
    };

    let req_model = parsed_json.as_ref().and_then(|j| j.get("model")).and_then(|v| v.as_str());
    let session_hdr = req.header("x-lucy-session").or_else(|| req.header("x-session-id"));
    let (prefix_hash, prefix_bytes, has_session) = extract_prefix_info(session_hdr, parsed_json.as_ref());
    let priority = extract_priority(req.header("x-lucy-priority"), parsed_json.as_ref());
    let allow_cross = req.header("x-lucy-allow-cross-model-fallback")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let (candidates, first_reserved) = router.reserve_candidates_with_size(req_model, prefix_hash, prefix_bytes, req.body.len(), has_session, allow_cross);
    let mut pre_guard = first_reserved.map(|i| InflightGuard(&router.backends[i].inflight));
    let connect_timeout = Duration::from_millis(router.cfg.connect_timeout_ms);
    let read_timeout = Duration::from_secs(router.cfg.read_timeout_secs);

    let mut last_err = String::from("no backend candidates");
    for (attempt, (idx, orig_reason)) in candidates.into_iter().enumerate() {
        let reason = if attempt == 0 {
            orig_reason
        } else if orig_reason == RouteReason::CrossModelFailover {
            RouteReason::CrossModelFailover
        } else {
            RouteReason::Failover
        };

        let b = &router.backends[idx];
        let _guard = if attempt == 0 && pre_guard.is_some() {
            pre_guard.take().unwrap()
        } else {
            b.inflight.fetch_add(1, Ordering::AcqRel);
            InflightGuard(&b.inflight)
        };
        b.total_requests.fetch_add(1, Ordering::Relaxed);
        match reason {
            RouteReason::Affinity => { b.affinity_hits.fetch_add(1, Ordering::Relaxed); }
            RouteReason::Spillover => { b.spillovers.fetch_add(1, Ordering::Relaxed); }
            RouteReason::Failover | RouteReason::CrossModelFailover => {
                if attempt > 0 { b.failovers.fetch_add(1, Ordering::Relaxed); }
            }
            _ => {}
        }

        match proxy_attempt(&mut client, &req, &b.addr, reason, prefix_hash, priority, thinking, connect_timeout, read_timeout) {
            Ok(_) => {
                router.mark_success(idx);
                return;
            }
            Err(e) => {
                router.mark_failure(idx);
                last_err = format!("{} ({})", b.addr, e);
            }
        }
    }

    let err_body = format!(
        "{{\"error\":{{\"message\":\"all backends failed: {}\",\"type\":\"service_unavailable\"}}}}",
        json_escape(&last_err)
    );
    write_simple_resp(&mut client, "503 Service Unavailable", "application/json", &err_body);
}

pub fn spawn_router_ephemeral(cfg: RouterConfig) -> Result<(SocketAddr, Arc<SmartRouter>), String> {
    let listener = TcpListener::bind(&cfg.bind).map_err(|e| format!("bind {} failed: {}", cfg.bind, e))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let router = SmartRouter::new(cfg);
    let r_accept = Arc::clone(&router);
    thread::spawn(move || {
        for conn in listener.incoming() {
            if r_accept.shutdown.load(Ordering::Relaxed) { break; }
            if let Ok(stream) = conn {
                let r_conn = Arc::clone(&r_accept);
                thread::spawn(move || handle_client(r_conn, stream));
            }
        }
    });
    Ok((addr, router))
}

pub fn run_smart_router(cfg: RouterConfig) -> Result<(), String> {
    let listener = TcpListener::bind(&cfg.bind).map_err(|e| format!("bind {} failed: {}", cfg.bind, e))?;
    let router = SmartRouter::new(cfg);
    router.probe_all_health();

    eprintln!("[SMART-ROUTER] listening on {} with {} backends", router.cfg.bind, router.backends.len());
    for b in &router.backends {
        eprintln!("  - model={} addr={} healthy={}", b.model, b.addr, b.healthy.load(Ordering::Relaxed));
    }

    let r_health = Arc::clone(&router);
    thread::spawn(move || {
        let interval = Duration::from_millis(r_health.cfg.health_interval_ms.max(500));
        while !r_health.shutdown.load(Ordering::Relaxed) {
            thread::sleep(interval);
            r_health.probe_all_health();
        }
    });

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let r_conn = Arc::clone(&router);
                thread::spawn(move || handle_client(r_conn, stream));
            }
            Err(e) => eprintln!("[SMART-ROUTER] accept err: {}", e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hash_stable_across_multiturn_and_session() {
        let turn1 = br#"{"model":"m","messages":[{"role":"system","content":"You are Lucy."},{"role":"user","content":"Explain KV cache"}]}"#;
        let turn2 = br#"{"model":"m","messages":[{"role":"system","content":"You are Lucy."},{"role":"user","content":"Explain KV cache"},{"role":"assistant","content":"Sure..."},{"role":"user","content":"Follow up"}]}"#;
        let other = br#"{"model":"m","messages":[{"role":"system","content":"You are Lucy."},{"role":"user","content":"Write rust code"}]}"#;
        let j1 = JsonParser { s: turn1, i: 0 }.parse_val().unwrap();
        let j2 = JsonParser { s: turn2, i: 0 }.parse_val().unwrap();
        let j3 = JsonParser { s: other, i: 0 }.parse_val().unwrap();

        let h1 = extract_prefix_hash(None, Some(&j1)).unwrap();
        let h2 = extract_prefix_hash(None, Some(&j2)).unwrap();
        let h3 = extract_prefix_hash(None, Some(&j3)).unwrap();
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let hs1 = extract_prefix_hash(Some("sess-A"), Some(&j1)).unwrap();
        let hs2 = extract_prefix_hash(Some("sess-A"), Some(&j3)).unwrap();
        assert_eq!(hs1, hs2);
    }

    #[test]
    fn hrw_affinity_and_overload_spillover() {
        let cfg = RouterConfig {
            bind: "127.0.0.1:0".into(),
            backends: vec![
                BackendSpec { model: "m35".into(), addr: "127.0.0.1:18090".into() },
                BackendSpec { model: "m35".into(), addr: "127.0.0.1:18091".into() },
            ],
            aliases: vec![("fast".into(), "m35".into())],
            default_model: Some("m35".into()),
            health_interval_ms: 3000,
            connect_timeout_ms: 500,
            read_timeout_secs: 30,
            fail_threshold: 2,
            overload_diff: 3,
        };
        let router = SmartRouter::new(cfg);
        let ph = Some(fnv1a64(b"conv-42"));
        let p1 = router.plan_candidates(Some("fast"), ph, false);
        let p2 = router.plan_candidates(Some("m35"), ph, false);
        assert_eq!(p1[0].0, p2[0].0);
        assert_eq!(p1[0].1, RouteReason::Affinity);

        let primary = p1[0].0;
        router.backends[primary].inflight.store(5, Ordering::Relaxed);
        let p3 = router.plan_candidates(Some("m35"), ph, false);
        assert_ne!(p3[0].0, primary);
        assert_eq!(p3[0].1, RouteReason::Spillover);
    }

    fn spawn_mock_backend(tag: &'static str, sse_mode: bool) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        thread::spawn(move || {
            for conn in listener.incoming().flatten() {
                let mut s = conn;
                if let Ok(req) = read_http_request(&mut s) {
                    if req.path == "/health" {
                        write_simple_resp(&mut s, "200 OK", "application/json", "{\"status\":\"ok\"}");
                    } else if sse_mode {
                        let prio = req.header("x-lucy-priority").unwrap_or("none");
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(format!("data: {{\"backend\":\"{}\",\"prio\":\"{}\"}}\n\n", tag, prio).as_bytes());
                        let _ = s.flush();
                        let _ = s.write_all(b"data: [DONE]\n\n");
                        let _ = s.flush();
                    } else {
                        let prio = req.header("x-lucy-priority").unwrap_or("none");
                        let body = format!("{{\"backend\":\"{}\",\"prio\":\"{}\"}}", tag, prio);
                        write_simple_resp(&mut s, "200 OK", "application/json", &body);
                    }
                }
            }
        });
        addr
    }

    fn http_call(addr: SocketAddr, raw: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn e2e_affinity_priority_failover_and_sse() {
        let b1 = spawn_mock_backend("b1", false);
        let b2 = spawn_mock_backend("b2", false);
        let sse_b = spawn_mock_backend("sse1", true);
        let dead_addr = { TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap() };

        let cfg = RouterConfig {
            bind: "127.0.0.1:0".into(),
            backends: vec![
                BackendSpec { model: "m35".into(), addr: b1.to_string() },
                BackendSpec { model: "m35".into(), addr: b2.to_string() },
                BackendSpec { model: "mfail".into(), addr: dead_addr.to_string() },
                BackendSpec { model: "mfail".into(), addr: b1.to_string() },
                BackendSpec { model: "msse".into(), addr: sse_b.to_string() },
            ],
            aliases: vec![("fast".into(), "m35".into())],
            default_model: Some("m35".into()),
            health_interval_ms: 3000,
            connect_timeout_ms: 400,
            read_timeout_secs: 10,
            fail_threshold: 1,
            overload_diff: 4,
        };
        let (raddr, router) = spawn_router_ephemeral(cfg).unwrap();

        let h = http_call(raddr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(h.contains("200 OK") && h.contains("lucy-smart-router"));
        let m = http_call(raddr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(m.contains("m35") && m.contains("fast"));

        let body = r#"{"model":"fast","priority":25,"messages":[{"role":"user","content":"same prefix hello"}]}"#;
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
        let r1 = http_call(raddr, &req);
        let r2 = http_call(raddr, &req);
        assert!(r1.contains("200 OK") && r1.contains("X-Lucy-Route-Reason: affinity"));
        assert!(r1.contains("\"prio\":\"25\""));
        let routed1 = r1.lines().find(|l| l.starts_with("X-Lucy-Routed-Backend:")).unwrap();
        let routed2 = r2.lines().find(|l| l.starts_with("X-Lucy-Routed-Backend:")).unwrap();
        assert_eq!(routed1, routed2);

        let fbody = r#"{"model":"mfail","messages":[{"role":"user","content":"failover test"}]}"#;
        let freq = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Lucy-Priority: 77\r\nContent-Length: {}\r\n\r\n{}", fbody.len(), fbody);
        let fr = http_call(raddr, &freq);
        assert!(fr.contains("200 OK") && fr.contains("\"backend\":\"b1\"") && fr.contains("\"prio\":\"77\""));

        let sbody = r#"{"model":"msse","stream":true,"messages":[{"role":"user","content":"stream me"}]}"#;
        let sreq = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}", sbody.len(), sbody);
        let sr = http_call(raddr, &sreq);
        assert!(sr.contains("text/event-stream") && sr.contains("data: [DONE]") && sr.contains("sse1"));

        let bad_b = r#"{"model":"m35","thinking_token_budget":-2,"messages":[{"role":"user","content":"hi"}]}"#;
        let bad_req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}", bad_b.len(), bad_b);
        let bad_resp = http_call(raddr, &bad_req);
        assert!(bad_resp.contains("400 Bad Request") && bad_resp.contains("invalid_request_error"));

        let ok_b = r#"{"model":"m35","reasoning_effort":"low","thinking_token_budget":64,"messages":[{"role":"user","content":"hi"}]}"#;
        let ok_req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}", ok_b.len(), ok_b);
        let ok_resp = http_call(raddr, &ok_req);
        assert!(ok_resp.contains("200 OK") && ok_resp.contains("X-Lucy-Reasoning-Effort: low") && ok_resp.contains("X-Lucy-Think-Budget: 64"));

        router.shutdown.store(true, Ordering::Relaxed);
    }

    #[test]
    fn balanced_burst_short_and_long_prefix() {
        let cfg = RouterConfig {
            bind: "127.0.0.1:0".into(),
            backends: vec![
                BackendSpec { model: "m35".into(), addr: "127.0.0.1:18090".into() },
                BackendSpec { model: "m35".into(), addr: "127.0.0.1:18091".into() },
            ],
            aliases: vec![],
            default_model: Some("m35".into()),
            health_interval_ms: 3000,
            connect_timeout_ms: 500,
            read_timeout_secs: 30,
            fail_threshold: 2,
            overload_diff: 2,
        };
        let router = SmartRouter::new(cfg);
        let ph = Some(fnv1a64(b"shared-system-prompt"));

        let mut guards = Vec::new();
        let mut counts = [0usize; 2];
        for _ in 0..16 {
            let (plan, res) = router.reserve_candidates(Some("m35"), ph, 64, false, false);
            let idx = plan[0].0;
            counts[idx] += 1;
            guards.push(InflightGuard(&router.backends[res.unwrap()].inflight));
        }
        assert_eq!(counts, [8, 8]);
        drop(guards);

        let mut guards2 = Vec::new();
        let mut counts2 = [0usize; 2];
        let mut first_two = Vec::new();
        for step in 0..32 {
            let (plan, res) = router.reserve_candidates(Some("m35"), ph, 1024, false, false);
            let idx = plan[0].0;
            if step < 2 {
                assert_eq!(plan[0].1, RouteReason::Affinity);
                first_two.push(idx);
            }
            counts2[idx] += 1;
            guards2.push(InflightGuard(&router.backends[res.unwrap()].inflight));
        }
        assert_eq!(first_two[0], first_two[1]);
        assert_eq!(counts2, [16, 16]);
        drop(guards2);
    }

    #[test]
    fn test_kv_pressure_avoids_oom_and_preserves_affinity() {
        let cfg = RouterConfig {
            bind: "127.0.0.1:0".into(),
            backends: vec![
                BackendSpec { model: "m5".into(), addr: "127.0.0.1:18089".into() },
                BackendSpec { model: "m5".into(), addr: "127.0.0.1:18092".into() },
            ],
            aliases: vec![],
            default_model: Some("m5".into()),
            health_interval_ms: 3000,
            connect_timeout_ms: 1000,
            read_timeout_secs: 60,
            fail_threshold: 2,
            overload_diff: 2,
        };
        let r = SmartRouter::new(cfg);
        // Island 0: 75% KV used (250/1000 free), 2 inflight; Island 1: 5% KV used (950/1000 free), 4 inflight
        r.backends[0].kv_total_blocks.store(1000, Ordering::Relaxed);
        r.backends[0].kv_free_blocks.store(250, Ordering::Relaxed);
        r.backends[0].inflight.store(2, Ordering::Relaxed);
        r.backends[1].kv_total_blocks.store(1000, Ordering::Relaxed);
        r.backends[1].kv_free_blocks.store(950, Ordering::Relaxed);
        r.backends[1].inflight.store(4, Ordering::Relaxed);
        // Large 48K-token (~192KB text -> 750 blocks -> proj_kv=1.50 on island 0!) must spill over to island 1!
        let plan = r.plan_candidates_ex(Some("m5"), Some(0x1234), 192 * 1024, true, false);
        assert_eq!(plan[0].0, 1, "must avoid KV OOM on island 0");
        // When both islands have plenty of KV headroom (10% vs 10%), HRW prefix affinity is preserved
        r.backends[0].kv_free_blocks.store(900, Ordering::Relaxed);
        r.backends[1].kv_free_blocks.store(900, Ordering::Relaxed);
        r.backends[0].inflight.store(1, Ordering::Relaxed);
        r.backends[1].inflight.store(1, Ordering::Relaxed);
        let plan2 = r.plan_candidates_ex(Some("m5"), Some(0xABCD), 4096, true, false);
        assert_eq!(plan2[0].1, RouteReason::Affinity);
        // P2-1: short session id (8B) with huge 192KB request body must still avoid OOM on island 0
        r.backends[0].kv_free_blocks.store(250, Ordering::Relaxed);
        r.backends[1].kv_free_blocks.store(950, Ordering::Relaxed);
        let plan3 = r.plan_candidates_with_size(Some("m5"), Some(0x1234), 8, 192 * 1024, true, false);
        assert_eq!(plan3[0].0, 1, "short session id with huge body must spill over");
        // P2-2: truncated HTTP/1.1 200 or truncated JSON must fail probe
        let ln = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = ln.local_addr().unwrap().to_string();
        let t = thread::spawn(move || {
            if let Ok((mut s, _)) = ln.accept() {
                let mut buf = [0u8; 256];
                let _ = s.read(&mut buf);
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 40\r\n\r\n{\"status\":\"ok\"");
            }
        });
        assert!(probe_backend_health(&addr, Duration::from_millis(500)).is_none());
        let _ = t.join();
    }
}
