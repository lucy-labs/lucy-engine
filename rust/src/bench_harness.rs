//! One-Command Reproducible Benchmark Harness (`lucy-engine bench`, Report #112).
//! Computes speed (`tok/s`, `TTFT`, `ITL P50/P95/P99`), resource (`Peak VRAM`, `Avg Watts`,
//! `J/tok`), and accuracy (`KL-Divergence`, `delta_ppl_pct`), emitting JSON + Markdown table.
//!
//! Pure Rust stdlib only (zero external crates).

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::serve_http::{json_escape, JsonParser};

#[derive(Debug, Clone)]
pub struct BenchMetrics {
    pub label: String,
    pub concurrency: usize,
    pub succeeded_requests: usize,
    pub failed_requests: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub wall_ms: f64,
    pub tok_per_sec: f64,
    pub ttft_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub peak_vram_gb: f64,
    pub avg_watts: f64,
    pub j_per_tok: f64,
    pub kl_divergence: Option<f64>,
    pub delta_ppl_pct: Option<f64>,
}

/// Nearest-rank / linear-interpolated percentile on a non-empty slice.
pub fn percentile_ms(samples: &[f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut v = samples.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let qc = q.clamp(0.0, 1.0);
    let idx = qc * ((v.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        v[lo]
    } else {
        let frac = idx - (lo as f64);
        v[lo] * (1.0 - frac) + v[hi] * frac
    }
}

/// Exact KL(P || Q) between two probability distributions (natural log).
pub fn kl_divergence(p_ref: &[f64], q_test: &[f64]) -> f64 {
    if p_ref.len() != q_test.len() || p_ref.is_empty() {
        return f64::NAN;
    }
    let mut kl = 0.0f64;
    for i in 0..p_ref.len() {
        let p = p_ref[i];
        let q = q_test[i].max(1e-30);
        if p > 1e-30 {
            kl += p * (p / q).ln();
        }
    }
    kl.max(0.0)
}

/// Percentage change in perplexity: `(ppl_test - ppl_ref) / ppl_ref * 100.0`.
pub fn delta_ppl_pct(ppl_ref: f64, ppl_test: f64) -> f64 {
    if ppl_ref <= 0.0 { 0.0 } else { ((ppl_test - ppl_ref) / ppl_ref) * 100.0 }
}

/// Energy efficiency in Joules per generated token: `avg_watts / tok_per_sec`.
pub fn joules_per_tok(avg_watts: f64, tok_per_sec: f64) -> f64 {
    if tok_per_sec <= 0.0 { 0.0 } else { avg_watts / tok_per_sec }
}

impl BenchMetrics {
    pub fn to_json(&self) -> String {
        let kl_s = self.kl_divergence.map(|v| format!("{:.6e}", v)).unwrap_or_else(|| "null".to_string());
        let ppl_s = self.delta_ppl_pct.map(|v| format!("{:.4}", v)).unwrap_or_else(|| "null".to_string());
        format!(
            r#"{{"label":"{}","concurrency":{},"succeeded_requests":{},"failed_requests":{},"prompt_tokens":{},"completion_tokens":{},"wall_ms":{:.2},"tok_per_sec":{:.2},"ttft_ms":{:.2},"itl_p50_ms":{:.2},"itl_p95_ms":{:.2},"itl_p99_ms":{:.2},"peak_vram_gb":{:.2},"avg_watts":{:.1},"j_per_tok":{:.4},"kl_divergence":{},"delta_ppl_pct":{}}}"#,
            json_escape(&self.label),
            self.concurrency,
            self.succeeded_requests,
            self.failed_requests,
            self.prompt_tokens,
            self.completion_tokens,
            self.wall_ms,
            self.tok_per_sec,
            self.ttft_ms,
            self.itl_p50_ms,
            self.itl_p95_ms,
            self.itl_p99_ms,
            self.peak_vram_gb,
            self.avg_watts,
            self.j_per_tok,
            kl_s,
            ppl_s
        )
    }
}

pub fn format_markdown_table(rows: &[BenchMetrics]) -> String {
    let mut out = String::new();
    out.push_str("| Label | C | tok/s | TTFT (ms) | ITL P50/P95/P99 (ms) | Peak VRAM (GB) | Watts | J/tok | KL | dPPL % |\n");
    out.push_str("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|\n");
    for r in rows {
        let kl = r.kl_divergence.map(|v| format!("{:.2e}", v)).unwrap_or_else(|| "-".into());
        let dp = r.delta_ppl_pct.map(|v| format!("{:+.3}%", v)).unwrap_or_else(|| "-".into());
        out.push_str(&format!(
            "| {} | {} | {:.2} | {:.1} | {:.2} / {:.2} / {:.2} | {:.2} | {:.1} | {:.3} | {} | {} |\n",
            r.label, r.concurrency, r.tok_per_sec, r.ttft_ms,
            r.itl_p50_ms, r.itl_p95_ms, r.itl_p99_ms,
            r.peak_vram_gb, r.avg_watts, r.j_per_tok, kl, dp
        ));
    }
    out
}

fn parse_http_url(url: &str) -> Result<(String, String), String> {
    let stripped = url.strip_prefix("http://").unwrap_or(url);
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/v1/chat/completions"),
    };
    let norm_path = if path == "/" || path.is_empty() { "/v1/chat/completions" } else { path };
    Ok((host_port.to_string(), norm_path.to_string()))
}

fn run_single_sse_request(
    host_port: &str,
    path: &str,
    model: &str,
    prompt: &str,
    max_tokens: usize,
) -> Result<(f64, Vec<f64>, usize, usize), String> {
    let mut stream = TcpStream::connect(host_port).map_err(|e| format!("connect {}: {}", host_port, e))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let body = format!(
        r#"{{"model":"{}","messages":[{{"role":"user","content":"{}"}}],"max_tokens":{},"temperature":0.0,"stream":true,"stream_options":{{"include_usage":true}}}}"#,
        json_escape(model), json_escape(prompt), max_tokens
    );
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        path, host_port, body.len(), body
    );
    let t0 = Instant::now();
    stream.write_all(req.as_bytes()).map_err(|e| format!("write: {}", e))?;
    stream.flush().map_err(|e| format!("flush: {}", e))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let sn = reader.read_line(&mut status_line).map_err(|e| format!("read status: {}", e))?;
    if sn == 0 {
        return Err("empty HTTP response".to_string());
    }
    let st_trim = status_line.trim();
    let ok_200 = st_trim.starts_with("HTTP/1.1 200 ")
        || st_trim == "HTTP/1.1 200"
        || st_trim.starts_with("HTTP/1.0 200 ")
        || st_trim == "HTTP/1.0 200";
    if !ok_200 {
        return Err(format!("HTTP error status: {}", st_trim));
    }
    let mut line = String::new();
    let mut got_hdr_end = false;
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("read hdr: {}", e))?;
        if n == 0 { break; }
        if line == "\r\n" || line == "\n" {
            got_hdr_end = true;
            break;
        }
    }
    if !got_hdr_end {
        return Err("truncated HTTP headers".to_string());
    }
    let mut ttft_ms = 0.0f64;
    let mut prev_t: Option<Instant> = None;
    let mut itls = Vec::new();
    let mut p_toks = 0usize;
    let mut usage_c_toks: Option<usize> = None;
    let mut delta_chunks = 0usize;
    let mut saw_done = false;
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("read sse: {}", e))?;
        if n == 0 { break; }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(ev) = trimmed.strip_prefix("event:") {
            if ev.trim().eq_ignore_ascii_case("error") {
                return Err("SSE event: error".to_string());
            }
            continue;
        }
        let data = match trimmed.strip_prefix("data:") {
            Some(d) => d.trim(),
            None => {
                if trimmed.starts_with('{') {
                    if let Ok(js) = JsonParser::parse(trimmed) {
                        if js.get("error").is_some() {
                            return Err(format!("JSON error response: {}", trimmed));
                        }
                    }
                }
                continue;
            }
        };
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        let js = JsonParser::parse(data).map_err(|e| format!("invalid SSE JSON: {}", e))?;
        if js.get("error").is_some() {
            return Err(format!("SSE error payload: {}", data));
        }
        if let Some(u) = js.get("usage") {
            if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_f64()) { p_toks = pt as usize; }
            if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_f64()) { usage_c_toks = Some(ct as usize); }
        }
        let has_delta = js.get("choices")
            .and_then(|v| v.as_arr())
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"))
            .map(|d| d.get("content").and_then(|v| v.as_str()).map(|s| !s.is_empty()).unwrap_or(false)
                  || d.get("reasoning_content").and_then(|v| v.as_str()).map(|s| !s.is_empty()).unwrap_or(false))
            .unwrap_or(false);
        if has_delta {
            let now = Instant::now();
            if prev_t.is_none() {
                ttft_ms = now.duration_since(t0).as_secs_f64() * 1000.0;
            } else if let Some(pt) = prev_t {
                itls.push(now.duration_since(pt).as_secs_f64() * 1000.0);
            }
            prev_t = Some(now);
            delta_chunks += 1;
        }
    }
    if !saw_done {
        return Err("truncated SSE stream before [DONE]".to_string());
    }
    let c_toks = usage_c_toks.unwrap_or(delta_chunks);
    Ok((ttft_ms, itls, p_toks, c_toks))
}

fn query_nvidia_smi_vram_watts() -> (f64, f64) {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used,power.draw", "--format=csv,noheader,nounits"])
        .output();
    let Ok(o) = out else { return (0.0, 0.0); };
    if !o.status.success() { return (0.0, 0.0); }
    let txt = String::from_utf8_lossy(&o.stdout);
    let mut vram_mib = 0.0f64;
    let mut watts = 0.0f64;
    for line in txt.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() >= 2 {
            vram_mib += parts[0].parse::<f64>().unwrap_or(0.0);
            watts += parts[1].parse::<f64>().unwrap_or(0.0);
        }
    }
    (vram_mib / 1024.0, watts)
}

/// CLI entry point for `lucy-engine bench [--url <http://...>] [--model <name>] [--concurrency 1,4] [--max-tokens 64] [--selftest]`.
pub fn run_bench_cli(args: &[String]) -> Result<String, String> {
    if args.iter().any(|a| a == "--selftest") {
        let p = [0.55, 0.25, 0.12, 0.08];
        let q = [0.546, 0.254, 0.121, 0.079];
        let kl = kl_divergence(&p, &q);
        let dp = delta_ppl_pct(7.08, 7.09);
        let itls = [7.1, 7.23, 7.3, 7.5, 7.98, 13.98];
        let m = BenchMetrics {
            label: "selftest-deterministic".into(),
            concurrency: 1,
            succeeded_requests: 1,
            failed_requests: 0,
            prompt_tokens: 512,
            completion_tokens: 128,
            wall_ms: 920.0,
            tok_per_sec: 139.13,
            ttft_ms: 28.4,
            itl_p50_ms: percentile_ms(&itls, 0.50),
            itl_p95_ms: percentile_ms(&itls, 0.95),
            itl_p99_ms: percentile_ms(&itls, 0.99),
            peak_vram_gb: 14.2,
            avg_watts: 65.2,
            j_per_tok: joules_per_tok(65.2, 139.13),
            kl_divergence: Some(kl),
            delta_ppl_pct: Some(dp),
        };
        return Ok(format!("{}\n{}\n", format_markdown_table(&[m.clone()]), m.to_json()));
    }

    let mut url = "http://127.0.0.1:18088/v1/chat/completions".to_string();
    let mut model = "auto".to_string();
    let mut concurrencies = vec![1usize];
    let mut max_tokens = 64usize;
    let mut prompt = "Explain paged KV cache and continuous batching in 4 concise bullet points.".to_string();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--url" if i + 1 < args.len() => { url = args[i + 1].clone(); i += 2; }
            "--model" if i + 1 < args.len() => { model = args[i + 1].clone(); i += 2; }
            "--concurrency" | "-c" if i + 1 < args.len() => {
                concurrencies = args[i + 1].split(',').filter_map(|s| s.trim().parse::<usize>().ok()).filter(|&n| n > 0).collect();
                if concurrencies.is_empty() { concurrencies.push(1); }
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(64).max(1); i += 2; }
            "--prompt" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
            _ => { i += 1; }
        }
    }
    let (host_port, path) = parse_http_url(&url)?;
    let mut results = Vec::new();
    for &conc in &concurrencies {
        let hp = Arc::new(host_port.clone());
        let pa = Arc::new(path.clone());
        let mo = Arc::new(model.clone());
        let pr = Arc::new(prompt.clone());
        let stop_mon = Arc::new(AtomicBool::new(false));
        let stop_mon_c = Arc::clone(&stop_mon);
        let mon_h = thread::spawn(move || -> (f64, f64) {
            let mut peak_vram = 0.0f64;
            let mut w_sum = 0.0f64;
            let mut w_cnt = 0usize;
            loop {
                let (v, w) = query_nvidia_smi_vram_watts();
                if v > peak_vram { peak_vram = v; }
                if w > 0.0 { w_sum += w; w_cnt += 1; }
                if stop_mon_c.load(Ordering::Acquire) { break; }
                thread::sleep(Duration::from_millis(200));
            }
            let avg_w = if w_cnt > 0 { w_sum / (w_cnt as f64) } else { 0.0 };
            (peak_vram, avg_w)
        });
        let t_wall = Instant::now();
        let mut handles = Vec::with_capacity(conc);
        for _ in 0..conc {
            let (hp, pa, mo, pr) = (Arc::clone(&hp), Arc::clone(&pa), Arc::clone(&mo), Arc::clone(&pr));
            handles.push(thread::spawn(move || run_single_sse_request(&hp, &pa, &mo, &pr, max_tokens)));
        }
        let mut all_itls = Vec::new();
        let mut ttft_sum = 0.0f64;
        let mut p_sum = 0usize;
        let mut c_sum = 0usize;
        let mut ok_cnt = 0usize;
        let mut fail_cnt = 0usize;
        let mut first_err: Option<String> = None;
        for h in handles {
            match h.join() {
                Ok(Ok((ttft, itls, pt, ct))) => {
                    ttft_sum += ttft;
                    all_itls.extend(itls);
                    p_sum += pt;
                    c_sum += ct;
                    ok_cnt += 1;
                }
                Ok(Err(e)) => {
                    fail_cnt += 1;
                    if first_err.is_none() { first_err = Some(e); }
                }
                Err(_) => {
                    fail_cnt += 1;
                    if first_err.is_none() { first_err = Some("bench worker panicked".to_string()); }
                }
            }
        }
        let wall_s = t_wall.elapsed().as_secs_f64().max(1e-6);
        stop_mon.store(true, Ordering::Release);
        let (vram_gb, watts) = mon_h.join().unwrap_or((0.0, 0.0));
        if ok_cnt == 0 {
            return Err(first_err.unwrap_or_else(|| "all bench requests failed".to_string()));
        }
        let tok_s = c_sum as f64 / wall_s;
        results.push(BenchMetrics {
            label: format!("{}@C{}", model, conc),
            concurrency: conc,
            succeeded_requests: ok_cnt,
            failed_requests: fail_cnt,
            prompt_tokens: p_sum,
            completion_tokens: c_sum,
            wall_ms: wall_s * 1000.0,
            tok_per_sec: tok_s,
            ttft_ms: if ok_cnt > 0 { ttft_sum / ok_cnt as f64 } else { 0.0 },
            itl_p50_ms: percentile_ms(&all_itls, 0.50),
            itl_p95_ms: percentile_ms(&all_itls, 0.95),
            itl_p99_ms: percentile_ms(&all_itls, 0.99),
            peak_vram_gb: vram_gb,
            avg_watts: watts,
            j_per_tok: joules_per_tok(watts, tok_s),
            kl_divergence: None,
            delta_ppl_pct: None,
        });
    }
    let md = format_markdown_table(&results);
    let js_arr: Vec<String> = results.iter().map(|r| r.to_json()).collect();
    Ok(format!("{}\n[{}]\n", md, js_arr.join(",")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bench_metrics_math_and_formats() {
        let p = [0.50, 0.30, 0.15, 0.05];
        let q = [0.495, 0.305, 0.151, 0.049];
        let kl = kl_divergence(&p, &q);
        assert!(kl > 0.0 && kl < 0.005, "kl={}", kl);
        let dp = delta_ppl_pct(7.08, 7.09);
        assert!((dp - 0.14124).abs() < 0.01, "dp={}", dp);
        assert!((joules_per_tok(65.2, 139.13) - 0.4686).abs() < 0.002);
        let out = run_bench_cli(&["--selftest".into()]).unwrap();
        assert!(out.contains("| Label |") && out.contains("\"j_per_tok\""));
        // P3-3: mismatched KL length returns NaN instead of truncating
        assert!(kl_divergence(&[0.5, 0.5], &[1.0]).is_nan());
        // P2-5: HTTP 500, SSE error, and truncated SSE without [DONE] must all return Err
        for raw_resp in [
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 2\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"error\":\"boom\"}\n\n",
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
        ] {
            let ln = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = ln.local_addr().unwrap().to_string();
            let resp_s = raw_resp.to_string();
            let th = thread::spawn(move || {
                if let Ok((mut st, _)) = ln.accept() {
                    let mut buf = [0u8; 512];
                    let _ = std::io::Read::read(&mut st, &mut buf);
                    let _ = st.write_all(resp_s.as_bytes());
                }
            });
            assert!(run_single_sse_request(&addr, "/v1/chat/completions", "m", "hi", 4).is_err());
            let _ = th.join();
        }
    }
}
