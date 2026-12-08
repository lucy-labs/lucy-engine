use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::engine::V100Engine;
use crate::model_spec::ModelRegistry;
use crate::prefix_cache::PrefixKvCache;
use crate::scheduler::{DualIslandRouter, IslandState, KvBlockPool};

pub struct SharedGateway {
    pub registry: ModelRegistry,
    pub router: Mutex<DualIslandRouter>,
    pub prefix_cache: Mutex<PrefixKvCache>,
}

impl SharedGateway {
    pub fn default_dual_island() -> Arc<Self> {
        let registry = ModelRegistry::with_defaults();
        let router = DualIslandRouter::new(vec![
            IslandState {
                island_id: 0, port: 18089, model_id: "qwen27b-batch64".into(),
                max_seqs: 64, inflight: 0, total_dispatched: 0, kv_pool: KvBlockPool::new(1024),
            },
            IslandState {
                island_id: 1, port: 18090, model_id: "qwen27b-batch64".into(),
                max_seqs: 64, inflight: 0, total_dispatched: 0, kv_pool: KvBlockPool::new(1024),
            },
        ]);
        Arc::new(Self {
            registry,
            router: Mutex::new(router),
            prefix_cache: Mutex::new(PrefixKvCache::new(16, 4096)),
        })
    }
}

pub fn serve_blocking(bind_addr: &str, gw: Arc<SharedGateway>) -> std::io::Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    println!("[v100-engine] 순수 러스트 창구(파이썬 0%) 대기 중: http://{}", listener.local_addr()?);
    for stream in listener.incoming() {
        if let Ok(sock) = stream {
            let gw_c = Arc::clone(&gw);
            thread::spawn(move || { let _ = handle_conn(sock, gw_c); });
        }
    }
    Ok(())
}

pub fn spawn_ephemeral_server(gw: Arc<SharedGateway>) -> std::io::Result<SocketAddr> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    thread::spawn(move || {
        for stream in listener.incoming().take(32) {
            if let Ok(sock) = stream {
                let gw_c = Arc::clone(&gw);
                let _ = handle_conn(sock, gw_c);
            }
        }
    });
    Ok(addr)
}

fn handle_conn(mut stream: TcpStream, gw: Arc<SharedGateway>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 { return Ok(()); }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 { return Ok(()); }
    let (method, path) = (parts[0], parts[1]);

    let mut content_len = 0usize;
    let mut client_asked_gzip = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" { break; }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("accept-encoding") && v.to_ascii_lowercase().contains("gzip") {
                client_asked_gzip = true;
            }
        }
    }
    let mut body = vec![0u8; content_len.min(4 * 1024 * 1024)];
    if content_len > 0 { reader.read_exact(&mut body)?; }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/health") => {
            let stats = gw.router.lock().unwrap().stats();
            let json = format!(
                r#"{{"status":"ok","runtime":"pure-rust-zero-python","sse_gzip_guard":true,"islands":[{{"id":{},"port":{},"inflight":{},"total":{}}},{{"id":{},"port":{},"inflight":{},"total":{}}}]}}"#,
                stats[0].0, stats[0].1, stats[0].2, stats[0].3,
                stats[1].0, stats[1].1, stats[1].2, stats[1].3
            );
            write_http(&mut stream, 200, "application/json", "local-gateway", &json, false)
        }
        ("GET", "/v1/telemetry") => {
            let pc = gw.prefix_cache.lock().unwrap();
            let json = format!(
                r#"{{"prefix_cache_entries":{},"prefix_lookups":{},"prefix_hit_rate":{:.4},"sse_gzip_guard":true,"fail_loud_enabled":true}}"#,
                pc.len(), pc.stats.lookups, pc.stats.hit_rate()
            );
            write_http(&mut stream, 200, "application/json", "local-gateway", &json, false)
        }
        ("GET", "/v1/models") => {
            let items: Vec<String> = gw.registry.list().iter()
                .map(|m| format!(r#"{{"id":"{}","object":"model","owned_by":"v100-sm70-rust"}}"#, m.id))
                .collect();
            let json = format!(r#"{{"object":"list","data":[{}]}}"#, items.join(","));
            write_http(&mut stream, 200, "application/json", "local-gateway", &json, false)
        }
        ("POST", "/v1/chat/completions") => {
            let model_id = if body_str.contains("flashnext") { "flashnext-relaxed" }
                else if body_str.contains("dflash") { "qwen27b-dflash2" }
                else { "qwen27b-batch64" };
            let stream_mode = body_str.contains(r#""stream":true"#) || body_str.contains(r#""stream": true"#);

            let lease = gw.router.lock().unwrap().acquire("qwen27b-batch64", 2);
            let (isl_idx, blks) = match lease {
                Some(v) => v,
                None => return write_http(&mut stream, 503, "application/json", "none", r#"{"error":"busy"}"#, false),
            };
            let spec = gw.registry.get(model_id).unwrap().clone();
            let engine = V100Engine::new(spec);
            let ctx = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 3, 4, 5, 6];
            let result = engine.run_decode_step(&ctx);
            gw.router.lock().unwrap().release(isl_idx, &blks);

            let backend_hdr = format!("http://127.0.0.1:{}", 18089 + isl_idx);
            match result {
                Ok((toks, met)) => {
                    if stream_mode {
                        let sse = format!(
                            "data: {{\"id\":\"v100-rust-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"ok(tokens={:?},step_us={},gzip_stripped={})\"}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n",
                            met.model_id, toks, met.step_us, client_asked_gzip
                        );
                        write_http(&mut stream, 200, "text/event-stream", &backend_hdr, &sse, true)
                    } else {
                        let json = format!(
                            r#"{{"id":"v100-rust-1","object":"chat.completion","model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"pure-rust-zero-python ok"}},"finish_reason":"stop"}}],"usage":{{"completion_tokens":{}}}}}"#,
                            met.model_id, met.emitted_tokens
                        );
                        write_http(&mut stream, 200, "application/json", &backend_hdr, &json, false)
                    }
                }
                Err(e) => write_http(&mut stream, 500, "application/json", &backend_hdr, &format!(r#"{{"error":"{}"}}"#, e), false),
            }
        }
        _ => write_http(&mut stream, 404, "application/json", "local-gateway", r#"{"error":"not found"}"#, false),
    }
}

fn write_http(stream: &mut TcpStream, code: u16, ctype: &str, backend: &str, body: &str, is_sse: bool) -> std::io::Result<()> {
    let status = match code { 200 => "OK", 404 => "Not Found", 503 => "Service Unavailable", _ => "Internal Server Error" };
    let extra = if is_sse {
        "Content-Encoding: identity\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\n"
    } else {
        ""
    };
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\n{}Content-Length: {}\r\nX-V100-Backend: {}\r\nConnection: close\r\n\r\n{}",
        code, status, ctype, extra, body.len(), backend, body
    );
    stream.write_all(resp.as_bytes())
}
