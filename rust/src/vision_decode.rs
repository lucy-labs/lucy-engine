//! Safe bounded image decoder (data URI / base64 / local / optional HTTP) for Lucy Engine vision towers.

use std::io::{Read, Write};
use std::process::{Command, Stdio};

#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub h: usize,
    pub w: usize,
    pub rgb: Vec<u8>,
}

const VISION_MAX_SOURCE_BYTES: usize = 12 * 1024 * 1024;
const VISION_MAX_PIXELS: usize = 16_000_000;
const VISION_MAX_DIM: usize = 8192;
const VISION_MAX_RGB_OUT_BYTES: usize = 8 + VISION_MAX_PIXELS * 3;
const VISION_DECODE_TIMEOUT_SECS: u64 = 10;

fn vision_allow_remote_url_from_env() -> bool {
    std::env::var("LUCY_VISION_ALLOW_REMOTE_URL")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

fn decode_image_source_impl(source: &str, allow_local: bool, allow_remote: bool) -> Result<DecodedImage, String> {
    let src = source.trim();
    if src.is_empty() {
        return Err("empty image source".into());
    }
    if src.len() > VISION_MAX_SOURCE_BYTES {
        return Err(format!("image source too large ({} > {} bytes)", src.len(), VISION_MAX_SOURCE_BYTES));
    }
    let low = src.as_bytes();
    let starts_ci = |pfx: &str| -> bool {
        src.len() >= pfx.len() && src.is_char_boundary(pfx.len()) && src[..pfx.len()].eq_ignore_ascii_case(pfx)
    };
    let is_local_path = starts_ci("file://") || low[0] == b'/' || low[0] == 92u8 || low[0] == b'~';
    if is_local_path {
        if !allow_local {
            return Err("local file image sources are disabled over HTTP".into());
        }
    } else if starts_ci("http://") || starts_ci("https://") {
        if !allow_remote {
            return Err("remote http(s) image URLs are disabled by default; send data:image/...;base64, or set LUCY_VISION_ALLOW_REMOTE_URL=1".into());
        }
    } else if starts_ci("data:") {
        let comma = src.find(',').ok_or_else(|| "malformed data URL (missing comma)".to_string())?;
        let meta = src[..comma].to_ascii_lowercase();
        if !meta.starts_with("data:image/") || !meta.contains(";base64") {
            return Err("only data:image/...;base64, URLs are supported".into());
        }
    } else {
        return Err("unsupported image source scheme (expected data:image/...;base64,)".into());
    }

    let py = r#"
import sys, io, os, base64, struct, socket, ssl, ipaddress, urllib.parse, http.client
from PIL import Image, ImageOps

MAX_RAW = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_DIM = 8192
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

allow_local = (sys.argv[1] == '1')
allow_remote = (sys.argv[2] == '1')
src = sys.stdin.read().strip()

def _is_public_ip(addr):
    ip = ipaddress.ip_address(addr)
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )

low = src.lower()
if low.startswith('data:image/'):
    comma = src.find(',')
    if comma < 0 or ';base64' not in low[:comma]:
        raise ValueError('bad data:image base64 url')
    b64 = ''.join(src[comma+1:].split())
    raw = base64.b64decode(b64, validate=True)
    if len(raw) > MAX_RAW:
        raise ValueError('decoded image exceeds 8 MiB limit')
elif low.startswith('http://') or low.startswith('https://'):
    if not allow_remote:
        raise ValueError('remote http(s) URL disabled')
    u = urllib.parse.urlparse(src)
    if u.scheme not in ('http', 'https') or not u.hostname:
        raise ValueError('invalid remote URL')
    port = u.port or (443 if u.scheme == 'https' else 80)
    if port < 1 or port > 65535:
        raise ValueError('invalid remote port')
    infos = socket.getaddrinfo(u.hostname, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError('DNS resolution returned no addresses')
    pinned = []
    for fam, _st, _pr, _cn, sa in infos:
        if not _is_public_ip(sa[0]):
            raise ValueError('blocked non-public IP address')
        pinned.append((fam, sa))
    target = u.path or '/'
    if u.query:
        target += '?' + u.query
    host_hdr = f'[{u.hostname}]' if ':' in u.hostname else u.hostname
    if (u.scheme == 'http' and port != 80) or (u.scheme == 'https' and port != 443):
        host_hdr = f'{host_hdr}:{port}'
    raw_sock = None
    last_err = None
    for fam, sa in pinned:
        s = None
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.settimeout(8.0)
            s.connect(sa)
            if u.scheme == 'https':
                ctx = ssl.create_default_context()
                s = ctx.wrap_socket(s, server_hostname=u.hostname)
            raw_sock = s
            break
        except Exception as e:
            last_err = e
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
    if raw_sock is None:
        raise ValueError(f'remote connect failed: {last_err}')
    conn = http.client.HTTPConnection(u.hostname, port, timeout=8.0)
    conn.sock = raw_sock
    try:
        conn.request('GET', target, headers={'Host': host_hdr, 'User-Agent': 'LucyEngine/1.5', 'Connection': 'close'})
        resp = conn.getresponse()
        if 300 <= resp.status < 400:
            raise ValueError(f'HTTP redirect ({resp.status}) disabled for vision URLs')
        if resp.status != 200:
            raise ValueError(f'remote HTTP status {resp.status}')
        raw = resp.read(MAX_RAW + 1)
    finally:
        conn.close()
    if len(raw) > MAX_RAW:
        raise ValueError('remote image exceeds 8 MiB limit')
elif allow_local and (low.startswith('file://') or (src[:1] in ('/', chr(92), '~') and len(src) < 1024)):
    path = src[7:] if low.startswith('file://') else os.path.expanduser(src)
    st = os.stat(path)
    if not os.path.isfile(path):
        raise ValueError('local image source must be a regular file')
    if st.st_size > MAX_RAW:
        raise ValueError('local image file exceeds 8 MiB limit')
    with open(path, 'rb') as f:
        raw = f.read(MAX_RAW + 1)
    if len(raw) > MAX_RAW:
        raise ValueError('local image exceeds 8 MiB limit')
else:
    raise ValueError('disallowed image source')

im = Image.open(io.BytesIO(raw))
w0, h0 = im.size
if w0 <= 0 or h0 <= 0 or w0 > MAX_DIM or h0 > MAX_DIM or (w0 * h0) > MAX_PIXELS:
    raise ValueError(f'image dimensions {w0}x{h0} exceed safety cap')
im = ImageOps.exif_transpose(im)
if im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info):
    rgba = im.convert('RGBA')
    bg = Image.new('RGB', rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    im = bg
else:
    im = im.convert('RGB')
w, h = im.size
if w <= 0 or h <= 0 or w > MAX_DIM or h > MAX_DIM or (w * h) > MAX_PIXELS:
    raise ValueError(f'decoded dimensions {w}x{h} exceed safety cap')
sys.stdout.buffer.write(struct.pack('<II', w, h))
sys.stdout.buffer.write(im.tobytes())
"#;
    let mut child = Command::new("/usr/bin/python3")
        .args(["-c", py, if allow_local { "1" } else { "0" }, if allow_remote { "1" } else { "0" }])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn python3 PIL failed: {}", e))?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(VISION_DECODE_TIMEOUT_SECS);
    let mut stdout_pipe = child.stdout.take().ok_or_else(|| "python3 stdout pipe missing".to_string())?;
    let mut stderr_pipe = child.stderr.take().ok_or_else(|| "python3 stderr pipe missing".to_string())?;
    let out_exceeded = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let out_exc_c = std::sync::Arc::clone(&out_exceeded);
    let stdout_thr = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 16384];
        loop {
            match stdout_pipe.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => {
                    if buf.len().saturating_add(n) > VISION_MAX_RGB_OUT_BYTES {
                        out_exc_c.store(true, std::sync::atomic::Ordering::Release);
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        buf
    });
    let stderr_thr = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            match stderr_pipe.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => {
                    if buf.len() < 16384 {
                        let take = n.min(16384 - buf.len());
                        buf.extend_from_slice(&tmp[..take]);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        buf
    });
    let src_owned = src.to_string();
    let stdin_thr = child.stdin.take().map(|mut stdin| {
        std::thread::spawn(move || {
            let _ = stdin.write_all(src_owned.as_bytes());
            drop(stdin);
        })
    });
    let status = loop {
        if out_exceeded.load(std::sync::atomic::Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(t) = stdin_thr { let _ = t.join(); }
            let _ = stdout_thr.join();
            let _ = stderr_thr.join();
            return Err("PIL decode stdout exceeded safety cap".into());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(t) = stdin_thr { let _ = t.join(); }
                    let _ = stdout_thr.join();
                    let _ = stderr_thr.join();
                    return Err(format!("PIL image decode timed out after {}s", VISION_DECODE_TIMEOUT_SECS));
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(t) = stdin_thr { let _ = t.join(); }
                let _ = stdout_thr.join();
                let _ = stderr_thr.join();
                return Err(format!("wait python3 PIL failed: {}", e));
            }
        }
    };
    if let Some(t) = stdin_thr { let _ = t.join(); }
    let stdout_bytes = stdout_thr.join().unwrap_or_default();
    let stderr_bytes = stderr_thr.join().unwrap_or_default();
    if !status.success() {
        return Err(format!("PIL decode failed: {}", String::from_utf8_lossy(&stderr_bytes).trim()));
    }
    if stdout_bytes.len() < 8 {
        return Err("PIL decode returned truncated header".into());
    }
    let w = u32::from_le_bytes(stdout_bytes[0..4].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(stdout_bytes[4..8].try_into().unwrap()) as usize;
    let expected = h.checked_mul(w).and_then(|p| p.checked_mul(3)).unwrap_or(0);
    if h == 0 || w == 0 || w > VISION_MAX_DIM || h > VISION_MAX_DIM || h.saturating_mul(w) > VISION_MAX_PIXELS || stdout_bytes.len() - 8 != expected {
        return Err(format!("PIL decode bad rgb size: {}x{} -> {} bytes", w, h, stdout_bytes.len().saturating_sub(8)));
    }
    let rgb = stdout_bytes[8..].to_vec();
    Ok(DecodedImage { h, w, rgb })
}

pub fn decode_image_source_to_rgb_http(source: &str) -> Result<DecodedImage, String> {
    decode_image_source_impl(source, false, vision_allow_remote_url_from_env())
}

pub fn decode_image_source_to_rgb_local(source: &str) -> Result<DecodedImage, String> {
    decode_image_source_impl(source, true, true)
}

pub fn decode_image_source_to_rgb(source: &str) -> Result<(usize, usize, Vec<u8>), String> {
    let img = decode_image_source_to_rgb_http(source)?;
    Ok((img.h, img.w, img.rgb))
}

pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return if frac != 0 {
            sign | 0x7C00 | 0x0200 | ((frac >> 13) as u16)
        } else {
            sign | 0x7C00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let mant = frac | 0x0080_0000;
        let q = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let rounded = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        return sign | (rounded as u16);
    }
    let mut out = sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16);
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out = out.wrapping_add(1);
    }
    out
}
