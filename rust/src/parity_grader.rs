//! 홈랩 189930942(FPGA 33배 비트동일 채점기) · 190065899(--quality 20 KLD) 교훈 반영:
//! 커널/양자화 최적화 시 속도와 정확도(비트 동일 또는 KLD/Top-1)를 쌍으로 검증해
//! 의미·정확도 저하가 감지되면 자동 거절(롤백)하는 순수 러스트 채점기.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitExactReport {
    pub total_elems: usize,
    pub mismatch_count: usize,
    pub first_mismatch_idx: Option<usize>,
    pub passed: bool,
}

pub struct BitExactGrader;

impl BitExactGrader {
    pub fn check_u16(reference: &[u16], candidate: &[u16]) -> BitExactReport {
        assert_eq!(reference.len(), candidate.len());
        let mut mismatches = 0usize;
        let mut first = None;
        for (i, (&r, &c)) in reference.iter().zip(candidate.iter()).enumerate() {
            if r != c {
                if first.is_none() {
                    first = Some(i);
                }
                mismatches += 1;
            }
        }
        BitExactReport {
            total_elems: reference.len(),
            mismatch_count: mismatches,
            first_mismatch_idx: first,
            passed: mismatches == 0,
        }
    }

    pub fn check_f32(reference: &[f32], candidate: &[f32]) -> BitExactReport {
        assert_eq!(reference.len(), candidate.len());
        let mut mismatches = 0usize;
        let mut first = None;
        for (i, (&r, &c)) in reference.iter().zip(candidate.iter()).enumerate() {
            if r.to_bits() != c.to_bits() {
                if first.is_none() {
                    first = Some(i);
                }
                mismatches += 1;
            }
        }
        BitExactReport {
            total_elems: reference.len(),
            mismatch_count: mismatches,
            first_mismatch_idx: first,
            passed: mismatches == 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QualityReport {
    pub num_positions: usize,
    pub top1_agreement: f64,
    pub mean_kld: f64,
    pub rel_rms_error: f64,
    pub passed: bool,
}

pub struct QualityGrader {
    pub max_kld: f64,
    pub min_top1_agreement: f64,
}

impl QualityGrader {
    pub fn strict_default() -> Self {
        Self { max_kld: 0.05, min_top1_agreement: 0.95 }
    }

    fn softmax(logits: &[f32]) -> Vec<f64> {
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = logits.iter().map(|&x| ((x as f64) - max_v).exp()).collect();
        let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
        exps.into_iter().map(|e| (e / sum).max(1e-30)).collect()
    }

    fn argmax(logits: &[f32]) -> usize {
        logits.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    pub fn evaluate_logits(&self, ref_rows: &[&[f32]], cand_rows: &[&[f32]]) -> QualityReport {
        assert_eq!(ref_rows.len(), cand_rows.len());
        let n = ref_rows.len();
        if n == 0 {
            return QualityReport { num_positions: 0, top1_agreement: 1.0, mean_kld: 0.0, rel_rms_error: 0.0, passed: true };
        }

        let mut top1_hits = 0usize;
        let mut kld_sum = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;

        for (r, c) in ref_rows.iter().zip(cand_rows.iter()) {
            assert_eq!(r.len(), c.len());
            if Self::argmax(r) == Self::argmax(c) {
                top1_hits += 1;
            }
            let p = Self::softmax(r);
            let q = Self::softmax(c);
            let mut kld = 0.0f64;
            for (&pi, &qi) in p.iter().zip(q.iter()) {
                kld += pi * (pi / qi).ln();
            }
            kld_sum += kld.max(0.0);

            for (&rv, &cv) in r.iter().zip(c.iter()) {
                let d = (rv - cv) as f64;
                err_sq += d * d;
                ref_sq += (rv as f64) * (rv as f64);
            }
        }

        let top1_agreement = top1_hits as f64 / n as f64;
        let mean_kld = kld_sum / n as f64;
        let rel_rms_error = if ref_sq > 0.0 { (err_sq / ref_sq).sqrt() } else { 0.0 };
        let passed = mean_kld <= self.max_kld && top1_agreement >= self.min_top1_agreement;

        QualityReport {
            num_positions: n,
            top1_agreement,
            mean_kld,
            rel_rms_error,
            passed,
        }
    }
}
