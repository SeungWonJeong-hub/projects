function E = bias_est_step(E, a_meas, h)
% bias_est_step
% coast 구간 측정값으로 바이어스 추정치를 지수이동평균(EMA)으로 갱신한다.
%   b_hat ← (1-α)·b_hat + α·a_meas,   α = 1 - exp(-h/τ)   (시정수 τ 인 1차 저역통과의 정확한 이산화)
%   (2026-11-20 수정 : 예전 α = min(h/τ, 1) 은 QA3000(τ = 1 s, h = 1 s)에서 α = 1 → 평균 없이 마지막 샘플만 썼다)
% 추력 게이트 : |a_meas - b_hat| > max(gate_k·VRW/√h, gate_floor) 이면 추력 ON 으로 보고 갱신하지 않는다.
% (연소 중에는 호출하지 않고 b_hat 을 동결하므로 게이트는 안전장치다.)

if ~E.on, return; end
sig = E.VRW / sqrt(h);
if abs(a_meas - E.b_hat) > max(E.gate_k * sig, E.gate_floor)
    return;
end
alpha     = 1 - exp(-h / E.tau);
E.b_hat   = (1 - alpha) * E.b_hat + alpha * a_meas;
E.n_coast = E.n_coast + 1;
end
