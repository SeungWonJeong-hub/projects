function [S, E] = accel_init(np, F)
% accel_init
% 런 1회분의 가속도계 상태 S 와 바이어스 추정기 E 를 만든다 (accel_0915 의 init 두 개를 합친 것).
% 런당 고정 오차(b0, k, 표류 초기값)는 noise_gen('fixed') 가 뽑은 F 에서 받는다. np.accel.on 이 false 면 이상 센서.
%
% S : .P 사양, .np 잡음 설정, .b0 turn-on 바이어스, .k 스케일팩터, .bd 표류 성분, .ideal
% E : .b_hat 추정치, .tau EMA 시정수, .gate_k, .gate_floor, .VRW, .on, .n_coast

P = np.accel.P;
S.P     = P;
S.np    = np;
S.ideal = ~np.accel.on;
S.b0    = F.b0;        % turn-on 바이어스 [m/s^2]
S.k     = F.k;         % 스케일팩터 오차 [-]
S.bd    = F.bd0;       % 표류 초기값

E.on         = np.accel.on;
E.b_hat      = 0;
E.tau        = P.tau;
E.gate_k     = np.accel.gate_k;
E.gate_floor = np.accel.gate_floor;
E.VRW        = P.VRW;
E.n_coast    = 0;
end
