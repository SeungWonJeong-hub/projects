function [a_meas, S, b_true] = accel_read(S, a_true, h)
% accel_read
% 가속도계 1샘플. accel_0915/accel_sensor_read 와 같은 모델인데 샘플 주기 h 를 호출마다 받는다
% (coast 는 1 s, 연소 중은 0.01 s 로 걸음이 달라서). 난수는 noise_gen('accel') 이 뽑는다.
%
%   a_meas = (1 + k)·a_true + b0 + bd + n,   n ~ N(0, (VRW/√h)²),  bd : 1차 Gauss-Markov
%
% 입력 a_true : 참 비중력 가속도(추력축 성분) [m/s^2]. 중력은 넣지 않는다.
% S.ideal 이 true 면 이상 센서(a_meas = a_true, 바이어스 0).

if S.ideal
    a_meas = a_true;  b_true = 0;
    return;
end
P = S.P;

[n, S.bd] = noise_gen('accel', S.np, h, S.bd);   % 백색잡음 + 표류 바이어스 갱신
b_true = S.b0 + S.bd;

a = (1 + S.k) * a_true + b_true + n;
a = max(min(a, P.a_max), -P.a_max);   % 포화
if P.res > 0
    a = round(a / P.res) * P.res;     % 양자화
end
a_meas = a;
end
